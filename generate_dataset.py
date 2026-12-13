"""Generate randomized, automatically sorted SO-ARM100 instance-segmentation data.

Each episode is simulated in its own multiprocessing worker. RGB video and
per-frame RGB/mask images are saved for front and side cameras; JSONL labels
include instance masks' boxes, colors, 3D object poses, arm link poses, and the
gripper's held/empty state.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
import time

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image

from pick_place import Robot, block_half_height, block_names, build_model, reset


CAMERAS = ("front", "side")
WIDTH, HEIGHT = 640, 480
ROBOT_LINKS = ("Base", "Rotation_Pitch", "Upper_Arm", "Lower_Arm",
               "Wrist_Pitch_Roll", "Fixed_Jaw", "Moving_Jaw")
PALETTE = {
    "red": (0.90, 0.18, 0.18, 1.0),
    "blue": (0.12, 0.35, 0.92, 1.0),
    "yellow": (0.96, 0.78, 0.08, 1.0),
    "green": (0.12, 0.72, 0.28, 1.0),
    "orange": (0.96, 0.42, 0.08, 1.0),
    "purple": (0.58, 0.22, 0.82, 1.0),
    "cyan": (0.08, 0.72, 0.78, 1.0),
    "pink": (0.94, 0.35, 0.62, 1.0),
}
CATEGORY_IDS = {"block": 1, "plate": 2, "robot_link": 3}


def random_plates(rng, count):
    """Place separated destination pads across the arm's right-side workspace."""
    candidates = [(x, y) for x in (0.075, 0.145) for y in (-0.235, -0.165)]
    chosen = rng.choice(len(candidates), size=count, replace=False)
    names, stations, colors = [], {}, {}
    palette_names = list(PALETTE)
    for i, index in enumerate(chosen):
        x, y = candidates[int(index)]
        name = f"destination{i + 1}"
        color_name = str(rng.choice(palette_names))
        xy = (float(x + rng.uniform(-0.006, 0.006)), float(y + rng.uniform(-0.006, 0.006)))
        stations[name] = (xy, PALETTE[color_name])
        names.append(name)
        colors[name] = color_name
    return names, stations, colors


def mask_bbox(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None, 0
    # Half-open xyxy coordinates, matching common CV dataset conventions.
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], int(len(xs))


class EpisodeWriter:
    def __init__(self, model, data, episode_dir, fps):
        self.model, self.data, self.episode_dir, self.fps = model, data, episode_dir, fps
        self.renderers = {cam: mujoco.Renderer(model, height=HEIGHT, width=WIDTH) for cam in CAMERAS}
        self.videos = {cam: imageio.get_writer(os.path.join(episode_dir, "videos", f"{cam}.mp4"),
                                               fps=fps, codec="libx264", macro_block_size=1)
                       for cam in CAMERAS}
        self.labels = open(os.path.join(episode_dir, "annotations.jsonl"), "w", encoding="utf-8")
        self.frame_index = 0

    def camera_metadata(self):
        mujoco.mj_forward(self.model, self.data)
        output = {}
        for cam in CAMERAS:
            cid = self.model.camera(cam).id
            fovy = float(self.model.cam_fovy[cid])
            focal = HEIGHT / (2 * np.tan(np.deg2rad(fovy) / 2))
            output[cam] = {
                "width": WIDTH, "height": HEIGHT, "fovy_deg": fovy,
                "intrinsics": [[focal, 0, WIDTH / 2], [0, focal, HEIGHT / 2], [0, 0, 1]],
                "camera_position_world_m": self.data.cam_xpos[cid].tolist(),
                "camera_rotation_world_from_camera": self.data.cam_xmat[cid].reshape(3, 3).tolist(),
            }
        return output

    def _instances(self, block_colors, plate_names, plate_colors):
        entries = []
        geom_to_instance = {}
        next_id = 1
        for name in block_names(self.model):
            body_id = self.model.body(name).id
            geom_id = int(self.model.body_geomadr[body_id])
            entries.append({"instance_id": next_id, "category_id": CATEGORY_IDS["block"],
                            "category": "block", "name": name, "geom_ids": [geom_id],
                            "body_id": body_id, "color_name": block_colors[name]})
            geom_to_instance[geom_id] = next_id
            next_id += 1
        for name in plate_names:
            geom_id = self.model.geom(f"station_{name}").id
            entries.append({"instance_id": next_id, "category_id": CATEGORY_IDS["plate"],
                            "category": "plate", "name": name, "geom_ids": [geom_id],
                            "body_id": None, "color_name": plate_colors[name]})
            geom_to_instance[geom_id] = next_id
            next_id += 1
        robot_body_ids = {self.model.body(name).id: name for name in ROBOT_LINKS}
        for body_id, name in robot_body_ids.items():
            geom_ids = [gid for gid in range(self.model.ngeom) if int(self.model.geom_bodyid[gid]) == body_id]
            if not geom_ids:
                continue
            entries.append({"instance_id": next_id, "category_id": CATEGORY_IDS["robot_link"],
                            "category": "robot_link", "name": name, "geom_ids": geom_ids,
                            "body_id": body_id, "color_name": None})
            for geom_id in geom_ids:
                geom_to_instance[geom_id] = next_id
            next_id += 1
        return entries, geom_to_instance

    def _held_object(self, robot, block_entries):
        """Use actual gripper/block contacts and lift height for a physical held label."""
        finger_body_ids = {self.model.body(name).id for name in ("Fixed_Jaw", "Moving_Jaw")}
        finger_geom_ids = {gid for gid in range(self.model.ngeom)
                           if int(self.model.geom_bodyid[gid]) in finger_body_ids}
        contact_pairs = set()
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            contact_pairs.add((int(c.geom1), int(c.geom2)))
            contact_pairs.add((int(c.geom2), int(c.geom1)))
        for entry in block_entries:
            gid = entry["geom_ids"][0]
            body_id = entry["body_id"]
            elevated = self.data.xpos[body_id, 2] > block_half_height(self.model, entry["name"]) + 0.006
            touching_fingers = any((gid, finger_gid) in contact_pairs for finger_gid in finger_geom_ids)
            if elevated and touching_fingers:
                return entry["name"]
        return None

    def capture(self, robot, instances, block_colors, plate_colors):
        frame_id = self.frame_index
        filename = f"{frame_id:06d}.png"
        frame_cameras = {}
        block_entries = [obj for obj in instances if obj["category"] == "block"]
        held_name = self._held_object(robot, block_entries)
        site_id = self.model.site("grasp").id
        gripper = {
            "is_holding": held_name is not None,
            "status": "holding" if held_name is not None else "empty",
            "held_object_id": held_name,
            "position_m": self.data.site_xpos[site_id].tolist(),
            "rotation_world_from_gripper": self.data.site_xmat[site_id].reshape(3, 3).tolist(),
            "jaw_position_rad": float(self.data.qpos[5]),
            "controller_state": robot.state,
        }

        for cam, renderer in self.renderers.items():
            renderer.update_scene(self.data, camera=cam)
            rgb = renderer.render().copy()
            renderer.enable_segmentation_rendering()
            renderer.update_scene(self.data, camera=cam)
            seg = renderer.render().copy()
            renderer.disable_segmentation_rendering()

            instance_mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint16)
            annotations = []
            for entry in instances:
                visible_mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
                for geom_id in entry["geom_ids"]:
                    visible_mask |= ((seg[:, :, 0] == geom_id) &
                                     (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)))
                instance_mask[visible_mask] = entry["instance_id"]
                bbox, area = mask_bbox(visible_mask)
                annotation = {
                    "instance_id": entry["instance_id"], "category_id": entry["category_id"],
                    "category": entry["category"], "name": entry["name"],
                    "bbox_xyxy": bbox, "area_pixels": area, "visible": area > 0,
                    "color_name": entry["color_name"],
                }
                if entry["category"] == "block":
                    body_id = entry["body_id"]
                    geom_id = entry["geom_ids"][0]
                    annotation.update({
                        "position_world_m": self.data.xpos[body_id].tolist(),
                        "quaternion_wxyz": self.data.xquat[body_id].tolist(),
                        "dimensions_m": (2 * self.model.geom_size[geom_id, :3]).tolist(),
                        "rgba": self.model.geom_rgba[geom_id].tolist(),
                    })
                elif entry["category"] == "plate":
                    geom_id = entry["geom_ids"][0]
                    annotation.update({
                        "position_world_m": self.data.geom_xpos[geom_id].tolist(),
                        "dimensions_m": (2 * self.model.geom_size[geom_id, :3]).tolist(),
                        "rgba": self.model.geom_rgba[geom_id].tolist(),
                    })
                else:
                    body_id = entry["body_id"]
                    annotation.update({
                        "position_world_m": self.data.xpos[body_id].tolist(),
                        "quaternion_wxyz": self.data.xquat[body_id].tolist(),
                    })
                annotations.append(annotation)

            rgb_rel = f"rgb/{cam}/{filename}"
            mask_rel = f"masks/{cam}/{filename}"
            imageio.imwrite(os.path.join(self.episode_dir, rgb_rel), rgb)
            Image.fromarray(instance_mask).save(os.path.join(self.episode_dir, mask_rel))  # uint16 -> 16-bit PNG (Pillow 13 rejects mode="I;16")
            self.videos[cam].append_data(rgb)
            frame_cameras[cam] = {"rgb": rgb_rel, "instance_mask": mask_rel,
                                  "video": f"videos/{cam}.mp4", "video_frame": frame_id,
                                  "instances": annotations}

        row = {"frame": frame_id, "simulation_time_s": float(self.data.time),
               "cameras": frame_cameras, "arm": {"gripper": gripper}}
        self.labels.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.frame_index += 1

    def close(self):
        self.labels.close()
        for writer in self.videos.values():
            writer.close()
        for renderer in self.renderers.values():
            renderer.close()


def run_episode(task):
    episode_index, seed, output_root, options = task
    episode_dir = os.path.join(output_root, "episodes", f"episode_{episode_index:06d}")
    for camera in CAMERAS:
        os.makedirs(os.path.join(episode_dir, "rgb", camera), exist_ok=False)
        os.makedirs(os.path.join(episode_dir, "masks", camera), exist_ok=False)
    os.makedirs(os.path.join(episode_dir, "videos"), exist_ok=False)

    rng = np.random.default_rng(seed)
    n_blocks = int(rng.integers(options["min_objects"], options["max_objects"] + 1))
    n_plates = int(rng.integers(options["min_plates"], options["max_plates"] + 1))
    full_sizes = rng.uniform([0.020, 0.020, 0.016], [0.030, 0.030, 0.025], size=(n_blocks, 3))
    palette_names = list(PALETTE)
    block_colors = {f"block{i}": str(rng.choice(palette_names)) for i in range(n_blocks)}
    plate_names, stations, plate_colors = random_plates(rng, n_plates)
    rgba_blocks = [PALETTE[block_colors[f"block{i}"]] for i in range(n_blocks)]
    model = build_model(n_blocks=n_blocks, block_half_sizes=full_sizes / 2,
                        stations=stations, show_place_zone=False, block_colors=rgba_blocks)
    # opt-in: random camera places for this episode (own RNG, so the scene of a seed stays the same)
    cam_rng = np.random.default_rng([int(seed), 7])
    random_cams = cam_rng.random() < options.get("random_cameras", 0.0)
    if random_cams:
        from camera_placement import random_camera_pair, set_cameras
        set_cameras(model, random_camera_pair(cam_rng, CAMERAS))
    data = mujoco.MjData(model)
    reset(model, data, rng)
    robot = Robot(model, data)
    writer = EpisodeWriter(model, data, episode_dir, options["fps"])
    instances, _ = writer._instances(block_colors, plate_names, plate_colors)
    cameras = writer.camera_metadata()
    palette_rgb = {name: list(rgba[:3]) for name, rgba in PALETTE.items()}
    episode_meta = {
        "episode": episode_index, "seed": int(seed), "num_blocks": n_blocks,
        "num_plates": n_plates, "block_sizes_lbh_m": full_sizes.tolist(),
        "block_colors": block_colors, "plate_colors": plate_colors,
        "plate_positions_xy_m": {name: list(xy) for name, (xy, _) in stations.items()},
        "color_palette_rgb": palette_rgb, "cameras": cameras, "random_cameras": bool(random_cams),
        "instance_ids": [{k: v for k, v in entry.items() if k not in ("geom_ids", "body_id")}
                          for entry in instances],
    }
    with open(os.path.join(episode_dir, "episode.json"), "w", encoding="utf-8") as f:
        json.dump(episode_meta, f, indent=2)

    dt = float(model.opt.timestep)
    sample_every = 1.0 / options["fps"]
    next_sample = 0.0
    failures = []

    def advance_one():
        nonlocal next_sample
        robot.step_control()
        mujoco.mj_step(model, data)
        if data.time + 1e-9 >= next_sample:
            writer.capture(robot, instances, block_colors, plate_colors)
            next_sample += sample_every

    def run_until_stable(expected, max_seconds=12.0):
        max_steps = int(max_seconds / dt)
        for _ in range(max_steps):
            advance_one()
            if not robot.busy() and robot.state in expected:
                return robot.state
        return robot.state

    # A randomized one-to-one task assignment makes every plate a possible target.
    assignment = rng.integers(0, n_plates, size=n_blocks)
    placed_on_plate = {}
    for i in rng.permutation(n_blocks):
        name = f"block{int(i)}"
        target_plate = plate_names[int(assignment[int(i)])]
        robot.pick(name)
        state = run_until_stable({"holding", "idle"})
        if state != "holding":
            failures.append({"block": name, "stage": "pick", "message": robot.msg})
            continue
        targets = [target_plate] + [p for p in rng.permutation(plate_names).tolist() if p != target_plate]
        success_plate = None
        for plate in targets:
            if plate in placed_on_plate:
                robot.place(None, on_block=placed_on_plate[plate])
            else:
                plate_xy = stations[plate][0]
                robot.place([plate_xy[0], plate_xy[1], full_sizes[int(i), 2] / 2 + 0.003])
            state = run_until_stable({"idle", "holding"})
            if state == "idle":
                success_plate = plate
                break
        if success_plate is not None:
            placed_on_plate[success_plate] = name
        else:
            failures.append({"block": name, "stage": "place", "message": robot.msg})
    # Capture an explicit final state even if the last interval did not land on it.
    writer.capture(robot, instances, block_colors, plate_colors)
    writer.close()
    with open(os.path.join(episode_dir, "episode.json"), "w", encoding="utf-8") as f:
        episode_meta["placements"] = placed_on_plate
        episode_meta["failures"] = failures
        episode_meta["frame_count"] = writer.frame_index
        json.dump(episode_meta, f, indent=2)
    return {"episode": episode_index, "frames": writer.frame_index,
            "blocks": n_blocks, "plates": n_plates, "failures": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default="datasets/so100_instance_segmentation",
                        help="dataset directory; episodes are added under episodes/")
    parser.add_argument("--episodes", type=int, default=10, help="number of randomized episodes")
    parser.add_argument("--workers", type=int, default=2, help="independent simulation/rendering worker processes")
    parser.add_argument("--min-objects", type=int, default=2)
    parser.add_argument("--max-objects", type=int, default=6)
    parser.add_argument("--min-plates", type=int, default=3)
    parser.add_argument("--max-plates", type=int, default=4)
    parser.add_argument("--fps", type=int, default=10, help="saved video/image/mask frame rate")
    parser.add_argument("--seed", type=int, default=None, help="base seed for repeatable episodes")
    parser.add_argument("--random-cameras", type=float, default=0.0, metavar="FRACTION",
                        help="share of episodes (0-1) with both cameras at random places around the table, "
                             "e.g. 0.7; the rest keep the fixed scene cameras (default 0 = all fixed)")
    args = parser.parse_args()
    if not 0.0 <= args.random_cameras <= 1.0:
        parser.error("--random-cameras must be between 0 and 1")
    if args.episodes < 1 or args.workers < 1 or args.fps < 1:
        parser.error("episodes, workers, and fps must all be positive")
    if not (1 <= args.min_objects <= args.max_objects <= 6):
        parser.error("object count range must satisfy 1 <= min <= max <= 6")
    if not (3 <= args.min_plates <= args.max_plates <= 4):
        parser.error("plate count range must satisfy 3 <= min <= max <= 4")

    output_root = os.path.abspath(args.output)
    episodes_dir = os.path.join(output_root, "episodes")
    os.makedirs(episodes_dir, exist_ok=True)
    existing = [int(name.split("_")[-1]) for name in os.listdir(episodes_dir)
                if name.startswith("episode_") and name.split("_")[-1].isdigit()]
    start_index = max(existing, default=-1) + 1
    base_seed = int(args.seed if args.seed is not None else np.random.SeedSequence().generate_state(1)[0])
    options = vars(args).copy()
    tasks = [(start_index + i, base_seed + i, output_root, options) for i in range(args.episodes)]
    manifest_path = os.path.join(output_root, "dataset.json")
    manifest = {
        "format": "so100_instance_segmentation_v1",
        "coordinate_frame": "robot_base_world", "length_units": "meters",
        "fps": args.fps, "image_size": {"width": WIDTH, "height": HEIGHT},
        "cameras": list(CAMERAS),
        "categories": [{"id": 1, "name": "block"}, {"id": 2, "name": "plate"},
                       {"id": 3, "name": "robot_link"}],
        "segmentation_mask": "16-bit PNG; pixel value is instance_id; 0 is background",
        "labels": "per-frame annotations.jsonl; visible-pixel boxes from MuJoCo instance segmentation",
        "color_labels": {name: list(rgba[:3]) for name, rgba in PALETTE.items()},
        "arm_labels": "per-link masks and 3D poses; frame-level gripper pose and contact-based held-object label",
    }
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            old = json.load(f)
        if old.get("format") != manifest["format"]:
            parser.error(f"{manifest_path} is not a compatible SO-100 dataset folder")
    else:
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    print(f"Dataset: {output_root}")
    print(f"Generating {args.episodes} episodes with {args.workers} worker(s), base seed {base_seed}")
    context = mp.get_context("spawn")
    completed = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        futures = [pool.submit(run_episode, task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            completed.append(result)
            print(f"episode_{result['episode']:06d}: {result['blocks']} blocks, "
                  f"{result['plates']} plates, {result['frames']} frames, "
                  f"{len(result['failures'])} motion failure(s)")
    print(f"Finished {len(completed)} episodes. Data is under {output_root}")


if __name__ == "__main__":
    main()
