"""Convert the SO-100 sim dataset to YOLO-seg (plus COCO json) for training.

Input : datasets/so100_instances   (written by generate_dataset.py)
Output: datasets/so100_yolo
    data.yaml
    images/{train,val,test}/epNNNNNN_fNNNNNN_{front,side}.png   (symlinks, no copies)
    labels/{train,val,test}/*.txt                              (YOLO-seg polygons)
    coco_{split}.json        COCO instances with exact uncompressed-RLE masks
    frames_{split}.jsonl     3D ground truth, gripper state, calibration per image
    split.json               which episodes went where
    report.json              instance counts + polygon-vs-mask IoU per class

Classes (colour is NOT a class; it is read from mask pixels at inference):
    0 block, 1 plate, 2 gripper_empty, 3 gripper_holding, 4 arm

The split is by whole episode so near-duplicate neighbouring frames never
leak between train and val/test.

    python perception/convert.py                       # defaults
    python perception/convert.py --train-stride 3 --val-stride 3 --test-stride 1
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import glob
import json
import os
import random
import shutil

import cv2
import numpy as np
from PIL import Image

CLASSES = ["block", "plate", "gripper_empty", "gripper_holding", "arm"]
JAW_LINKS = {"Fixed_Jaw", "Moving_Jaw"}
MIN_PIXELS = 20          # drop instances that are almost fully hidden
MIN_PIECE_PIXELS = 15    # drop tiny fragments of an occluded mask
POLY_EPS = 0.5           # approxPolyDP tolerance in pixels


# ----------------------------------------------------------------------------- geometry

def merge_segments(segments):
    """Join several polygons into one with zero-width bridges between their
    closest points, so an occluded (split) mask stays a single YOLO polygon."""
    merged = np.asarray(segments[0], dtype=np.float64).reshape(-1, 2)
    for seg in segments[1:]:
        seg = np.asarray(seg, dtype=np.float64).reshape(-1, 2)
        d = ((merged[:, None, :] - seg[None, :, :]) ** 2).sum(-1)
        a, b = np.unravel_index(np.argmin(d), d.shape)
        loop = np.roll(seg, -b, axis=0)
        merged = np.concatenate([merged[:a + 1], loop, loop[:1], merged[a:]])
    return merged


def mask_to_polygon(mask):
    """Binary mask -> one Nx2 float polygon in pixels, or None."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pieces = []
    for c in contours:
        if cv2.contourArea(c) + len(c) / 2 < MIN_PIECE_PIXELS:
            continue
        c = cv2.approxPolyDP(c, POLY_EPS, True).reshape(-1, 2)
        if len(c) >= 3:
            pieces.append(c)
    if not pieces:
        return None
    pieces.sort(key=lambda p: -cv2.contourArea(p.astype(np.float32)))
    return merge_segments(pieces)


def polygon_iou(poly, mask):
    canvas = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(canvas, [np.round(poly).astype(np.int32)], 1)
    inter = np.logical_and(canvas, mask).sum()
    union = np.logical_or(canvas, mask).sum()
    return float(inter / union) if union else 1.0


def rle_uncompressed(mask):
    """COCO uncompressed RLE (column-major, starts with a background run)."""
    flat = np.asarray(mask, dtype=np.uint8).flatten(order="F")
    change = np.flatnonzero(np.diff(np.concatenate([[0], flat, [0]])))
    runs = np.diff(np.concatenate([[0], change]))
    counts = runs.tolist()
    if flat.size and counts and sum(counts) < flat.size:
        counts.append(int(flat.size - sum(counts)))
    return {"counts": [int(c) for c in counts], "size": [int(mask.shape[0]), int(mask.shape[1])]}


# ----------------------------------------------------------------------------- per frame

def class_groups(instances, holding):
    """instance list (one camera) -> {class_id: [[instance_id, ...], meta]} per output object."""
    objects = []
    jaw_ids, arm_ids = [], []
    for inst in instances:
        if inst["category"] == "block":
            objects.append((0, [inst["instance_id"]], inst))
        elif inst["category"] == "plate":
            objects.append((1, [inst["instance_id"]], inst))
        elif inst["name"] in JAW_LINKS:
            jaw_ids.append(inst["instance_id"])
        else:
            arm_ids.append(inst["instance_id"])
    if jaw_ids:
        objects.append((3 if holding else 2, jaw_ids, {"name": "gripper", "color_name": None}))
    if arm_ids:
        objects.append((4, arm_ids, {"name": "arm", "color_name": None}))
    return objects


def convert_episode(job):
    """Convert one episode; the result is cached in <out>/_parts so an
    interrupted run picks up where it stopped."""
    ep_dir, split, stride, out_root = job
    part = os.path.join(out_root, "_parts", f"{os.path.basename(ep_dir)}.json")
    if os.path.exists(part):
        with open(part, encoding="utf-8") as f:
            return tuple(json.load(f))
    result = _convert_episode(ep_dir, split, stride, out_root)
    with open(part + ".tmp", "w", encoding="utf-8") as f:
        json.dump(result, f, separators=(",", ":"))
    os.replace(part + ".tmp", part)
    return result


def _convert_episode(ep_dir, split, stride, out_root):
    ep_name = os.path.basename(ep_dir)
    ep_num = int(ep_name.split("_")[-1])
    with open(os.path.join(ep_dir, "episode.json"), encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(ep_dir, "annotations.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    # keep every `stride`-th frame, the last frame, and every gripper-state change
    keep = set(range(0, len(rows), stride)) | {len(rows) - 1}
    for i in range(1, len(rows)):
        if rows[i]["arm"]["gripper"]["is_holding"] != rows[i - 1]["arm"]["gripper"]["is_holding"]:
            keep |= {i - 1, i}

    img_dir = os.path.join(out_root, "images", split)
    lbl_dir = os.path.join(out_root, "labels", split)
    coco_images, coco_anns, frames = [], [], []
    stats = {"images": 0, "instances": [0] * len(CLASSES), "dropped_small": 0,
             "iou_sum": [0.0] * len(CLASSES), "iou_min": [1.0] * len(CLASSES)}

    for i in sorted(keep):
        row = rows[i]
        holding = bool(row["arm"]["gripper"]["is_holding"])
        for cam, cam_row in row["cameras"].items():
            stem = f"ep{ep_num:06d}_f{row['frame']:06d}_{cam}"
            src = os.path.join(ep_dir, cam_row["rgb"])
            dst = os.path.join(img_dir, stem + ".png")
            if not os.path.lexists(dst):
                os.symlink(os.path.relpath(src, img_dir), dst)
            inst_mask = np.array(Image.open(os.path.join(ep_dir, cam_row["instance_mask"])))
            h, w = inst_mask.shape
            lines, ann_list = [], []
            for cls, ids, info in class_groups(cam_row["instances"], holding):
                m = np.isin(inst_mask, ids)
                area = int(m.sum())
                if area < MIN_PIXELS:
                    if area:
                        stats["dropped_small"] += 1
                    continue
                poly = mask_to_polygon(m)
                if poly is None:
                    stats["dropped_small"] += 1
                    continue
                iou = polygon_iou(poly, m)
                stats["instances"][cls] += 1
                stats["iou_sum"][cls] += iou
                stats["iou_min"][cls] = min(stats["iou_min"][cls], iou)
                norm = (poly / np.array([w, h])).clip(0, 1).reshape(-1)
                lines.append(f"{cls} " + " ".join(f"{v:.5f}" for v in norm))
                ys, xs = np.nonzero(m)
                ann_list.append({"category_id": cls, "segmentation": rle_uncompressed(m),
                                 "area": area, "iscrowd": 0,
                                 "bbox": [int(xs.min()), int(ys.min()),
                                          int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)],
                                 "name": info["name"], "color_name": info.get("color_name")})
            with open(os.path.join(lbl_dir, stem + ".txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
            coco_images.append({"file_name": f"images/{split}/{stem}.png", "width": w, "height": h,
                                "episode": ep_num, "frame": row["frame"], "camera": cam})
            coco_anns.append(ann_list)
            frames.append({"image": f"images/{split}/{stem}.png", "episode": ep_num,
                           "frame": row["frame"], "camera": cam,
                           "calibration": meta["cameras"][cam],
                           "gripper": row["arm"]["gripper"],
                           "objects": [{k: inst.get(k) for k in
                                        ("instance_id", "category", "name", "color_name", "visible",
                                         "area_pixels", "position_world_m", "quaternion_wxyz",
                                         "dimensions_m")}
                                       for inst in cam_row["instances"]
                                       if inst["category"] in ("block", "plate")]})
            stats["images"] += 1
    return split, coco_images, coco_anns, frames, stats


# ----------------------------------------------------------------------------- main

def episode_complete(ep_dir):
    """generate_dataset.py writes frame_count into episode.json only when the
    episode has finished, so episodes still being generated are skipped."""
    try:
        with open(os.path.join(ep_dir, "episode.json"), encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return False
    return "frame_count" in meta and os.path.exists(os.path.join(ep_dir, "annotations.jsonl"))


def split_episodes(ep_dirs, val_frac, test_frac, seed):
    """Seeded episode split, stratified by block count so every split sees 2..6 blocks."""
    by_blocks = {}
    for d in ep_dirs:
        with open(os.path.join(d, "episode.json"), encoding="utf-8") as f:
            by_blocks.setdefault(json.load(f)["num_blocks"], []).append(d)
    rng = random.Random(seed)
    order = []
    for k in sorted(by_blocks):
        group = sorted(by_blocks[k])
        rng.shuffle(group)
        order.extend(group)
    # deal round-robin-ish: take every n-th for test/val so strata spread out
    n = len(order)
    n_test = max(1, round(n * test_frac))
    n_val = max(1, round(n * val_frac))
    step = n / (n_test + n_val)
    picked = sorted({min(n - 1, int(j * step + step / 2)) for j in range(n_test + n_val)})
    test = [order[i] for i in picked[0::2]][:n_test]
    val = [order[i] for i in picked[1::2]][:n_val]
    rest = set(test) | set(val)
    train = [order[i] for i in range(n) if order[i] not in rest]
    return {"train": sorted(train), "val": sorted(val), "test": sorted(test)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default="datasets/so100_instances")
    p.add_argument("--out", default="datasets/so100_yolo")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.1)
    p.add_argument("--train-stride", type=int, default=3, help="keep every Nth frame in train")
    p.add_argument("--val-stride", type=int, default=3)
    p.add_argument("--test-stride", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    args = p.parse_args()

    src, out = os.path.abspath(args.src), os.path.abspath(args.out)
    ep_dirs, skipped = [], []
    for d in sorted(glob.glob(os.path.join(src, "episodes", "episode_*"))):
        if episode_complete(d):
            ep_dirs.append(d)
        else:
            skipped.append(os.path.basename(d))
    if skipped:
        print(f"skipping {len(skipped)} unfinished episode(s): {', '.join(skipped)}")
    if not ep_dirs:
        raise SystemExit(f"no episodes found under {src}/episodes")
    if os.path.exists(os.path.join(out, "split.json")):
        raise SystemExit(f"{out} is already finished; pick a new --out (old output is kept)")
    splits = split_episodes(ep_dirs, args.val_frac, args.test_frac, args.seed)
    plan_path = os.path.join(out, "_parts", "plan.json")
    plan = {"splits": {k: [os.path.basename(d) for d in v] for k, v in splits.items()},
            "strides": [args.train_stride, args.val_stride, args.test_stride]}
    os.makedirs(os.path.dirname(plan_path), exist_ok=True)
    if os.path.exists(plan_path):
        with open(plan_path, encoding="utf-8") as f:
            if json.load(f) != plan:
                raise SystemExit(f"{out} holds an unfinished run with different episodes or "
                                 "settings; delete it or pick a new --out")
        print("resuming an unfinished run")
    else:
        with open(plan_path, "w", encoding="utf-8") as f:
            json.dump(plan, f)
    strides = {"train": args.train_stride, "val": args.val_stride, "test": args.test_stride}
    for s in splits:
        os.makedirs(os.path.join(out, "images", s), exist_ok=True)
        os.makedirs(os.path.join(out, "labels", s), exist_ok=True)

    jobs = [(d, s, strides[s], out) for s, ds in splits.items() for d in ds]
    print(f"{len(ep_dirs)} episodes -> train {len(splits['train'])}, val {len(splits['val'])}, "
          f"test {len(splits['test'])}; converting with {args.workers} workers", flush=True)

    coco = {s: {"images": [], "annotations": []} for s in splits}
    frame_files = {s: open(os.path.join(out, f"frames_{s}.jsonl"), "w", encoding="utf-8") for s in splits}
    totals = {s: {"images": 0, "instances": [0] * len(CLASSES), "dropped_small": 0,
                  "iou_sum": [0.0] * len(CLASSES), "iou_min": [1.0] * len(CLASSES)} for s in splits}
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split, imgs, anns, frames, st in pool.map(convert_episode, jobs):
            c = coco[split]
            for img, ann_list in zip(imgs, anns):
                img["id"] = len(c["images"]) + 1
                c["images"].append(img)
                for a in ann_list:
                    a["id"] = len(c["annotations"]) + 1
                    a["image_id"] = img["id"]
                    c["annotations"].append(a)
            for fr in frames:
                frame_files[split].write(json.dumps(fr, separators=(",", ":")) + "\n")
            t = totals[split]
            t["images"] += st["images"]
            t["dropped_small"] += st["dropped_small"]
            for k in range(len(CLASSES)):
                t["instances"][k] += st["instances"][k]
                t["iou_sum"][k] += st["iou_sum"][k]
                t["iou_min"][k] = min(t["iou_min"][k], st["iou_min"][k])
            done += 1
            print(f"  [{done}/{len(jobs)}] {split}: {st['images']} images", flush=True)
    for f in frame_files.values():
        f.close()

    categories = [{"id": i, "name": n} for i, n in enumerate(CLASSES)]
    for s, c in coco.items():
        c["categories"] = categories
        with open(os.path.join(out, f"coco_{s}.json"), "w", encoding="utf-8") as f:
            json.dump(c, f, separators=(",", ":"))

    with open(os.path.join(out, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("# generated by perception/convert.py\n")
        # no `path:` key, so Ultralytics resolves the splits next to this file
        # and the folder can be moved (or used from the Mac and the VM alike)
        f.write("train: images/train\nval: images/val\ntest: images/test\n")
        f.write("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))

    report = {"source": src, "classes": CLASSES, "strides": strides, "splits": {}}
    for s, t in totals.items():
        report["splits"][s] = {
            "episodes": len(splits[s]), "images": t["images"], "dropped_small": t["dropped_small"],
            "instances": dict(zip(CLASSES, t["instances"])),
            "polygon_iou_mean": {CLASSES[k]: round(t["iou_sum"][k] / t["instances"][k], 4)
                                 for k in range(len(CLASSES)) if t["instances"][k]},
            "polygon_iou_min": {CLASSES[k]: round(t["iou_min"][k], 4)
                                for k in range(len(CLASSES)) if t["instances"][k]},
        }
    with open(os.path.join(out, "split.json"), "w", encoding="utf-8") as f:
        json.dump(plan["splits"], f, indent=2)
    shutil.rmtree(os.path.join(out, "_parts"), ignore_errors=True)
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report["splits"], indent=2))


if __name__ == "__main__":
    main()
