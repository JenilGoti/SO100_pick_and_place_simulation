"""Simulation test of the arm-based camera calibration (perception/calibrate.py) with random camera positions.

For each trial:
  1. Both cameras ("front", "side") are moved to random places around the table, each looking roughly at the
     work area (random distance, height, direction and a little roll).
  2. The arm visits the calibration poses; at each pose both cameras take a picture and the gripper is found
     either from the simulator's exact gripper mask ("oracle", isolates the geometry) or with the YOLO model
     ("yolo", what you would get for real).
  3. Each camera's pose is solved and compared with the true MuJoCo camera pose.
  4. Random blocks are placed and located by localize.localize_blocks twice: with the TRUE cameras and with the
     CALIBRATED cameras (both from the simulator's exact block masks, so only the calibration differs).

Run:
    .venv/bin/python perception/test_calibration.py                         # 10 trials, oracle + yolo
    .venv/bin/python perception/test_calibration.py --trials 20 --detector oracle
    .venv/bin/python perception/test_calibration.py --joint-noise-deg 0.5 --save-views views.png
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from platform_util import setup_gl  # noqa: E402

setup_gl(offscreen_video=True)

import numpy as np  # noqa: E402
import cv2  # noqa: E402
import mujoco  # noqa: E402

from calibrate import (ArmModel, YoloGripperDetector, calibrate, default_intrinsics, default_targets,  # noqa: E402
                       mask_centroid, save_calibration)
from localize import Camera, ViewBlock, localize_blocks  # noqa: E402

W, H = 640, 480
CAMS = ("front", "side")


from camera_placement import random_camera_pair, set_cameras  # noqa: E402


# ----------------------------------------------------------------------------- simulated "real" cameras

class SimScene:
    """The scene model with the random cameras: renders RGB and exact per-geom segmentation."""

    def __init__(self, n_blocks, poses):
        from pick_place import build_model
        self.m = build_model(n_blocks=n_blocks, show_place_zone=False)
        set_cameras(self.m, poses, fovy=45.0)
        self.d = mujoco.MjData(self.m)
        self.rgb = mujoco.Renderer(self.m, H, W)
        self.seg = mujoco.Renderer(self.m, H, W)
        self.seg.enable_segmentation_rendering()
        jaw_bodies = {self.m.body(n).id for n in ("Fixed_Jaw", "Moving_Jaw")}
        self.jaw = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] in jaw_bodies]
        mujoco.mj_forward(self.m, self.d)

    def set_arm(self, q, jaw):
        self.d.qpos[:5] = q
        self.d.qpos[5] = jaw
        mujoco.mj_forward(self.m, self.d)

    def render(self, cam, rgb=True):
        self.seg.update_scene(self.d, camera=cam)
        s = self.seg.render()
        img = None
        if rgb:
            self.rgb.update_scene(self.d, camera=cam)
            img = self.rgb.render().copy()
        return img, s

    def geom_mask(self, seg, geoms):
        return np.isin(seg[..., 0], geoms) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))

    def true_camera(self, name):
        cid = self.m.camera(name).id
        return Camera(name, default_intrinsics(W, H, float(self.m.cam_fovy[cid])),
                      self.d.cam_xmat[cid].reshape(3, 3).copy(), self.d.cam_xpos[cid].copy(), W, H)

    def close(self):
        for r in (self.rgb, self.seg):
            try:
                r.close()
            except Exception:  # noqa: BLE001
                pass


# ----------------------------------------------------------------------------- one trial

def rot_err_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def run_trial(seed, arm, targets, detectors, joint_noise_deg=0.0, pixel_noise=0.0, n_blocks=5, views_out=None,
              refine_rounds=3):
    rng = np.random.default_rng(seed)
    poses = random_camera_pair(rng)
    scene = SimScene(0, poses)
    jaw = 0.0
    K = {c: default_intrinsics(W, H) for c in CAMS}
    sizes = {c: (W, H) for c in CAMS}
    samples = {name: [] for name in detectors}
    first_imgs = None
    for q in targets:
        scene.set_arm(q, jaw)
        imgs, segs = {}, {}
        for c in CAMS:
            imgs[c], segs[c] = scene.render(c, rgb=any(n != "oracle" for n in detectors) or views_out is not None)
        if first_imgs is None:
            first_imgs = imgs
        q_meas = q + np.deg2rad(rng.normal(0, joint_noise_deg, 5)) if joint_noise_deg else q
        for name, det in detectors.items():
            if name == "oracle":
                uv = {c: mask_centroid(scene.geom_mask(segs[c], scene.jaw)) for c in CAMS}
            else:
                uv = det(imgs)
            if pixel_noise:
                uv = {c: (None if v is None else v + rng.normal(0, pixel_noise, 2)) for c, v in uv.items()}
            samples[name].append({"q": q_meas, "jaw": jaw, "uv": uv})
    truth = {c: scene.true_camera(c) for c in CAMS}
    scene.close()

    # blocks: located with the true and with the calibrated cameras, from exact masks
    bscene = SimScene(n_blocks, poses)
    from pick_place import scatter_blocks, HALF
    bscene.set_arm(np.array([0.0, -1.9, 1.75, 1.2, 0.0]), 0.45)            # arm parked out of the way
    scatter_blocks(bscene.m, bscene.d, rng)
    true_pos = [bscene.d.xpos[bscene.m.body(f"block{i}").id].copy() for i in range(n_blocks)]
    views = {}
    for c in CAMS:
        _, s = bscene.render(c, rgb=False)
        vb = []
        for i in range(n_blocks):
            mk = bscene.geom_mask(s, [bscene.m.geom(f"block{i}_geom").id])
            if mk.sum() >= 30:
                vb.append(ViewBlock(c, f"b{i}", mk))
        views[c] = vb
    bscene.close()

    def block_errors(cams):
        found = localize_blocks(views, cams, [HALF] * 3, estimate_size=False)
        errs = []
        for i in range(n_blocks):
            cand = [r for r in found if r.color == f"b{i}"]
            if cand:
                errs.append(min(np.linalg.norm(r.position - true_pos[i]) for r in cand))
        return np.array(errs)

    base_err = block_errors(truth)
    out = {"seed": seed, "cams": {c: (poses[c][0]) for c in CAMS}, "true_block_err_mm": base_err.mean() * 1000}
    for name in detectors:
        res = calibrate(samples[name], K, sizes, arm, log=lambda *_: None, refine_rounds=refine_rounds)
        row = {"detected": {c: sum(s["uv"].get(c) is not None for s in samples[name]) for c in CAMS}}
        calib = {}
        for c in CAMS:
            r = res.get(c)
            if r is None:
                row[c] = None
                continue
            row[c] = {"pos_err_mm": float(np.linalg.norm(r["pos"] - truth[c].pos) * 1000),
                      "rot_err_deg": rot_err_deg(r["R_wc"], truth[c].R_wc), "rms_px": r["rms_px"],
                      "used": len(r["inliers"])}
            calib[c] = Camera(c, K[c], r["R_wc"], r["pos"], W, H)
        if len(calib) == 2:
            e = block_errors(calib)
            row["block_err_mm"] = e.mean() * 1000
            row["block_err_max_mm"] = e.max() * 1000
        out[name] = row
        out.setdefault("results", {})[name] = res
    if views_out is not None:
        views_out.append((seed, first_imgs, samples, truth))
    return out


def contact_sheet(views, path):
    tiles = []
    for seed, imgs, samples, _ in views:
        row = []
        for c in CAMS:
            im = np.ascontiguousarray(imgs[c][..., ::-1]).copy()
            for name, color in (("oracle", (0, 200, 0)), ("yolo", (0, 0, 255))):
                if name in samples and samples[name][0]["uv"].get(c) is not None:
                    u, v = samples[name][0]["uv"][c]
                    cv2.circle(im, (int(u), int(v)), 6, color, 2)
            cv2.putText(im, f"seed {seed} {c}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            row.append(cv2.resize(im, (W // 2, H // 2)))
        tiles.append(np.hstack(row))
    cv2.imwrite(path, np.vstack(tiles))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0, help="first trial seed")
    ap.add_argument("--detector", choices=["oracle", "yolo", "both"], default="both")
    ap.add_argument("--weights", default=os.environ.get("WEIGHTS") or os.path.join(ROOT, "runs", "seg", "randcam-5",
                                                                                   "weights", "best.pt"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--poses", type=int, default=25)
    ap.add_argument("--joint-noise-deg", type=float, default=0.0, help="noise on the measured joint angles")
    ap.add_argument("--pixel-noise", type=float, default=0.0, help="noise on the detected gripper centre (px)")
    ap.add_argument("--no-refine", action="store_true", help="skip the bias correction (plain mask centres)")
    ap.add_argument("--save-views", default=None, help="PNG with the first calibration pose seen by each trial")
    ap.add_argument("--save-calibration", default=None, help="write the last trial's calibration JSON here")
    args = ap.parse_args()

    arm = ArmModel()
    targets = default_targets(arm, n=args.poses)
    detectors = {}
    if args.detector in ("oracle", "both"):
        detectors["oracle"] = None
    if args.detector in ("yolo", "both"):
        if os.path.exists(args.weights):
            try:
                detectors["yolo"] = YoloGripperDetector(args.weights, device=args.device)
            except ImportError as exc:
                print(f"YOLO skipped ({exc})")
        else:
            print(f"YOLO skipped: weights not found at {args.weights}")
    print(f"{args.trials} trials, {len(targets)} calibration poses, detectors: {', '.join(detectors)}, "
          f"joint noise {args.joint_noise_deg} deg, pixel noise {args.pixel_noise} px\n")

    views = [] if args.save_views else None
    rows = []
    t0 = time.time()
    for k in range(args.trials):
        r = run_trial(args.seed + k, arm, targets, detectors, args.joint_noise_deg, args.pixel_noise, views_out=views,
                      refine_rounds=0 if args.no_refine else 3)
        rows.append(r)
        line = f"seed {r['seed']:3d}  blocks w/ true cams {r['true_block_err_mm']:5.1f} mm"
        for name in detectors:
            d = r[name]
            parts = []
            for c in CAMS:
                if d[c] is None:
                    parts.append(f"{c} FAILED ({d['detected'][c]}/{len(targets)} seen)")
                else:
                    parts.append(f"{c} {d[c]['pos_err_mm']:5.1f} mm {d[c]['rot_err_deg']:4.2f} deg "
                                 f"({d['detected'][c]}/{len(targets)} seen)")
            be = f"blocks {d['block_err_mm']:5.1f} mm" if "block_err_mm" in d else "blocks -"
            line += f"\n    {name:6s}: " + " | ".join(parts) + " | " + be
        print(line, flush=True)

    print(f"\nsummary over {len(rows)} trials ({time.time() - t0:.0f} s)")
    print(f"  block error with the TRUE cameras:        mean {np.mean([r['true_block_err_mm'] for r in rows]):.1f} mm")
    for name in detectors:
        cams_ok = [r[name][c] for r in rows for c in CAMS if r[name][c] is not None]
        n_fail = sum(r[name][c] is None for r in rows for c in CAMS)
        pe = np.array([c["pos_err_mm"] for c in cams_ok]) if cams_ok else np.array([np.nan])
        re_ = np.array([c["rot_err_deg"] for c in cams_ok]) if cams_ok else np.array([np.nan])
        be = np.array([r[name]["block_err_mm"] for r in rows if "block_err_mm" in r[name]])
        seen = np.mean([r[name]["detected"][c] / len(targets) for r in rows for c in CAMS]) * 100
        print(f"  {name}: gripper found in {seen:.0f}% of pictures; cameras solved {len(cams_ok)}/{len(cams_ok) + n_fail}")
        print(f"      camera position error  median {np.median(pe):.1f} mm, max {pe.max():.1f} mm")
        print(f"      camera rotation error  median {np.median(re_):.2f} deg, max {re_.max():.2f} deg")
        if len(be):
            print(f"      block error with CALIBRATED cameras: mean {be.mean():.1f} mm, worst trial {be.max():.1f} mm")
    if views is not None:
        contact_sheet(views, args.save_views)
        print(f"saved {args.save_views}")
    if args.save_calibration and rows:
        name = "yolo" if "yolo" in detectors else "oracle"
        save_calibration(args.save_calibration, rows[-1]["results"][name], {c: default_intrinsics(W, H) for c in CAMS},
                         {c: (W, H) for c in CAMS}, extra={"note": f"simulation test, seed {rows[-1]['seed']}"})
        print(f"saved {args.save_calibration}")


if __name__ == "__main__":
    main()
