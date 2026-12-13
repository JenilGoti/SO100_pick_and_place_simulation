"""Camera calibration with the arm itself: no marker, cameras may stand anywhere.

Each camera's pose (position + rotation) is found relative to the robot base, which stays the world origin
used by localize.py and the IK. The intrinsics (focal length, image centre) are treated as known: they do not
change when a camera is moved, so measure them once per camera (OpenCV checkerboard) or, in the simulation,
take them from the scene's field of view.

How it works:
  1. The arm visits ~25 poses whose jaws are spread in 3D over the table (default_targets()).
  2. Forward kinematics on the robot model gives one 3D "anchor" point on the jaws for each pose, in the base
     frame: the surface centre of the two jaw meshes, computed from the MEASURED joint angles.
  3. Each camera finds the gripper (YOLO gripper_* mask) and takes the mask centre.
  4. solvePnPRansac + Levenberg-Marquardt solve the camera pose from those 2D-3D pairs.
  5. Bias correction: a mask centre is not exactly the projection of one fixed 3D point (its position on the
     jaws changes with the view and with what the arm hides). With the current pose estimate, the robot model
     is rendered from the camera, the predicted mask centre is compared with the projected anchor, that offset
     is removed from the observation, and the pose is solved again (3 rounds).

The result is written as a JSON file in the same camera format as a dataset episode.json; the backend uses it
only when started with --calibration (see localize.cameras_from_calibration).

Run against the robot server (LeRobot side, robot_server.py must be running; the arm moves!):
    .venv/bin/python perception/calibrate.py --robot-url http://127.0.0.1:8765 --out calibration.json
Simulation test with random camera positions:
    .venv/bin/python perception/test_calibration.py
"""

import argparse
import urllib.error
import urllib.request
import datetime as _dt
import json
import os
import sys

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FLIP = np.diag([1.0, -1.0, -1.0])      # MuJoCo camera axes (y up, looks down -z) <-> OpenCV (y down, looks down +z)
JAW_BODIES = ("Fixed_Jaw", "Moving_Jaw")
GRIPPER_CLASSES = ("gripper_empty", "gripper_holding")
N_ARM = 5


# ----------------------------------------------------------------------------- poses

# joint ranges sampled for calibration poses (rad): base turn, shoulder, elbow, wrist pitch, wrist roll
_SAMPLE_RANGES = [(-1.4, 1.4), (-2.7, -0.5), (0.5, 2.8), (-0.4, 1.66), (-1.6, 1.6)]


def default_targets(arm, n=25, seed=0, candidates=3000):
    """n arm poses (joint angles, rad) whose jaw points are spread in 3D over the table, in a short travel order.

    Joint-space poses (not IK with the tool pointing down) so the gripper also goes high and tilts: a
    point cloud with real depth makes the camera solve much better conditioned."""
    rng = np.random.default_rng(seed)
    lo, hi = np.array(_SAMPLE_RANGES).T
    qs, pts = [], []
    for _ in range(candidates):
        q = rng.uniform(lo, hi)
        a = arm.anchor(q, 0.0)
        low = min(arm.d.geom_xpos[g][2] for g in arm.jaw_geoms)
        r = np.hypot(a[0], a[1])
        if a[1] < -0.06 and 0.05 < a[2] < 0.26 and 0.10 < r < 0.32 and low > 0.035 and abs(a[0]) < 0.22:
            qs.append(q)
            pts.append(a)
    pts = np.array(pts)
    chosen = [int(np.argmin(np.linalg.norm(pts - pts.mean(0), axis=1)))]
    dist = np.linalg.norm(pts - pts[chosen[0]], axis=1)
    while len(chosen) < n:                                   # farthest-point sampling: even 3D coverage
        k = int(np.argmax(dist))
        chosen.append(k)
        dist = np.minimum(dist, np.linalg.norm(pts - pts[k], axis=1))
    order, left = [], list(chosen)                          # nearest-neighbour travel order
    cur = np.array([0.0, -1.9, 1.75, 1.2, 0.0])
    while left:
        k = min(left, key=lambda i: np.abs(qs[i] - cur).sum())
        order.append(k)
        left.remove(k)
        cur = qs[k]
    return [qs[k] for k in order]


def gripper_to_jaw(gripper_percent):
    """LeRobot gripper % (0 open, 100 closed) -> MuJoCo jaw angle (rad), as in env.py."""
    from pick_place import JAW_OPEN, JAW_CLOSED
    return JAW_OPEN + float(gripper_percent) / 100.0 * (JAW_CLOSED - JAW_OPEN)


# ----------------------------------------------------------------------------- robot model

class ArmModel:
    """Kinematics + jaw geometry of the robot model (no blocks)."""

    def __init__(self):
        import mujoco
        from pick_place import build_model
        self.mujoco = mujoco
        self.m = build_model(n_blocks=0, show_place_zone=False)
        self.d = mujoco.MjData(self.m)
        m = self.m
        jaw_body_ids = {m.body(n).id for n in JAW_BODIES}
        self.jaw_geoms = [g for g in range(m.ngeom)
                          if m.geom_bodyid[g] in jaw_body_ids and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                          and m.geom_group[g] < 3]                       # visual meshes only
        self._local = []                                                 # (geom, area, local surface centre)
        for g in self.jaw_geoms:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
            a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
            areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
            cent = ((a + b + c) / 3 * areas[:, None]).sum(0) / areas.sum()
            self._local.append((g, float(areas.sum()), cent))

    def set_pose(self, q_arm, jaw):
        self.d.qpos[:N_ARM] = q_arm
        self.d.qpos[N_ARM] = jaw
        self.mujoco.mj_kinematics(self.m, self.d)

    def anchor(self, q_arm=None, jaw=None):
        """3D anchor point on the jaws (world = base frame), for the pose set last or the one given."""
        if q_arm is not None:
            self.set_pose(q_arm, jaw)
        tot, acc = 0.0, np.zeros(3)
        for g, area, c in self._local:
            acc += area * (self.d.geom_xpos[g] + self.d.geom_xmat[g].reshape(3, 3) @ c)
            tot += area
        return acc / tot


class JawRenderer:
    """Renders which pixels the jaws cover for a given camera pose (the robot model's own silhouette,
    including what the rest of the arm hides). Used for the bias correction."""

    def __init__(self, arm, width, height):
        import mujoco
        self.arm, self.w, self.h = arm, width, height
        m = arm.m
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
        m.vis.global_.offheight = max(m.vis.global_.offheight, height)
        self.cid = 0                                                     # reuse the model's first camera
        self.r = mujoco.Renderer(m, height, width)
        self.r.enable_segmentation_rendering()
        self.jaw = np.array(arm.jaw_geoms)
        self.geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)

    def jaw_mask(self, R_wc, pos, K):
        import mujoco
        m = self.arm.m
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(R_wc).flatten())
        m.cam_pos[self.cid] = pos
        m.cam_quat[self.cid] = q
        m.cam_fovy[self.cid] = np.rad2deg(2 * np.arctan(self.h / (2 * K[1, 1])))
        mujoco.mj_camlight(m, self.arm.d)                                # camera pose into the data
        self.r.update_scene(self.arm.d, camera=self.cid)
        seg = self.r.render()
        return np.isin(seg[..., 0], self.jaw) & (seg[..., 1] == self.geom_type)

    def close(self):
        try:
            self.r.close()
        except Exception:  # noqa: BLE001
            pass


# ----------------------------------------------------------------------------- detection

def mask_centroid(mask, min_pixels=40):
    ys, xs = np.nonzero(mask)
    if len(xs) < min_pixels:
        return None
    return np.array([xs.mean(), ys.mean()])


class YoloGripperDetector:
    """images {cam: RGB} -> {cam: (u, v) centre of the best gripper mask, or None} (your YOLO-seg model)."""

    def __init__(self, weights, imgsz=480, conf=0.25, device=None):
        from ultralytics import YOLO
        from platform_util import auto_device
        self.model = YOLO(weights)
        self.imgsz, self.conf, self.device = imgsz, conf, auto_device(device)

    def __call__(self, images):
        cams = list(images)
        batch = [cv2.cvtColor(np.ascontiguousarray(images[c]), cv2.COLOR_RGB2BGR) for c in cams]
        results = self.model.predict(batch, imgsz=self.imgsz, conf=self.conf, device=self.device,
                                     retina_masks=True, verbose=False)
        out = {}
        for cam, img, r in zip(cams, batch, results):
            best = None
            if r.masks is not None and len(r.boxes):
                masks = r.masks.data.cpu().numpy() > 0.5
                for k, (c, s) in enumerate(zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist())):
                    if self.model.names[c] in GRIPPER_CLASSES and (best is None or s > best[1]):
                        best = (k, s)
            if best is None:
                out[cam] = None
                continue
            m = masks[best[0]]
            if m.shape != img.shape[:2]:
                m = cv2.resize(m.astype(np.uint8), img.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
            out[cam] = mask_centroid(m)
        return out


# ----------------------------------------------------------------------------- solving

def _cam_from_cv(rvec, tvec):
    """OpenCV world->camera (rvec, tvec) -> (R_wc in MuJoCo camera convention, camera centre)."""
    R_cw, _ = cv2.Rodrigues(rvec)
    return R_cw.T @ FLIP, (-R_cw.T @ tvec.reshape(3))


def _cv_from_cam(R_wc, pos):
    R_cw = (R_wc @ FLIP).T
    return cv2.Rodrigues(R_cw)[0], (-R_cw @ np.asarray(pos)).reshape(3, 1)


def _project(pts, rvec, tvec, K):
    return cv2.projectPoints(np.asarray(pts, np.float64).reshape(-1, 1, 3), rvec, tvec, K, None)[0].reshape(-1, 2)


def solve_camera(uv, anchors, poses, K, size, arm=None, ransac_px=15.0, refine_rounds=3, log=None):
    """Pose of one camera from observed gripper centres.

    uv:      (N, 2) observed mask centres, NaN where the gripper was not found
    anchors: (N, 3) jaw anchor points in the base frame (forward kinematics)
    poses:   N (q_arm, jaw) tuples, for the bias correction (needs arm)
    Returns a dict with R_wc, pos, rms_px, inliers (indices) or None."""
    uv = np.asarray(uv, float)
    anchors = np.asarray(anchors, float)
    ok = np.where(np.isfinite(uv).all(1))[0]
    if len(ok) < 6:
        return None
    K = np.asarray(K, float)
    found, rvec, tvec, inl = cv2.solvePnPRansac(anchors[ok], uv[ok], K, None, iterationsCount=1000,
                                                reprojectionError=ransac_px, confidence=0.999,
                                                flags=cv2.SOLVEPNP_SQPNP)
    if not found or inl is None or len(inl) < 6:
        return None
    idx = ok[inl.ravel()]
    rvec, tvec = cv2.solvePnPRefineLM(anchors[idx], uv[idx], K, None, rvec, tvec)
    offsets = np.zeros_like(uv)
    renderer = JawRenderer(arm, *size) if (arm is not None and refine_rounds > 0) else None
    try:
        for rnd in range(refine_rounds if renderer else 0):
            R_wc, pos = _cam_from_cv(rvec, tvec)
            keep = []
            for i in ok:
                arm.set_pose(*poses[i])
                c_pred = mask_centroid(renderer.jaw_mask(R_wc, pos, K))
                if c_pred is None:                                   # the model says the jaws are hidden
                    continue
                offsets[i] = c_pred - _project(anchors[i], rvec, tvec, K)[0]
                keep.append(i)
            keep = np.array(keep)
            if len(keep) < 6:
                break
            corr = uv - offsets
            err = np.linalg.norm(_project(anchors[keep], rvec, tvec, K) - corr[keep], axis=1)
            thr = max(4.0, 3.0 * np.median(err))                     # drop detections that do not fit
            idx = keep[err < thr]
            if len(idx) < 6:
                idx = keep
            rvec, tvec = cv2.solvePnPRefineLM(anchors[idx], corr[idx], K, None, rvec, tvec)
            if log:
                log(f"    refine {rnd + 1}: {len(idx)} points, median residual {np.median(err):.2f} px")
    finally:
        if renderer:
            renderer.close()
    R_wc, pos = _cam_from_cv(rvec, tvec)
    res = np.linalg.norm(_project(anchors[idx], rvec, tvec, K) - (uv - offsets)[idx], axis=1)
    return {"R_wc": R_wc, "pos": pos, "rms_px": float(np.sqrt(np.mean(res ** 2))), "inliers": idx.tolist(),
            "n_detected": int(len(ok))}


def default_intrinsics(width, height, fovy_deg=45.0):
    f = height / (2 * np.tan(np.deg2rad(fovy_deg) / 2))
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


def calibrate(samples, intrinsics, sizes, arm, log=print, refine_rounds=3):
    """samples: list of {"q": q_arm (rad), "jaw": rad, "uv": {cam: (u, v) or None}}.
    intrinsics/sizes: {cam: K}, {cam: (width, height)}. Returns {cam: result dict}."""
    anchors = np.array([arm.anchor(s["q"], s["jaw"]) for s in samples])
    poses = [(np.asarray(s["q"]), s["jaw"]) for s in samples]
    out = {}
    for cam in intrinsics:
        uv = np.array([s["uv"].get(cam) if s["uv"].get(cam) is not None else [np.nan, np.nan] for s in samples],
                      float)
        log(f"  {cam}: gripper found in {int(np.isfinite(uv).all(1).sum())}/{len(samples)} poses")
        out[cam] = solve_camera(uv, anchors, poses, intrinsics[cam], sizes[cam], arm=arm, refine_rounds=refine_rounds,
                                log=log)
        if out[cam] is None:
            log(f"  {cam}: FAILED (too few usable gripper detections)")
        else:
            r = out[cam]
            log(f"  {cam}: position {np.round(r['pos'] * 100, 1)} cm, reprojection RMS {r['rms_px']:.2f} px, "
                f"{len(r['inliers'])} points used")
    return out


def save_calibration(path, results, intrinsics, sizes, extra=None):
    cams = {}
    for cam, r in results.items():
        if r is None:
            continue
        w, h = sizes[cam]
        cams[cam] = {"intrinsics": np.asarray(intrinsics[cam]).tolist(), "width": int(w), "height": int(h),
                     "camera_position_world_m": np.asarray(r["pos"]).tolist(),
                     "camera_rotation_world_from_camera": np.asarray(r["R_wc"]).tolist(),
                     "rms_px": r["rms_px"], "points_used": len(r["inliers"])}
    data = {"method": "arm (gripper keypoints + solvePnP)", "frame": "robot base (MuJoCo world)",
            "rotation_convention": "MuJoCo camera: x right, y up, looks down -z",
            "created": _dt.datetime.now().isoformat(timespec="seconds"), "cameras": cams}
    if extra:
        data.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return data


# ----------------------------------------------------------------------------- robot server run

def collect_from_robot(url, targets, detector, cameras, arm, log=print):
    """Move the arm through the joint targets with robot_server.py (POST /move_joints) and record detections."""
    from arm_skills import RemoteRobot, JOINT_KEYS, _request
    robot = RemoteRobot(url)
    samples, images_seen = [], None
    probe = urllib.request.Request(url.rstrip("/") + "/move_joints", data=b"{bad", method="POST")
    try:
        urllib.request.urlopen(probe, timeout=5)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise SystemExit("robot_server.py is running the OLD code without /move_joints: stop it (Ctrl-C) and "
                             "start it again, then rerun this script.")
    for i, q_target in enumerate(targets):
        r = json.loads(_request(url.rstrip("/") + "/move_joints", {"q": np.asarray(q_target).tolist()}, timeout=120))
        if not r.get("ok"):
            log(f"  pose {i + 1}/{len(targets)}: skipped ({r.get('reason') or r.get('error')})")
            continue
        obs = robot.get_observation()
        images = {c: np.asarray(obs[c]) for c in cameras}
        images_seen = images
        q = np.deg2rad([obs[k] for k in JOINT_KEYS[:N_ARM]])          # measured, not commanded
        uv = detector(images)
        samples.append({"q": q, "jaw": gripper_to_jaw(obs[JOINT_KEYS[5]]), "uv": uv})
        log(f"  pose {i + 1}/{len(targets)}: " + ", ".join(f"{c} {'ok' if uv.get(c) is not None else 'not seen'}"
                                                            for c in cameras))
    try:
        _request(url.rstrip("/") + "/home", {}, timeout=120)
    except Exception:  # noqa: BLE001
        pass
    return samples, images_seen


def detector_from_segmenter(segmenter):
    """Reuse an already loaded vision_source.YoloSegmenter ({cam: [(class, mask, conf)]}) as gripper detector."""
    def detect(images):
        out = {}
        for cam, dets in segmenter(images).items():
            g = [d for d in dets if d[0] in GRIPPER_CLASSES]
            out[cam] = mask_centroid(max(g, key=lambda d: d[2])[1]) if g else None
        return out
    return detect


def calibrate_local(sorter, robot, detector, cameras, out_path, n_poses=25, fovy=45.0, log=print):
    """Calibrate in the same process (no servers): the Sorter moves the arm, robot.get_observation() gives
    images and measured joints. Writes out_path and returns it (None if a camera could not be solved)."""
    arm = ArmModel()
    targets = default_targets(arm, n=n_poses)
    log(f"calibrating the cameras: the arm visits {len(targets)} poses ...")
    samples, images = [], None
    for q in targets:
        sorter.move(np.asarray(q), 0.0, 1.5, settle=0.6)                    # gripper open
        obs = robot.get_observation()
        images = {c: np.asarray(obs[c]) for c in cameras}
        from arm_skills import JOINT_KEYS
        samples.append({"q": np.deg2rad([obs[k] for k in JOINT_KEYS[:N_ARM]]),
                        "jaw": gripper_to_jaw(obs[JOINT_KEYS[5]]), "uv": detector(images)})
    sorter.go_home()
    sizes = {c: (images[c].shape[1], images[c].shape[0]) for c in cameras}
    intr = {c: default_intrinsics(*sizes[c], fovy) for c in cameras}
    results = calibrate(samples, intr, sizes, arm, log=log)
    save_calibration(out_path, results, intr, sizes)
    if any(results.get(c) is None for c in cameras):
        return None
    return out_path


def calibrate_remote(url, detector, cameras, out_path, n_poses=25, fovy=45.0, log=print):
    """Same through robot_server.py (POST /move_joints)."""
    arm = ArmModel()
    samples, images = collect_from_robot(url, default_targets(arm, n=n_poses), detector, cameras, arm, log=log)
    if not samples:
        return None
    sizes = {c: (images[c].shape[1], images[c].shape[0]) for c in cameras}
    intr = {c: default_intrinsics(*sizes[c], fovy) for c in cameras}
    results = calibrate(samples, intr, sizes, arm, log=log)
    save_calibration(out_path, results, intr, sizes)
    if any(results.get(c) is None for c in cameras):
        return None
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot-url", default=os.environ.get("ROBOT_URL", "http://127.0.0.1:8765"))
    ap.add_argument("--weights", default=os.environ.get("WEIGHTS") or os.path.join(ROOT, "runs", "seg", "randcam-5",
                                                                                   "weights", "best.pt"))
    ap.add_argument("--cameras", default="front,side")
    ap.add_argument("--fovy", type=float, default=45.0, help="vertical field of view (deg) when no --intrinsics")
    ap.add_argument("--intrinsics", default=None,
                    help="JSON {camera: 3x3 K} from a checkerboard calibration (real cameras)")
    ap.add_argument("--out", default=os.path.join(ROOT, "calibration.json"))
    ap.add_argument("--poses", type=int, default=25)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cameras = [c.strip() for c in args.cameras.split(",") if c.strip()]
    arm = ArmModel()
    detector = YoloGripperDetector(args.weights, device=args.device)
    targets = default_targets(arm, n=args.poses)
    print(f"moving the arm through {len(targets)} calibration poses (keep the table clear) ...", flush=True)
    samples, images = collect_from_robot(args.robot_url, targets, detector, cameras, arm)
    if not samples:
        sys.exit("no poses recorded")
    sizes = {c: (images[c].shape[1], images[c].shape[0]) for c in cameras}
    if args.intrinsics:
        with open(args.intrinsics, encoding="utf-8") as f:
            given = json.load(f)
        intr = {c: np.array(given[c], float) for c in cameras}
    else:
        intr = {c: default_intrinsics(*sizes[c], args.fovy) for c in cameras}
    print("solving camera poses ...", flush=True)
    results = calibrate(samples, intr, sizes, arm)
    save_calibration(args.out, results, intr, sizes)
    print(f"saved {args.out}  (use it with: perception/backend.py --calibration {args.out})")


if __name__ == "__main__":
    main()
