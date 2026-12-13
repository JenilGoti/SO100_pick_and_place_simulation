"""Put the simulator's cameras somewhere else (opt-in), to try the arm-based calibration in the real workflow.

Set SO100_CAMERAS in the terminal that runs the simulation (lerobot-env-server, or robot_server.py without
--endpoint). Nothing changes when it is not set.

    SO100_CAMERAS=random          new random places on every start
    SO100_CAMERAS=random:7        random places from seed 7 (repeatable)
Random places follow the rules below: both cameras see the whole setup (SETUP_BOX) fully in the picture,
they are at least 90 degrees apart around the table, and 0.70-0.90 m from the middle of the setup.

    SO100_CAMERAS=cams.json       your own places: {"front": {"pos": [x, y, z], "look_at": [x, y, z]}, "side": {...}}
                                  (metres, robot base frame; optional "roll_deg")

The backend does NOT get these poses: it has to find them with perception/calibrate.py.
"""

import json
import os

import numpy as np

WORK_CENTER = np.array([0.0, -0.135, 0.10])     # middle of the whole setup (table work area + arm)
# The whole setup every camera must see, fully inside the picture: pick zone, plates/stations, the arm base
# and the height the arm reaches during calibration (x, y, z ranges in m, robot base frame).
SETUP_BOX = ((-0.20, 0.20), (-0.30, 0.03), (0.0, 0.25))
IMAGE_SIZE = (640, 480)
FOVY_DEG = 45.0
COVER_MARGIN = 0.03                      # keep the setup this share of the picture away from its edges


def look_at(pos, target, roll=0.0):
    """World-from-camera rotation (MuJoCo camera: x right, y up, looks down -z)."""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    c, s = np.cos(roll), np.sin(roll)
    x, y = c * x + s * y, -s * x + c * y
    return np.column_stack([x, y, -f])


# Rules for random camera places (used everywhere random cameras are made: the simulator, the dataset
# generator and the calibration test). Angles are around the work area, seen from above; -90 deg = in front.
AZIMUTH_RANGE_DEG = (-175.0, -5.0)       # in front of / beside the arm, never behind it
MIN_SEPARATION_DEG = 90.0                # the two cameras are at least this far apart around the table
DISTANCE_RANGE_M = (0.70, 0.90)          # camera to the middle of the setup (closer cannot fit it all in view)
ELEVATION_RANGE_DEG = (25.0, 60.0)       # height angle above the table
ROLL_RANGE_DEG = (-8.0, 8.0)
AIM_JITTER_M = (0.03, 0.03)              # x, y spread of the point each camera looks at


def camera_at(azimuth_deg, elevation_deg, distance, target=WORK_CENTER, roll_deg=0.0):
    az, el = np.deg2rad(azimuth_deg), np.deg2rad(elevation_deg)
    target = np.asarray(target, float)
    pos = target + distance * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return pos, look_at(pos, target, np.deg2rad(roll_deg))


def covers_setup(pos, R, size=IMAGE_SIZE, fovy_deg=FOVY_DEG, margin=COVER_MARGIN):
    """True if all 8 corners of SETUP_BOX are inside the picture (with a margin) and in front of the camera."""
    w, h = size
    corners = np.array([[x, y, z] for x in SETUP_BOX[0] for y in SETUP_BOX[1] for z in SETUP_BOX[2]])
    f = h / (2 * np.tan(np.deg2rad(fovy_deg) / 2))
    pc = (corners - np.asarray(pos, float)) @ R
    depth = -pc[:, 2]
    if np.any(depth < 0.05):
        return False
    u = w / 2 + f * pc[:, 0] / depth
    v = h / 2 - f * pc[:, 1] / depth
    return bool(np.all((u > margin * w) & (u < (1 - margin) * w) & (v > margin * h) & (v < (1 - margin) * h)))


def random_camera(rng, azimuth_deg=None, tries=200):
    """A random camera that sees the whole setup (resampled until covers_setup() is true)."""
    for _ in range(tries):
        cam = _random_camera_once(rng, azimuth_deg)
        if covers_setup(*cam):
            return cam
    raise RuntimeError("no camera place found that covers the whole setup; widen DISTANCE_RANGE_M")


def _random_camera_once(rng, azimuth_deg=None):
    az = rng.uniform(*AZIMUTH_RANGE_DEG) if azimuth_deg is None else azimuth_deg
    target = WORK_CENTER + [rng.uniform(-AIM_JITTER_M[0], AIM_JITTER_M[0]),
                            rng.uniform(-AIM_JITTER_M[1], AIM_JITTER_M[1]), 0.0]
    return camera_at(az, rng.uniform(*ELEVATION_RANGE_DEG), rng.uniform(*DISTANCE_RANGE_M), target,
                     rng.uniform(*ROLL_RANGE_DEG))


def random_camera_pair(rng, names=("front", "side"), min_separation_deg=MIN_SEPARATION_DEG):
    """Two random cameras at least min_separation_deg apart around the table (good triangulation)."""
    lo, hi = AZIMUTH_RANGE_DEG
    if hi - lo < min_separation_deg:
        raise ValueError("azimuth range is narrower than the required separation")
    while True:
        a, b = rng.uniform(lo, hi, 2)
        if abs(a - b) < min_separation_deg:
            continue
        pair = {names[0]: random_camera(rng, a), names[1]: random_camera(rng, b)}
        if separation_deg(pair[names[0]][0], pair[names[1]][0]) >= min_separation_deg:   # also after aim jitter
            return pair


def separation_deg(pos_a, pos_b, center=WORK_CENTER):
    """Angle between two cameras around the table (seen from above)."""
    da, db = (np.asarray(p, float)[:2] - center[:2] for p in (pos_a, pos_b))
    return float(np.degrees(np.arccos(np.clip(da @ db / np.linalg.norm(da) / np.linalg.norm(db), -1, 1))))


def set_cameras(m, poses, fovy=None):
    """poses {name: (pos, R_world_from_camera)} -> move the model's world cameras."""
    import mujoco
    for name, (pos, R) in poses.items():
        cid = m.camera(name).id
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=float).flatten())
        m.cam_pos[cid] = pos
        m.cam_quat[cid] = q
        if fovy is not None:
            m.cam_fovy[cid] = fovy


def poses_from_setting(setting, names=("front", "side")):
    if not setting:
        return None
    if setting.startswith("random"):
        seed = int(setting.split(":", 1)[1]) if ":" in setting else None
        return random_camera_pair(np.random.default_rng(seed), names)
    with open(setting, encoding="utf-8") as f:
        spec = json.load(f)
    return {n: (np.asarray(c["pos"], float),
                look_at(c["pos"], c.get("look_at", WORK_CENTER), np.deg2rad(c.get("roll_deg", 0.0))))
            for n, c in spec.items()}


def apply_from_env(m, var="SO100_CAMERAS", log=print):
    """Move the cameras if SO100_CAMERAS is set; returns the poses used (or None)."""
    poses = poses_from_setting(os.environ.get(var, "").strip())
    if poses:
        set_cameras(m, poses)
        if log:
            log("cameras moved (" + os.environ[var] + "): " +
                ", ".join(f"{n} at {np.round(p * 100, 1)} cm" for n, (p, _) in poses.items()) +
                (f", {separation_deg(*[p for p, _ in poses.values()]):.0f} deg apart" if len(poses) == 2 else "") +
                "  -> run perception/calibrate.py before the backend")
    return poses
