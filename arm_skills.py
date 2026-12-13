"""Arm skills shared by the one-process app and the three-process setup.

The robot side (LeRobot) knows *how* to move: inverse kinematics on the robot's own
model and smooth joint-space moves sent as LeRobot actions. The backend only says
*what and where*: "pick the block at (x, y, z) with yaw", "place it at (x, y) on a
surface at height z".

    LocalArm   - the skills run in this process (perception/pick_place_vision.py without --robot-url)
    RemoteArm  - the same skills over HTTP, served by robot_server.py (the LeRobot process)
    RemoteRobot- camera frames + joints from robot_server.py, shaped like LeRobot's get_observation()
"""

import io
import json
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np

ENV_STATE_KEY = "observation.environment_state"
JOINT_KEYS = ("shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos",
              "gripper.pos")


# ----------------------------------------------------------------------------- motions (robot side)

def pick_motion(sorter, position, yaw, half_size=None):
    """Hover, go down around the block, close, lift. Returns (True, grasp_yaw) or (False, reason).

    Blocks have different length and width: with half_size given, the jaws close across the
    shorter side (2 of the 4 symmetric jaw angles); otherwise all 4 are tried."""
    from pick_place import solve_ik_multi
    from sorter import GRIP_CLOSED, GRIP_OPEN, MAX_IK_ERROR
    p = np.asarray(position, float)
    q_now = np.concatenate([sorter.q, [0.0]])
    ks = range(4)
    if half_size is not None and abs(half_size[0] - half_size[1]) > 0.0015:
        # the jaws close along the jaw frame's x axis = the block's x axis at k = 0, 2
        ks = (1, 3) if half_size[0] > half_size[1] else (0, 2)
    best = None
    for k in ks:
        y = float(yaw) + k * np.pi / 2
        q, e = solve_ik_multi(sorter.kin, q_now, p + [0, 0, 0.004], y)
        score = e * 1000 + 0.02 * abs(q[4] - q_now[4])
        if best is None or score < best[0]:
            best = (score, y, q, e)
    _, gyaw, q_low, err = best
    if err > MAX_IK_ERROR:
        return False, "out of reach"
    q_hover, _ = sorter.ik(p + [0, 0, 0.045], gyaw, q_low)
    sorter.move(q_hover, GRIP_OPEN, 1.2)
    sorter.move(q_low, GRIP_OPEN, 0.8)
    sorter.move(q_low, GRIP_CLOSED, 0.6)
    q_lift, _ = sorter.ik(p + [0, 0, 0.07], gyaw, q_low)
    sorter.move(q_lift, GRIP_CLOSED, 0.9)
    return True, float(gyaw)


def place_motion(sorter, held_position, held_half_z, grasp_yaw, xy, surface_z):
    """Put the held block with its centre over xy, resting on a surface at height surface_z
    (0 = table, else the top of the block it is stacked on). Returns True, or False if out of reach."""
    from pick_place import solve_ik_multi, target_rot
    from sorter import GRIP_CLOSED, GRIP_OPEN, MAX_IK_ERROR
    held_position = np.asarray(held_position, float)
    z = surface_z + held_half_z + (0.004 if surface_z > 0 else 0.003)
    want = np.array([xy[0], xy[1], z])
    site_pos, site_R = sorter.grasp_pose(sorter.measured_q())
    off_local = site_R.T @ (held_position - site_pos)          # block centre relative to the grasp point
    best = None
    for k in range(4):                                          # 4 symmetric jaw angles, keep the best
        yaw_k = grasp_yaw + k * np.pi / 2
        tgt_k = want - target_rot(yaw_k) @ off_local
        q_k, err_k = solve_ik_multi(sorter.kin, np.concatenate([sorter.q, [0.0]]), tgt_k, yaw_k)
        score = err_k * 1000 + 0.02 * abs(q_k[4] - sorter.q[4])
        if best is None or score < best[0]:
            best = (score, yaw_k, tgt_k, q_k, err_k)
    _, yaw, tgt, q_low, err = best
    if err > MAX_IK_ERROR:
        return False
    q_carry, _ = sorter.ik(tgt + [0, 0, 0.06], yaw, q_low)
    sorter.move(q_carry, GRIP_CLOSED, 1.5)
    sorter.move(q_low, GRIP_CLOSED, 0.9)
    sorter.move(q_low, GRIP_OPEN, 0.5)
    q_up, _ = sorter.ik(tgt + [0, 0, 0.05], yaw, q_low)
    sorter.move(q_up, GRIP_OPEN, 0.7)
    return True


def put_back_motion(sorter, position, grasp_yaw):
    """Lower the held block back where it came from and let go."""
    from sorter import GRIP_CLOSED, GRIP_OPEN
    q_low, _ = sorter.ik(np.asarray(position, float) + [0, 0, 0.004], grasp_yaw, sorter.q)
    sorter.move(q_low, GRIP_CLOSED, 1.2)
    sorter.move(q_low, GRIP_OPEN, 0.5)


def open_motion(sorter):
    from sorter import GRIP_OPEN
    sorter.move(sorter.q, GRIP_OPEN, 0.3)


def grasp_point(sorter):
    return sorter.grasp_pose(sorter.measured_q())[0]


# ----------------------------------------------------------------------------- decisions (backend side)

def find_held(objects, gripper_point):
    """The seen block between the jaws: near the grasp point and lifted off the table."""
    best = None
    for o in objects:
        d = np.linalg.norm(o.position - gripper_point)
        if d < 0.03 and o.position[2] > o.half_size[2] + 0.02 and (best is None or d < best[0]):
            best = (d, o)
    return None if best is None else best[1]


def surface_under(xy, objects, held_position):
    """Top height of whatever sits at xy (0 = table), ignoring the held block."""
    xy = np.asarray(xy, float)[:2]
    top = 0.0
    for o in objects:
        if np.linalg.norm(o.position - held_position) < 0.01:
            continue
        if np.linalg.norm(o.position[:2] - xy) < 0.02 and o.position[2] < 0.1:
            top = max(top, float(o.position[2] + o.half_size[2]))
    return top


# ----------------------------------------------------------------------------- the two arm flavours

class LocalArm:
    """Skills in this process (the robot object is a LeRobot SimRobot)."""

    def __init__(self, sorter):
        self.sorter = sorter

    def pick(self, position, yaw, half_size=None):
        return pick_motion(self.sorter, position, yaw, half_size)

    def place(self, held_position, held_half_z, grasp_yaw, xy, surface_z):
        return place_motion(self.sorter, held_position, held_half_z, grasp_yaw, xy, surface_z)

    def put_back(self, position, grasp_yaw):
        put_back_motion(self.sorter, position, grasp_yaw)

    def open(self):
        open_motion(self.sorter)

    def home(self):
        self.sorter.go_home()

    def grasp_point(self):
        return grasp_point(self.sorter)


class RemoteError(RuntimeError):
    pass


def _request(url, payload=None, timeout=120.0):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, method="GET" if data is None else "POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as exc:
        raise RemoteError(f"{url}: HTTP {exc.code} {exc.read().decode(errors='replace')}") from exc
    except urllib.error.URLError as exc:
        raise RemoteError(f"cannot reach the robot server at {url} ({exc.reason}). "
                          "Is robot_server.py running (terminal 2 in the README)?") from exc


class RemoteRobot:
    """Looks like a LeRobot robot to VisionSource: get_observation() gives camera images and joints."""

    def __init__(self, url):
        self.url = url.rstrip("/")
        self.latest = SimpleNamespace(obs={})
        self.info = json.loads(_request(self.url + "/health", timeout=5))

    def get_observation(self):
        raw = _request(self.url + "/observation", timeout=10)
        z = np.load(io.BytesIO(raw), allow_pickle=False)
        obs = {k[4:]: z[k] for k in z.files if k.startswith("cam_")}
        for name, v in zip(JOINT_KEYS, z["joints"]):
            obs[name] = float(v)
        # simulator truth, only used to print the vision error; never used for motion
        self.latest = SimpleNamespace(obs={ENV_STATE_KEY: z["env_state"][None]} if "env_state" in z.files else {})
        return obs

    def disconnect(self):
        pass


class RemoteArm:
    """Skills served by robot_server.py. Each motion is one blocking HTTP call; while it runs,
    while_waiting() is called repeatedly (the backend uses it to keep the live view moving)."""

    def __init__(self, url, while_waiting=None, poll=0.08):
        self.url = url.rstrip("/")
        self.while_waiting = while_waiting
        self.poll = poll

    def _motion(self, path, payload):
        box = {}

        def run():
            try:
                box["result"] = json.loads(_request(self.url + path, payload, timeout=300))
            except Exception as exc:  # noqa: BLE001
                box["error"] = exc
        t = threading.Thread(target=run, daemon=True)
        t.start()
        while t.is_alive():
            if self.while_waiting is not None:
                try:
                    self.while_waiting()
                except Exception as exc:  # noqa: BLE001  (a view hiccup must not stop the arm)
                    print(f"  (live view: {exc})")
            time.sleep(self.poll)
        if "error" in box:
            raise box["error"]
        res = box["result"]
        if res.get("error"):
            raise RemoteError(res["error"])
        return res

    def pick(self, position, yaw, half_size=None):
        payload = {"position": list(map(float, position)), "yaw": float(yaw)}
        if half_size is not None:
            payload["half_size"] = list(map(float, half_size))
        r = self._motion("/pick", payload)
        return (True, r["grasp_yaw"]) if r["ok"] else (False, r.get("reason", "failed"))

    def place(self, held_position, held_half_z, grasp_yaw, xy, surface_z):
        r = self._motion("/place", {"held_position": list(map(float, held_position)),
                                    "held_half_z": float(held_half_z), "grasp_yaw": float(grasp_yaw),
                                    "xy": [float(xy[0]), float(xy[1])], "surface_z": float(surface_z)})
        return bool(r["ok"])

    def put_back(self, position, grasp_yaw):
        self._motion("/put_back", {"position": list(map(float, position)), "grasp_yaw": float(grasp_yaw)})

    def open(self):
        self._motion("/open", {})

    def home(self):
        self._motion("/home", {})

    def grasp_point(self):
        return np.asarray(json.loads(_request(self.url + "/state", timeout=10))["grasp_point"], float)
