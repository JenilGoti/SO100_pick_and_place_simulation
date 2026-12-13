"""Rule-based sorter: sees objects, picks each one and places it in its station.

It drives the arm only through LeRobot's robot interface (``robot.send_action``
with the SO follower action names: joint angles in degrees, gripper 0=open,
100=closed), like a real follower arm. Object poses come from an ObjectSource,
so the simulator's ground truth can later be swapped for camera-based detection.

A robot-only copy of the MuJoCo model is used for kinematics (inverse
kinematics and the gripper's position), the way a real controller uses the
robot's URDF; it never reads the simulated objects.
"""

import mujoco
import numpy as np

import task_config as tc
from objects import DetectedObject, ObjectSource
from pick_place import N_ARM, best_grasp, build_model, solve_ik, solve_ik_multi, target_rot

JOINTS = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
HOME = np.array([0.0, -1.9, 1.75, 1.2, 0.0])     # radians, same as the scene's reset pose
GRIP_OPEN, GRIP_CLOSED = 0.0, 100.0
MAX_IK_ERROR = 0.003                              # metres; worse means "out of reach"


class Sorter:
    def __init__(self, robot, source: ObjectSource, rules=None, fps=25, log=print, on_step=None):
        self.robot = robot
        self.source = source
        self.rules = dict(tc.RULES if rules is None else rules)
        self.fps = fps
        self.log = log
        self.on_step = on_step            # called as on_step(observation, action) after every action
        self.status = ""                  # what the sorter is doing, for displays
        self.pick_target = None           # centre of the object being picked (detected)
        self.place_target = None          # (station name, station centre xy)
        self.kin = build_model(n_blocks=0, show_place_zone=False)
        self.kd = mujoco.MjData(self.kin)
        self.grasp_site = self.kin.site("grasp").id
        obs = robot.get_observation()
        self.q = np.deg2rad([obs[j] for j in JOINTS[:N_ARM]])   # last commanded arm target (rad)
        self.grip = float(obs[JOINTS[-1]])

    # ------------------------------------------------------------ low level
    def measured_q(self):
        obs = self.robot.get_observation()
        return np.deg2rad([obs[j] for j in JOINTS[:N_ARM]])

    def grasp_pose(self, q):
        """World position and rotation of the grasp point for arm angles q (forward kinematics)."""
        self.kd.qpos[:N_ARM] = q
        mujoco.mj_kinematics(self.kin, self.kd)
        return self.kd.site_xpos[self.grasp_site].copy(), self.kd.site_xmat[self.grasp_site].reshape(3, 3).copy()

    def send(self, q, grip):
        action = dict(zip(JOINTS, [*np.rad2deg(q).tolist(), float(grip)]))
        self.robot.send_action(action)
        if self.on_step is not None:
            self.on_step(self.robot.get_observation(), action)

    def move(self, q, grip, duration, settle=0.15):
        """Smooth joint-space move to (q, grip), sent one action per control step."""
        q0, g0 = self.q.copy(), self.grip
        q1 = np.asarray(q, dtype=float)
        steps = max(1, int(round(duration * self.fps)))
        for k in range(1, steps + 1):
            if self.robot.episode_ended:
                raise RuntimeError("episode ended (step limit) before the sort finished")
            s = k / steps
            s = s * s * (3 - 2 * s)
            self.send(q0 + s * (q1 - q0), g0 + s * (grip - g0))
        for _ in range(int(round(settle * self.fps))):
            self.send(q1, grip)
        self.q, self.grip = q1, float(grip)

    def ik(self, pos, yaw, q_from):
        return solve_ik(self.kin, np.concatenate([q_from, [0.0]]), pos, yaw)

    # ------------------------------------------------------------ perception helpers
    def held_object(self, objects):
        """The object between the jaws: close to the grasp point and lifted off the table."""
        pos, _ = self.grasp_pose(self.measured_q())
        best = None
        for o in objects:
            dist = np.linalg.norm(o.position - pos)
            if dist < 0.03 and o.position[2] > o.half_size[2] + 0.02 and (best is None or dist < best[0]):
                best = (dist, o)
        return None if best is None else best[1]

    def station_top(self, station, objects, exclude=None):
        """Height of the top of whatever already sits in a station (0 = empty pad)."""
        top = 0.0
        for o in objects:
            if o is exclude or tc.station_of(o.position[:2]) != station:
                continue
            top = max(top, o.position[2] + o.half_size[2])
        return top

    # ------------------------------------------------------------ pick and place
    def pick(self, obj: DetectedObject):
        """Grasp and lift obj. Returns (held object, grasp yaw) or (None, reason)."""
        p = obj.position
        yaw, q_low, err = best_grasp(self.kin, np.concatenate([self.q, [0.0]]), p + [0, 0, 0.004], obj.yaw)
        if err > MAX_IK_ERROR:
            return None, "out of reach"
        q_hover, _ = self.ik(p + [0, 0, 0.045], yaw, q_low)
        self.move(q_hover, GRIP_OPEN, 1.2)               # hover above the object
        self.move(q_low, GRIP_OPEN, 0.8)                 # down around it
        self.move(q_low, GRIP_CLOSED, 0.6)               # squeeze
        q_lift, _ = self.ik(p + [0, 0, 0.07], yaw, q_low)
        self.move(q_lift, GRIP_CLOSED, 0.9)              # lift
        held = self.held_object(self.source.detect(self.robot))
        if held is None:
            self.move(q_lift, GRIP_OPEN, 0.3)
            return None, "missed grasp"
        return held, yaw

    def place(self, held: DetectedObject, grasp_yaw, station, objects):
        """Put the held object on the station pad (or on top of what is already there)."""
        cx, cy = tc.STATIONS[station]
        top = self.station_top(station, objects, exclude=held)
        z = top + held.half_size[2] + (0.004 if top > 0 else 0.003)
        want = np.array([cx, cy, z])
        # Where the object sits relative to the grasp point, so the object centre (not the
        # grasp point) lands on the target.
        site_pos, site_R = self.grasp_pose(self.measured_q())
        off_local = site_R.T @ (held.position - site_pos)
        best = None
        for k in range(4):                               # 4 symmetric jaw angles, keep the best
            yaw_k = grasp_yaw + k * np.pi / 2
            tgt_k = want - target_rot(yaw_k) @ off_local
            q_k, err_k = solve_ik_multi(self.kin, np.concatenate([self.q, [0.0]]), tgt_k, yaw_k)
            score = err_k * 1000 + 0.02 * abs(q_k[4] - self.q[4])
            if best is None or score < best[0]:
                best = (score, yaw_k, tgt_k, q_k, err_k)
        _, yaw, tgt, q_low, err = best
        if err > MAX_IK_ERROR:
            return False
        q_carry, _ = self.ik(tgt + [0, 0, 0.06], yaw, q_low)
        self.move(q_carry, GRIP_CLOSED, 1.5)             # carry above the station
        self.move(q_low, GRIP_CLOSED, 0.9)               # lower
        self.move(q_low, GRIP_OPEN, 0.5)                 # release
        q_up, _ = self.ik(tgt + [0, 0, 0.05], yaw, q_low)
        self.move(q_up, GRIP_OPEN, 0.7)                  # back up
        return True

    def go_home(self):
        self.move(HOME, GRIP_OPEN, 1.2)

    # ------------------------------------------------------------ task loop
    def pending(self, objects, skipped):
        """Objects with a rule that are not yet in their station, nearest to the stations first."""
        todo = []
        for o in objects:
            station = self.rules.get(o.kind)
            if station is None or tc.station_of(o.position[:2]) == station:
                continue
            if any(np.linalg.norm(o.position[:2] - s) < 0.01 for s in skipped):
                continue
            todo.append(o)
        return sorted(todo, key=lambda o: -o.position[0])

    def run(self, max_attempts=2):
        """Sort everything. Returns a summary dict."""
        placed, failed, skipped = [], [], []
        while True:
            objects = self.source.detect(self.robot)
            todo = self.pending(objects, skipped)
            if not todo:
                break
            obj = todo[0]
            station = self.rules[obj.kind]
            self.log(f"{obj.label or obj.kind}: at {np.round(obj.position, 3).tolist()} -> station {station}")
            self.status = (f"{obj.kind} block at ({obj.position[0]:+.3f}, {obj.position[1]:+.3f}) m"
                           f" -> station {station}   [{len(placed)} placed]")
            self.pick_target = obj.position.copy()
            self.place_target = (station, np.array(tc.STATIONS[station]))
            held, info = None, ""
            for attempt in range(max_attempts):
                held, info = self.pick(obj)
                if held is not None:
                    break
                self.log(f"  pick failed ({info})" + (", retrying" if attempt + 1 < max_attempts else ""))
                if info == "out of reach":
                    break
                # re-detect: the object may have moved
                fresh = [o for o in self.source.detect(self.robot) if o.kind == obj.kind]
                if fresh:
                    obj = min(fresh, key=lambda o: np.linalg.norm(o.position - obj.position))
            if held is None:
                failed.append((obj.label or obj.kind, info))
                skipped.append(obj.position[:2].copy())
                continue
            objects = self.source.detect(self.robot)
            if not self.place(held, info, station, objects):
                self.log("  station out of reach, putting it back")
                self.place_back(held, info, obj)
                failed.append((obj.label or obj.kind, "station out of reach"))
                skipped.append(obj.position[:2].copy())
                continue
            placed.append((obj.label or obj.kind, station))
        self.pick_target = self.place_target = None
        self.status = f"Done: {len(placed)} placed, {len(failed)} not sorted"
        self.go_home()
        return {"placed": placed, "failed": failed}

    def place_back(self, held, grasp_yaw, original):
        """Lower the held object where it came from (used when its station can't be reached)."""
        q_low, _ = self.ik(original.position + [0, 0, 0.004], grasp_yaw, self.q)
        self.move(q_low, GRIP_CLOSED, 1.2)
        self.move(q_low, GRIP_OPEN, 0.5)
