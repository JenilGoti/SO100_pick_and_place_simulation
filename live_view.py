"""Live MuJoCo window that mirrors the sorting run in real time.

It shows what the robot controller sees and does: the arm pose from LeRobot's
observation, the objects from the ObjectSource / environment_state, a green
marker on the object being picked and a ring on its target station. It is a
mirror (it never steps physics), so it works the same with a local env or with
lerobot-env-server.

On macOS the MuJoCo window needs mjpython (Linux: plain python):
    .venv/bin/python .venv/bin/mjpython robot_server.py --viewer ...
"""

import time

import mujoco
import numpy as np

import task_config as tc
from pick_place import JAW_CLOSED, JAW_OPEN, N_ARM, block_names, build_model

GREEN = np.array([0.1, 0.9, 0.2, 0.6], dtype=np.float32)
STATION_RING = {n: np.array([*rgba[:3], 0.5], dtype=np.float32) for n, rgba in tc.STATION_RGBA.items()}
JOINTS = ("shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos")


class LiveViewer:
    def __init__(self, n_objects=5, fps=25, realtime=True):
        import mujoco.viewer

        stations = {n: (xy, tc.STATION_RGBA[n]) for n, xy in tc.STATIONS.items()}
        self.m = build_model(n_blocks=n_objects, stations=stations, show_place_zone=False)
        self.d = mujoco.MjData(self.m)
        self.blocks = block_names(self.m)
        self.dt = 1.0 / fps
        self.realtime = realtime
        try:
            self.v = mujoco.viewer.launch_passive(self.m, self.d, show_left_ui=False, show_right_ui=False)
        except RuntimeError as exc:
            raise RuntimeError(
                f"{exc}\nOn macOS start this script with mjpython (.venv/bin/python .venv/bin/mjpython ...). "
                "On Linux the window needs a desktop session (DISPLAY set); on a headless machine use "
                "--video out.mp4 instead of --viewer."
            ) from exc
        with self.v.lock():
            self.v.cam.lookat[:] = [0, -0.17, 0.02]
            self.v.cam.distance = 0.75
            self.v.cam.azimuth = 90
            self.v.cam.elevation = -40
        self.t_next = time.perf_counter()

    def is_running(self):
        return self.v.is_running()

    def update(self, obs, env_state, status="", pick=None, place=None):
        """Mirror one control step. obs: LeRobot observation; env_state: flat environment_state."""
        d, m = self.d, self.m
        d.qpos[:N_ARM] = np.deg2rad([obs[j] for j in JOINTS])
        d.qpos[N_ARM] = JAW_OPEN + obs["gripper.pos"] / 100.0 * (JAW_CLOSED - JAW_OPEN)
        rows = np.asarray(env_state, dtype=float).reshape(-1, tc.OBJ_STRIDE)
        for name, row in zip(self.blocks, rows):
            jid = m.joint(f"{name}_free").id
            adr = m.jnt_qposadr[jid]
            if row[0] < 0:
                d.qpos[adr:adr + 3] = [0, 0, -1]          # unused slot: hide under the floor
                continue
            yaw = row[4]
            d.qpos[adr:adr + 3] = row[1:4]
            d.qpos[adr + 3:adr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            gid = m.geom(f"{name}_geom").id
            m.geom_rgba[gid] = tc.TYPE_RGBA[tc.OBJECT_TYPES[int(round(row[0]))]]
            m.geom_size[gid, :3] = row[5:8]                  # blocks have random sizes
            m.geom_rbound[gid] = float(np.linalg.norm(row[5:8]))
        mujoco.mj_kinematics(m, d)
        with self.v.lock():
            scn = self.v.user_scn
            scn.ngeom = 0
            if pick is not None:
                self._geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.006, 0, 0], pick + [0, 0, 0.03], GREEN)
            if place is not None:
                station, pos = place
                self._geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.026, 0.0015, 0], [pos[0], pos[1], 0.002],
                           STATION_RING.get(station, GREEN))
            self.v.set_texts((int(mujoco.mjtFontScale.mjFONTSCALE_150), int(mujoco.mjtGridPos.mjGRID_TOPLEFT),
                              "SO-ARM100 sorter", status or " "))
        self.v.sync()
        if self.realtime:
            self.t_next += self.dt
            delay = self.t_next - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                self.t_next = time.perf_counter()

    @staticmethod
    def _geom(scn, kind, size, pos, rgba):
        if scn.ngeom >= scn.maxgeom:
            return
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], kind, np.asarray(size, dtype=float),
                            np.asarray(pos, dtype=float), np.eye(3).flatten(), rgba)
        scn.ngeom += 1

    def close(self):
        self.v.close()
