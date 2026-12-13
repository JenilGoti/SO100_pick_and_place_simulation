"""Interactive pick-and-place with the SO-ARM100 in MuJoCo.

Random blocks lie in the red zone on the left. With the mouse (double-click):
  1st double-click on a BLOCK      -> the robot picks it up and holds it
  2nd double-click on the TABLE    -> the robot places it at that spot
      (or double-click another block -> it stacks the held block on top)
Keys:  N = new random blocks   |   G = go home (drops nothing)

Run (macOS needs mjpython for the viewer):
    .venv/bin/python .venv/bin/mjpython pick_place.py      (Linux: .venv/bin/python pick_place.py)
Headless self-test (no window):
    .venv/bin/python pick_place.py --test

The grasp is real physics: the jaw squeezes the block and friction holds it,
no "magnet" or weld trick.
"""
import argparse
import json
import os
import time

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = os.path.join(HERE, "menagerie", "trs_so_arm100", "scene.xml")

N_ARM = 5                    # Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll
JAW_OPEN, JAW_CLOSED = 0.45, -0.15
HALF = 0.0125                # block half size (2.5 cm cubes)
GRASP_LOCAL = [-0.012, -0.098, 0.0]   # grasp point in the Fixed_Jaw frame: 9 mm from the fixed pad, 8 mm above the tips
PICK_ZONE = dict(x=(-0.17, -0.05), y=(-0.25, -0.13))   # red area (left)
PLACE_ZONE = dict(x=(0.05, 0.17), y=(-0.25, -0.13))    # green area (right)
COLORS = [[0.9, 0.2, 0.2, 1], [0.2, 0.5, 0.95, 1], [0.95, 0.8, 0.1, 1], [0.2, 0.8, 0.3, 1],
          [0.7, 0.3, 0.9, 1], [1.0, 0.5, 0.1, 1]]


# ---------------------------------------------------------------- scene
# opt-in camera on the gripper (env.py: SO100_WRIST_CAMERA=1), in the Fixed_Jaw frame: above the jaws,
# looking along them at the grasp point, so both jaw tips and the block between them are in view
WRIST_CAMERA = {"pos": [0.0, -0.01, 0.045], "xyaxes": [0.0, -0.4004, 0.9164, 0.9943, -0.0973, -0.0425], "fovy": 75}


def build_model(n_blocks=5, block_half_sizes=None, goal_position=None, stations=None, show_place_zone=True,
                block_colors=None, wrist_camera=False):
    """Build the scene. `stations` optionally maps a name to ((x, y), rgba) and draws a pad for each."""
    spec = mujoco.MjSpec.from_file(SCENE)
    spec.option.timestep = 0.002
    spec.visual.global_.offwidth = 1280; spec.visual.global_.offheight = 960
    spec.body("Fixed_Jaw").add_site(name="grasp", pos=GRASP_LOCAL, size=[0.003] * 3,
                                    rgba=[1, 1, 1, 0.0], group=4)
    if wrist_camera:
        spec.body("Fixed_Jaw").add_camera(name="wrist", **WRIST_CAMERA)
    wb = spec.worldbody
    if goal_position is not None:
        wb.add_site(name="goal_marker", pos=np.asarray(goal_position, dtype=float).tolist(),
                    size=[0.012, 0.012, 0.012], rgba=[0.15, 0.8, 0.25, 0.8])
    # table mat: its own body (so a double-click on it can be told apart), 0.5 mm above the floor so
    # clicks always hit the table and not the floor; covers the whole area the arm can reach
    table = wb.add_body(name="table", pos=[0, -0.12, -0.0035])
    table.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.40, 0.30, 0.004], rgba=[0.85, 0.85, 0.82, 1],
                   contype=0, conaffinity=0)          # visual only; the floor carries the blocks
    zones = [("pick_zone", PICK_ZONE, [0.95, 0.6, 0.6, 1])]
    if show_place_zone:
        zones.append(("place_zone", PLACE_ZONE, [0.6, 0.9, 0.6, 1]))
    for name, z, rgba in zones:
        cx, cy = np.mean(z["x"]), np.mean(z["y"])
        table.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX,
                       pos=[cx, cy + 0.12, 0.0042],
                       size=[(z["x"][1] - z["x"][0]) / 2 + 0.015, (z["y"][1] - z["y"][0]) / 2 + 0.015, 0.0002],
                       rgba=rgba, contype=0, conaffinity=0)
    for name, (xy, rgba) in (stations or {}).items():
        table.add_geom(name=f"station_{name}", type=mujoco.mjtGeom.mjGEOM_BOX,
                       pos=[xy[0], xy[1] + 0.12, 0.0042], size=[0.032, 0.032, 0.0002],
                       rgba=list(rgba), contype=0, conaffinity=0)
    half_sizes = np.asarray(block_half_sizes if block_half_sizes is not None else [HALF] * 3, dtype=float)
    if half_sizes.shape == (3,):
        half_sizes = np.repeat(half_sizes[None, :], n_blocks, axis=0)
    if half_sizes.shape != (n_blocks, 3) or np.any(half_sizes <= 0):
        raise ValueError("block_half_sizes must be three half-dimensions or an (n_blocks, 3) array")
    if block_colors is not None and len(block_colors) != n_blocks:
        raise ValueError("provide one RGBA block color per block")
    for i in range(n_blocks):
        b = wb.add_body(name=f"block{i}", pos=[0, 0, half_sizes[i, 2]])
        b.add_freejoint(name=f"block{i}_free")
        b.add_geom(name=f"block{i}_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=half_sizes[i].tolist(), mass=0.012, rgba=(block_colors[i] if block_colors else COLORS[i % len(COLORS)]),
                   friction=[1.5, 0.01, 0.001], condim=4, solref=[0.01, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])
    wb.add_camera(name="front", pos=[0.0, -0.62, 0.38], xyaxes=[1, 0, 0, 0, 0.55, 0.83])
    # second view from the right-hand side, for two-camera (stereo) work
    wb.add_camera(name="side", pos=[0.55, -0.30, 0.32], xyaxes=[0.226, 0.974, 0, -0.458, 0.106, 0.883])
    return spec.compile()


def scatter_blocks(m, d, rng, min_x_gap=None):
    """Random layout in the red zone, accounting for each block's footprint.

    min_x_gap (m, default from SO100_MIN_X_GAP, else 0 = off): block centres at least this far apart in x, so
    "block 3" / "second from the left" are never near-ties. Off by default: the same seed then gives exactly the
    layout it always gave (old eval sets and datasets stay valid); with it on, layouts differ."""
    if min_x_gap is None:
        min_x_gap = float(os.environ.get("SO100_MIN_X_GAP", "0") or 0)
    n = len(block_names(m))
    while True:
        pts = []
        for _ in range(n):
            for _ in range(500):
                p = np.array([rng.uniform(*PICK_ZONE["x"]), rng.uniform(*PICK_ZONE["y"])])
                half = np.array([m.geom_size[m.body_geomadr[m.body(f"block{len(pts)}").id], 0],
                                 m.geom_size[m.body_geomadr[m.body(f"block{len(pts)}").id], 1]])
                separated = True
                for j, q in enumerate(pts):
                    other_id = m.body(f"block{j}").id
                    other_half = m.geom_size[m.body_geomadr[other_id], :2]
                    required = float(np.linalg.norm(half + other_half)) + 0.015
                    if np.linalg.norm(p - q) < required or abs(p[0] - q[0]) < min_x_gap:
                        separated = False
                        break
                if separated and np.hypot(p[0], p[1] + 0.045) < 0.25:
                    pts.append(p)
                    break
        if len(pts) == n:
            break
    for i, p in enumerate(pts):
        yaw = rng.uniform(-np.pi / 4, np.pi / 4)
        name = f"block{i}"
        jid = m.joint(f"{name}_free").id
        adr, dof = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
        d.qpos[adr:adr + 3] = [p[0], p[1], block_half_height(m, name) + 0.0005]
        d.qpos[adr + 3:adr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.qvel[dof:dof + 6] = 0
    mujoco.mj_forward(m, d)


# ---------------------------------------------------------------- IK
def target_rot(yaw):
    """Jaw frame: tip (-y) points down, closing direction (x) horizontal at angle yaw."""
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    y = np.array([0, 0, 1.0])
    return np.column_stack([x, y, np.cross(x, y)])


def solve_ik(m, q_start, pos, yaw, iters=300):
    d = mujoco.MjData(m)
    d.qpos[:len(q_start)] = q_start
    sid = m.site("grasp").id
    Rt = target_rot(yaw); qt = np.zeros(4); mujoco.mju_mat2Quat(qt, Rt.flatten())
    jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
    for _ in range(iters):
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        qc = np.zeros(4); mujoco.mju_mat2Quat(qc, d.site_xmat[sid])
        er = np.zeros(3); mujoco.mju_subQuat(er, qt, qc)
        er = d.site_xmat[sid].reshape(3, 3) @ er            # to world frame
        ep = pos - d.site_xpos[sid]
        if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(er) < 2e-3:
            break
        mujoco.mj_jacSite(m, d, jacp, jacr, sid)
        J = np.vstack([jacp, 0.2 * jacr])[:, :N_ARM]
        e = np.concatenate([ep, 0.2 * er])
        d.qpos[:N_ARM] += J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        for j in range(N_ARM):
            d.qpos[j] = np.clip(d.qpos[j], *m.jnt_range[j])
    mujoco.mj_kinematics(m, d)
    return d.qpos[:N_ARM].copy(), np.linalg.norm(pos - d.site_xpos[sid])


def solve_ik_multi(m, q_start, pos, yaw):
    """IK from several start poses (current pose + base turned to different angles); keep the best."""
    seeds = [np.asarray(q_start)] + [np.array([r, -1.2, 1.5, 1.2, 0.0, 0.0]) for r in np.linspace(-1.6, 1.6, 7)]
    best = None
    for s in seeds:
        q, err = solve_ik(m, s, pos, yaw)
        if best is None or err < best[1] - 1e-5:
            best = (q, err)
    return best


def best_grasp(m, q_now, pos, base_yaw):
    """Try the 4 symmetric jaw yaws of a cube, keep the one with the smallest error / wrist turn."""
    best = None
    for k in range(4):
        yaw = base_yaw + k * np.pi / 2
        q, err = solve_ik_multi(m, q_now, pos, yaw)
        score = err * 1000 + 0.02 * abs(q[4] - q_now[4])
        if best is None or score < best[0]:
            best = (score, yaw, q, err)
    return best[1], best[2], best[3]


# ---------------------------------------------------------------- robot controller
class Robot:
    def __init__(self, m, d):
        self.m, self.d = m, d
        self.queue = []            # list of (q_arm_target, jaw_target, duration)
        self.seg = None
        self.held = None
        self.state = "idle"        # idle | picking | holding | placing
        self.msg = "Double-click a block to pick it"
        self.grasp_yaw = 0.0
        self.home = np.array([0.0, -1.9, 1.75, 1.2, 0.0])
        self.retries = 0

    # -- motion primitives
    def q_arm(self):
        return self.d.qpos[:N_ARM].copy()

    def move(self, q, jaw, dur):
        self.queue.append((np.array(q), jaw, dur))

    def plan_to(self, pos, yaw, jaw, dur, q_from):
        q, err = solve_ik(self.m, np.concatenate([q_from, [0]]), pos, yaw)
        self.move(q, jaw, dur)
        return q, err

    def busy(self):
        return self.seg is not None or bool(self.queue)

    def step_control(self):
        d = self.d
        if self.seg is None and self.queue:
            q1, jaw1, dur = self.queue.pop(0)
            self.seg = (d.ctrl[:N_ARM].copy(), d.ctrl[5], q1, jaw1, d.time, dur)
        if self.seg is not None:
            q0, j0, q1, j1, t0, dur = self.seg
            s = min(1.0, (d.time - t0) / dur)
            s = s * s * (3 - 2 * s)                          # smooth start/stop
            d.ctrl[:N_ARM] = q0 + s * (q1 - q0)
            d.ctrl[5] = j0 + s * (j1 - j0)
            if d.time - t0 >= dur + 0.15:                    # small settle time
                self.seg = None
        if not self.busy():
            self.on_done()

    def on_done(self):
        if self.state == "picking":
            b = self.held
            if self.block_pos(b)[2] > block_half_height(self.m, b) + 0.03:
                self.state, self.msg = "holding", f"Holding {b}. Double-click the table (or a block) to place it"
            elif self.retries < 1:
                self.retries += 1
                self.state, self.held = "idle", None
                self.pick(b, retry=True)
                self.msg = f"Missed {b}, trying again..."
            else:
                self.state, self.held, self.msg = "idle", None, f"Missed {b}. Double-click a block to try again"
        elif self.state == "placing":
            self.state, self.held, self.msg = "idle", None, "Placed. Double-click a block to pick it"

    # -- tasks
    def block_pos(self, name):
        return self.d.xpos[self.m.body(name).id].copy()

    def block_yaw(self, name):
        R = self.d.xmat[self.m.body(name).id].reshape(3, 3)
        return np.arctan2(R[1, 0], R[0, 0])

    def pick(self, name, retry=False):
        if self.state != "idle":
            return
        if not retry:
            self.retries = 0
        p = self.block_pos(name)
        # choose the jaw angle at the grasp pose itself (always reachable with the tool vertical)
        yaw, q_low, err = best_grasp(self.m, np.concatenate([self.q_arm(), [0]]), p + [0, 0, 0.004], self.block_yaw(name))
        if err > 0.003:
            self.msg = f"{name} is out of reach. Pick another block"
            return
        self.plan_to(p + [0, 0, 0.045], yaw, JAW_OPEN, 1.2, q_low)            # hover above the block
        self.move(q_low, JAW_OPEN, 0.8)                                        # down around it
        self.move(q_low, JAW_CLOSED, 0.6)                                      # squeeze
        self.plan_to(p + [0, 0, 0.07], yaw, JAW_CLOSED, 0.9, q_low)           # lift
        self.grasp_yaw, self.held, self.state = yaw, name, "picking"
        self.msg = f"Picking {name}..."

    def place(self, point, on_block=None):
        if self.state != "holding":
            return
        held_half_height = block_half_height(self.m, self.held)
        z = held_half_height + 0.003
        if on_block is not None:
            point = self.block_pos(on_block)
            z = point[2] + held_half_height + block_half_height(self.m, on_block) + 0.004
        elif point is not None and np.asarray(point).size >= 3:
            z = float(np.asarray(point).reshape(-1)[2])
        # where the block sits in the gripper right now (world offset grasp point -> block centre)
        gid = self.m.site("grasp").id
        off_local = self.d.site_xmat[gid].reshape(3, 3).T @ (self.block_pos(self.held) - self.d.site_xpos[gid])
        want = np.array([point[0], point[1], z])
        # choose among the 4 yaws the one closest to the current wrist, then shift by the held offset
        best = None
        for k in range(4):                                                     # 4 jaw angles, keep the best
            yaw_k = self.grasp_yaw + k * np.pi / 2
            tgt_k = want - target_rot(yaw_k) @ off_local
            q_k, err_k = solve_ik_multi(self.m, np.concatenate([self.q_arm(), [0]]), tgt_k, yaw_k)
            score = err_k * 1000 + 0.02 * abs(q_k[4] - self.q_arm()[4])
            if best is None or score < best[0]:
                best = (score, yaw_k, tgt_k, q_k, err_k)
        _, yaw, tgt, q_low, err = best
        if err > 0.003:
            self.msg = "That spot is out of reach. Double-click somewhere closer"
            return
        self.plan_to(tgt + [0, 0, 0.06], yaw, JAW_CLOSED, 1.5, q_low)         # carry above the spot
        self.move(q_low, JAW_CLOSED, 0.9)                                      # lower
        self.move(q_low, JAW_OPEN, 0.5)                                        # release
        self.plan_to(tgt + [0, 0, 0.05], yaw, JAW_OPEN, 0.7, q_low)           # back up
        self.state, self.msg = "placing", "Placing..."

    def go_home(self):
        if not self.busy():
            self.move(self.home, JAW_OPEN, 1.2)


def block_names(m):
    return [m.body(b).name for b in range(m.nbody) if m.body(b).name.startswith("block")]


def block_half_height(m, name):
    """Return the vertical half-size of a block's collision box."""
    body_id = m.body(name).id
    geom_id = int(m.body_geomadr[body_id])
    return float(m.geom_size[geom_id, 2])


def reset(m, d, rng, robot=None):
    mujoco.mj_resetData(m, d)
    d.qpos[:N_ARM] = [0.0, -1.9, 1.75, 1.2, 0.0]; d.qpos[5] = JAW_OPEN
    d.ctrl[:N_ARM] = d.qpos[:N_ARM]; d.ctrl[5] = JAW_OPEN
    scatter_blocks(m, d, rng)
    for _ in range(200):
        mujoco.mj_step(m, d)
    if robot is not None:
        robot.queue.clear(); robot.seg = None; robot.held = None; robot.state = "idle"
        robot.msg = "New blocks. Double-click a block to pick it"


# ---------------------------------------------------------------- headless self-test
def self_test(seed=1, record=None):
    rng = np.random.default_rng(seed)
    m = build_model(); d = mujoco.MjData(m)
    reset(m, d, rng)
    robot = Robot(m, d)
    names = block_names(m)
    frames, renderer = [], None
    if record:
        renderer = mujoco.Renderer(m, 544, 720)

    def run(max_t=12.0):
        t_end = d.time + max_t
        k = 0
        while d.time < t_end:
            robot.step_control(); mujoco.mj_step(m, d); k += 1
            if renderer is not None and k % 17 == 0:
                renderer.update_scene(d, camera="front"); frames.append(renderer.render())
            if robot.state in ("idle", "holding") and not robot.busy():
                return

    targets = [np.array([x, y]) for x, y in [(0.12, -0.18), (0.17, -0.18), (0.12, -0.24), (0.17, -0.24)]]
    ok = 0
    for i, name in enumerate(names[:4]):
        robot.pick(name); run()
        picked = robot.state == "holding"
        robot.place(targets[i]) if picked else None
        run()
        p = robot.block_pos(name)
        err = np.linalg.norm(p[:2] - targets[i]) * 1000
        good = picked and err < 15 and abs(p[2] - HALF) < 0.004
        ok += good
        print(f"{name}: picked={picked}  placed at {np.round(p, 3)}  xy error {err:.1f} mm  -> {'OK' if good else 'FAIL'}")
    # stack the 5th block on the first one
    if len(names) > 4:
        robot.pick(names[4]); run()
        if robot.state == "holding":
            robot.place(None, on_block=names[0]); run()
        p4, p0 = robot.block_pos(names[4]), robot.block_pos(names[0])
        stacked = np.linalg.norm(p4[:2] - p0[:2]) < 0.012 and p4[2] > 0.03
        print(f"stack {names[4]} on {names[0]}: z={p4[2]:.3f} -> {'OK' if stacked else 'FAIL'}")
        ok += stacked
    robot.go_home(); run(3)
    print(f"{ok}/{min(len(names), 5)} tasks OK")
    if record and frames:
        import imageio
        imageio.mimsave(record, frames, fps=30)
        print("video:", record, len(frames), "frames")
    return ok


def scripted_pick_place(start, goal, shape="cube", size=(0.025,), show_viewer=True):
    """Pick one box/cube from a supplied 3D center and place it at another.

    Coordinates are world-frame meters. The z values are object-center heights.
    """
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    if start.shape != (3,) or goal.shape != (3,) or not np.all(np.isfinite([*start, *goal])):
        raise ValueError("start and goal must each be three finite coordinates in meters")

    dimensions = np.asarray(size, dtype=float)
    if shape == "cube":
        if dimensions.size == 1:
            dimensions = np.repeat(dimensions, 3)
        elif dimensions.size == 3 and np.allclose(dimensions, dimensions[0]):
            pass
        else:
            raise ValueError("cube size must be one side length, or three equal dimensions")
    elif shape == "box":
        if dimensions.size == 1:
            dimensions = np.repeat(dimensions, 3)
        elif dimensions.size != 3:
            raise ValueError("box size must be one side length or three full dimensions (x y z)")
    else:
        raise ValueError("supported shapes are 'cube' and 'box'")
    if np.any(dimensions <= 0):
        raise ValueError("all object dimensions must be positive")

    half_sizes = dimensions / 2.0
    m = build_model(n_blocks=1, block_half_sizes=half_sizes, goal_position=goal)
    d = mujoco.MjData(m)
    # Initialize the arm and scene, then put the requested object exactly at its
    # supplied center. The generic reset scatters objects for interactive mode.
    mujoco.mj_resetData(m, d)
    d.qpos[:N_ARM] = [0.0, -1.9, 1.75, 1.2, 0.0]
    d.qpos[5] = JAW_OPEN
    d.ctrl[:N_ARM] = d.qpos[:N_ARM]
    d.ctrl[5] = JAW_OPEN
    jid = m.joint("block0_free").id
    adr, dof = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
    d.qpos[adr:adr + 3] = start
    d.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
    d.qvel[dof:dof + 6] = 0
    mujoco.mj_forward(m, d)
    for _ in range(100):
        mujoco.mj_step(m, d)
    # Restore the requested center after gravity/contact settling, so input Z
    # remains the initial object-center coordinate provided by the user.
    d.qpos[adr:adr + 3] = start
    d.qvel[dof:dof + 6] = 0
    mujoco.mj_forward(m, d)

    robot = Robot(m, d)
    name = "block0"
    print(f"Shape: {shape}, size: {dimensions.tolist()} m")
    print(f"Object center: {np.round(robot.block_pos(name), 4).tolist()} m")
    print(f"Goal center:   {np.round(goal, 4).tolist()} m")

    def run_motion(viewer=None, max_seconds=10.0):
        sim_start = d.time
        wall_start = time.perf_counter()
        while d.time - sim_start < max_seconds:
            if viewer is None:
                robot.step_control()
                mujoco.mj_step(m, d)
            else:
                elapsed = time.perf_counter() - wall_start
                with viewer.lock():
                    while d.time - sim_start < min(elapsed, max_seconds):
                        robot.step_control()
                        mujoco.mj_step(m, d)
                viewer.sync()
                time.sleep(0.002)
            if not robot.busy():
                break

    def execute(viewer=None):
        robot.pick(name)
        if robot.busy():
            run_motion(viewer)
        if robot.state != "holding":
            print(f"Pick failed: {robot.msg}")
            return False

        robot.place(goal)
        if robot.busy():
            run_motion(viewer)
        if robot.state != "idle":
            print(f"Place failed: {robot.msg}")
            return False

        final = robot.block_pos(name)
        error = float(np.linalg.norm(final - goal))
        success = error <= 0.02
        print(f"Final object center: {np.round(final, 4).tolist()} m")
        print(f"3D goal error: {error * 1000:.1f} mm — {'SUCCESS' if success else 'MISSED GOAL'}")
        return success

    if show_viewer:
        import mujoco.viewer

        with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = [0, -0.17, 0.02]
                viewer.cam.distance = 0.75
                viewer.cam.azimuth = 90
                viewer.cam.elevation = -40
            return execute(viewer)
    return execute()


def random_episode(seed=None, min_objects=1, max_objects=4, record_dir=None, record_fps=10):
    """Launch one interactive episode with randomized blocks and a colored target plate."""
    if not (1 <= min_objects <= max_objects <= 4):
        raise ValueError("object count must satisfy 1 <= min_objects <= max_objects <= 4")
    rng = np.random.default_rng(seed)
    count = int(rng.integers(min_objects, max_objects + 1))
    # Keep sizes within the jaw's practical grasp range and vary each axis
    # independently (length, breadth, height), in meters.
    full_sizes = rng.uniform([0.020, 0.020, 0.016], [0.032, 0.032, 0.026], size=(count, 3))
    half_sizes = full_sizes / 2.0
    colors = [(*rng.uniform(0.18, 0.92, size=3), 1.0) for _ in range(count)]
    # Keep destination pads separated so each is easy to identify and click.
    plate_count = int(rng.integers(3, 5))
    plate_candidates = [(x, y) for x in (0.075, 0.145) for y in (-0.235, -0.165)]
    chosen = rng.choice(len(plate_candidates), size=plate_count, replace=False)
    stations = {}
    for i, index in enumerate(chosen):
        x, y = plate_candidates[int(index)]
        xy = (float(x + rng.uniform(-0.008, 0.008)), float(y + rng.uniform(-0.008, 0.008)))
        rgba = (*rng.uniform(0.15, 0.95, size=3), 1.0)
        stations[f"destination{i + 1}"] = (xy, rgba)
    m = build_model(n_blocks=count, block_half_sizes=half_sizes, stations=stations,
                    show_place_zone=False, block_colors=colors)
    print(f"Random episode seed: {seed if seed is not None else 'random'}")
    print(f"Objects: {count}")
    for i, size in enumerate(full_sizes):
        print(f"  block{i} LxBxH: {np.round(size, 3).tolist()} m")
    print(f"Destination plates: {plate_count}")
    for name, (xy, rgba) in stations.items():
        print(f"  {name}: center XY={np.round(xy, 3).tolist()} m, RGB={np.round(rgba[:3], 2).tolist()}")
    episode_record_dir = None
    if record_dir:
        stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1_000_000:06d}"
        episode_record_dir = os.path.join(record_dir, f"episode_{stamp}")
    interactive(m=m, rng=rng, record_dir=episode_record_dir, record_fps=record_fps)


class EpisodeRecorder:
    """Write synchronized front/side videos and per-frame 2D/3D block labels."""
    WIDTH, HEIGHT = 640, 480

    def __init__(self, m, d, output_dir, fps=10):
        import imageio.v2 as imageio

        self.m, self.d, self.fps = m, d, fps
        self.output_dir = os.path.abspath(output_dir)
        os.makedirs(self.output_dir, exist_ok=False)
        self.renderers = {name: mujoco.Renderer(m, self.HEIGHT, self.WIDTH)
                          for name in ("front", "side")}
        self.writers = {name: imageio.get_writer(os.path.join(self.output_dir, f"{name}.mp4"),
                                                 fps=fps, codec="libx264", macro_block_size=1)
                        for name in self.renderers}
        self.labels = open(os.path.join(self.output_dir, "labels.jsonl"), "w", encoding="utf-8")
        mujoco.mj_forward(m, d)
        cameras = {}
        for name in self.renderers:
            cid = m.camera(name).id
            fovy = float(m.cam_fovy[cid])
            fy = self.HEIGHT / (2 * np.tan(np.deg2rad(fovy) / 2))
            cameras[name] = {
                "width": self.WIDTH, "height": self.HEIGHT, "fovy_deg": fovy,
                "intrinsics": [[fy, 0, self.WIDTH / 2], [0, fy, self.HEIGHT / 2], [0, 0, 1]],
                "camera_position_world_m": d.cam_xpos[cid].tolist(),
                "camera_rotation_world_from_camera": d.cam_xmat[cid].reshape(3, 3).tolist(),
            }
        with open(os.path.join(self.output_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump({"format": "so100_mujoco_detection_v1", "fps": fps,
                       "coordinate_frame": "robot_base_world", "units": "meters",
                       "bbox_format": "xyxy_pixels, origin top-left",
                       "label_method": "projected 3D box corners; occlusion is not filtered",
                       "cameras": cameras}, f, indent=2)
        self.frame = 0
        self.closed = False
        print(f"Recording episode to: {self.output_dir}")

    def _project_bbox(self, geom_id, camera_name):
        cid = self.m.camera(camera_name).id
        cam_pos = self.d.cam_xpos[cid]
        cam_rot = self.d.cam_xmat[cid].reshape(3, 3)
        geom_pos = self.d.geom_xpos[geom_id]
        geom_rot = self.d.geom_xmat[geom_id].reshape(3, 3)
        half = self.m.geom_size[geom_id, :3]
        corners = np.array([[x, y, z] for x in (-half[0], half[0])
                            for y in (-half[1], half[1]) for z in (-half[2], half[2])])
        world = corners @ geom_rot.T + geom_pos
        cam = (world - cam_pos) @ cam_rot
        depth = -cam[:, 2]
        in_front = depth > 1e-4
        if not np.any(in_front):
            return None
        fovy = np.deg2rad(float(self.m.cam_fovy[cid]))
        fy = self.HEIGHT / (2 * np.tan(fovy / 2))
        px = self.WIDTH / 2 + fy * cam[in_front, 0] / depth[in_front]
        py = self.HEIGHT / 2 - fy * cam[in_front, 1] / depth[in_front]
        x1, y1 = max(0.0, float(px.min())), max(0.0, float(py.min()))
        x2, y2 = min(self.WIDTH - 1.0, float(px.max())), min(self.HEIGHT - 1.0, float(py.max()))
        return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)] if x2 > x1 and y2 > y1 else None

    def capture(self):
        self.frame += 1
        per_camera = {}
        for camera_name, renderer in self.renderers.items():
            renderer.update_scene(self.d, camera=camera_name)
            image = renderer.render()
            self.writers[camera_name].append_data(image)
            objects = []
            for name in block_names(self.m):
                body_id = self.m.body(name).id
                geom_id = int(self.m.body_geomadr[body_id])
                objects.append({
                    "id": name, "class": "box", "position_m": self.d.xpos[body_id].tolist(),
                    "dimensions_m": (2 * self.m.geom_size[geom_id, :3]).tolist(),
                    "rgba": self.m.geom_rgba[geom_id].tolist(),
                    "bbox_xyxy": self._project_bbox(geom_id, camera_name),
                })
            per_camera[camera_name] = {"video": f"{camera_name}.mp4", "frame": self.frame - 1,
                                       "objects": objects}
        self.labels.write(json.dumps({"frame": self.frame - 1, "sim_time_s": float(self.d.time),
                                      "cameras": per_camera}, separators=(",", ":")) + "\n")

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.labels.close()
        for writer in self.writers.values():
            writer.close()
        for renderer in self.renderers.values():
            renderer.close()
        print(f"Saved {self.frame} labeled frames to: {self.output_dir}")


# ---------------------------------------------------------------- interactive viewer
def interactive(m=None, rng=None, record_dir=None, record_fps=10):
    import mujoco.viewer
    rng = rng or np.random.default_rng()
    m = m if m is not None else build_model()
    d = mujoco.MjData(m)
    reset(m, d, rng)
    robot = Robot(m, d)
    recorder = EpisodeRecorder(m, d, record_dir, record_fps) if record_dir else None
    names = set(block_names(m))
    table_id = m.body("table").id
    pending = {"new": False, "home": False}

    def on_key(key):
        if key == ord("N"):
            pending["new"] = True
        elif key == ord("G"):
            pending["home"] = True

    print(__doc__)
    with mujoco.viewer.launch_passive(m, d, key_callback=on_key, show_left_ui=False, show_right_ui=False) as v:
        with v.lock():
            v.cam.lookat[:] = [0, -0.17, 0.02]; v.cam.distance = 0.75
            v.cam.azimuth = 90; v.cam.elevation = -40
        last_msg = None
        t0 = time.time(); sim0 = d.time
        next_capture = d.time
        try:
            while v.is_running():
                with v.lock():
                    if pending["new"]:
                        pending["new"] = False; reset(m, d, rng, robot); t0 = time.time(); sim0 = d.time
                    if pending["home"]:
                        pending["home"] = False; robot.go_home()
                    sel = v.perturb.select
                    if sel > 0:
                        name = m.body(sel).name
                        if name in names and robot.state == "idle":
                            robot.pick(name)
                        elif name in names and robot.state == "holding" and name != robot.held:
                            robot.place(None, on_block=name)
                        elif sel == table_id and robot.state == "holding":
                            R = d.xmat[sel].reshape(3, 3)
                            point = d.xpos[sel] + R @ v.perturb.localpos
                            robot.place(point[:2])
                        v.perturb.select = 0                    # allow the next double-click
                        v.perturb.active = 0
                    # run physics in real time
                    while d.time - sim0 < time.time() - t0:
                        robot.step_control(); mujoco.mj_step(m, d)
                    if recorder and d.time >= next_capture:
                        recorder.capture()
                        next_capture += 1.0 / record_fps
                    if robot.msg != last_msg:
                        print(">>", robot.msg); last_msg = robot.msg
                        try:
                            v.set_texts((int(mujoco.mjtFontScale.mjFONTSCALE_150), int(mujoco.mjtGridPos.mjGRID_TOPLEFT),
                                         "SO-ARM100", robot.msg + "\n[N] new blocks  [G] home"))
                        except Exception:
                            pass
                v.sync()
                time.sleep(0.005)
        finally:
            if recorder:
                recorder.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="headless self-test")
    ap.add_argument("--record", default=None, help="with --test: save a video")
    ap.add_argument("--seed", type=int, default=None, help="random seed; omit for a new random episode each run")
    ap.add_argument("--start", nargs=3, type=float, metavar=("X", "Y", "Z"), help="object center in world meters")
    ap.add_argument("--goal", nargs=3, type=float, metavar=("X", "Y", "Z"), help="destination object center in world meters")
    ap.add_argument("--shape", choices=("cube", "box"), default="cube")
    ap.add_argument("--size", nargs="+", type=float, default=[0.025], metavar="M",
                    help="full side length in meters; cube: one value, box: one or three values")
    ap.add_argument("--no-viewer", action="store_true", help="run the scripted move without opening MuJoCo viewer")
    ap.add_argument("--random-episode", action="store_true", help="launch a randomized block-and-destination episode")
    ap.add_argument("--min-objects", type=int, default=1, help="minimum randomized object count (1-4)")
    ap.add_argument("--max-objects", type=int, default=4, help="maximum randomized object count (1-4)")
    ap.add_argument("--record-dir", default=None, help="save synchronized camera videos and labels under this folder")
    ap.add_argument("--record-fps", type=int, default=10, help="labeled camera frame rate (default: 10)")
    a = ap.parse_args()
    if a.test:
        if a.start or a.goal or a.random_episode:
            ap.error("--test cannot be combined with scripted/random episode options")
        self_test(1 if a.seed is None else a.seed, a.record)
    elif a.random_episode:
        if a.start or a.goal:
            ap.error("--random-episode cannot be combined with --start/--goal")
        if a.record_fps <= 0:
            ap.error("--record-fps must be positive")
        random_episode(a.seed, a.min_objects, a.max_objects, a.record_dir, a.record_fps)
    elif a.start or a.goal:
        if not a.start or not a.goal:
            ap.error("provide both --start and --goal")
        scripted_pick_place(a.start, a.goal, a.shape, a.size, show_viewer=not a.no_viewer)
    else:
        if a.record_dir and a.record_fps <= 0:
            ap.error("--record-fps must be positive")
        interactive(record_dir=a.record_dir, record_fps=a.record_fps)
