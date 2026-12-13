"""Part 2 of 3: the LeRobot side. It owns the SO-ARM100 as a LeRobot robot and moves it.

    Part 1  simulation   lerobot-env-server               MuJoCo physics + the two cameras
    Part 2  LeRobot      robot_server.py                  LeRobot SimRobot: joint actions in, camera frames out
    Part 3  backend      perception/backend.py            model -> 3D positions -> IDs, LLM, voice -> goals

This process connects to the simulation through LeRobot's sim robot (SimRobot with an
envhub endpoint), exactly as a LeRobot app connects to a real follower arm. It turns
goals from the backend ("pick the block at x, y, z with yaw", "place it at x, y") into
joint-space motions with inverse kinematics on the robot's own model, and sends them
as LeRobot actions at 25 Hz. It never looks at the objects itself; the backend tells it
where they are.

HTTP API (JSON, localhost by default):
    GET  /health        {"ok", "step", "busy", "cameras"}
    GET  /observation   .npz: cam_front, cam_side (RGB uint8), joints (6, deg / gripper %),
                        env_state (simulator truth, only for accuracy printouts)
    GET  /state         {"joints", "grasp_point" [m], "busy", "step"}
    POST /pick          {"position": [x, y, z], "yaw", "half_size"}    -> {"ok", "grasp_yaw" | "reason"}
    POST /place         {"held_position", "held_half_z", "grasp_yaw", "xy", "surface_z"} -> {"ok"}
    POST /put_back      {"position", "grasp_yaw"}                      -> {"ok"}
    POST /open | /home  {}                                             -> {"ok"}
    POST /reset         {"seed": 3}                                    -> new layout
    POST /move_joints   {"q": [5 arm angles, rad], "gripper": 0-100}   -> {"ok"}   (camera calibration poses)
Motions block until done; only one runs at a time (a second one gets HTTP 409).

Run (after the simulation server, see README):
    .venv/bin/python robot_server.py --endpoint tcp/127.0.0.1:7448 --viewer      # macOS: through .venv/bin/mjpython
    .venv/bin/python robot_server.py --seed 1          # no sim server: runs the sim inside (one process less)
"""

import argparse
import io
import json
import os
import queue
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "perception")):
    if p not in sys.path:
        sys.path.insert(0, p)

import arm_skills as sk  # noqa: E402


class _NoObjects:
    """The robot side never detects objects; the backend sends positions."""

    def detect(self, robot):
        return []


class RobotWorker(threading.Thread):
    """The only thread that touches the LeRobot robot (sockets and GL contexts are thread-bound)."""

    def __init__(self, args):
        super().__init__(daemon=True)
        self.args = args
        self.jobs = queue.Queue()
        self.ready = threading.Event()
        self.failed = None
        self.lock = threading.Lock()
        self.busy = False
        self.step = 0
        self.snap = None              # (images dict, joints, env_state, grasp_point)
        self.markers = {"pick": None, "place": None}
        self.status = "idle"
        self.actions_sent = 0         # LeRobot send_action calls in the current motion
        self.actions_total = 0
        self.rr = None
        self.trace = None             # lerobot_recorder.StepTrace while the backend records a dataset episode

    # ---------------------------------------------------------------- proof that LeRobot drives the arm
    def _setup_rerun(self):
        try:
            import rerun as rr
            rr.init("so100_lerobot_joints", spawn=True)
            self.rr = rr
            print("Rerun: plotting LeRobot actions (commanded) vs observations (measured) per joint")
        except Exception as exc:  # noqa: BLE001
            print(f"Rerun plots off: {exc}")

    def _plot(self, obs, action):
        rr = self.rr
        scalar = getattr(rr, "Scalars", None) or getattr(rr, "Scalar")
        if hasattr(rr, "set_time"):
            rr.set_time("step", sequence=self.actions_total)
        else:
            rr.set_time_sequence("step", self.actions_total)
        for k in sk.JOINT_KEYS:
            j = k.replace(".pos", "")
            rr.log(f"joints/{j}/action", scalar(float(action[k])))
            rr.log(f"joints/{j}/observation", scalar(float(obs[k])))

    def _print_action(self, obs, action):
        sent = "  ".join(f"{k.replace('.pos', '')} {action[k]:+6.1f}" for k in sk.JOINT_KEYS)
        got = "  ".join(f"{obs[k]:+6.1f}" for k in sk.JOINT_KEYS)
        print(f"  [LeRobot] send_action #{self.actions_total:<6d} {sent}\n"
              f"  [LeRobot] observation          {got}", flush=True)

    # ---------------------------------------------------------------- thread body
    def run(self):
        try:
            self._setup()
        except Exception as exc:  # noqa: BLE001
            self.failed = exc
            traceback.print_exc()
            self.ready.set()
            return
        self.ready.set()
        while True:
            try:
                job = self.jobs.get(timeout=0.2)
            except queue.Empty:
                if self.viewer is not None and not self.viewer.is_running():
                    print("viewer closed (the robot server keeps running; Ctrl-C stops it)")
                    self.viewer = None
                continue
            name, payload, box, done = job
            self.actions_sent = 0
            try:
                box["result"] = self._do(name, payload)
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                box["result"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            finally:
                if name != "act":         # a policy sends 25 of these a second
                    print(f"{name}: done, {self.actions_sent} LeRobot actions sent with robot.send_action() "
                          f"({self.actions_total} this session)", flush=True)
                self.markers = {"pick": None, "place": None}
                self.status = "idle"
                with self.lock:
                    self.busy = False
                done.set()

    def _setup(self):
        from sort_objects import make_robot
        from sorter import Sorter
        a = self.args
        print(f"connecting LeRobot SimRobot to {a.endpoint or 'a simulation inside this process'} ...", flush=True)
        self.robot = make_robot(HERE, a.endpoint, episode_length=None if a.endpoint else 10 ** 9)
        self.robot.connect()
        self.robot.start_episode(seed=a.seed)
        self.viewer = None
        if a.viewer:
            try:
                from live_view import LiveViewer
                self.viewer = LiveViewer(fps=25, realtime=True)
            except Exception as exc:  # noqa: BLE001
                print(f"MuJoCo viewer off: {exc}")
        if a.rerun:
            self._setup_rerun()
        print(f"robot: {type(self.robot).__module__}.{type(self.robot).__name__} "
              f"(LeRobot {self._lerobot_version()}); joints {', '.join(sk.JOINT_KEYS)}", flush=True)
        self.sorter = Sorter(self.robot, _NoObjects(), fps=25, log=print, on_step=self._on_step)
        self._snapshot(self.robot.get_observation())

    # ---------------------------------------------------------------- observations
    def _env_state(self):
        obs = getattr(getattr(self.robot, "latest", None), "obs", None) or {}
        v = obs.get(sk.ENV_STATE_KEY)
        return None if v is None else np.asarray(v[0], float)

    def _snapshot(self, obs):
        images = {k: np.asarray(v) for k, v in obs.items()
                  if isinstance(v, np.ndarray) and v.ndim == 3 and v.shape[-1] == 3}
        joints = np.array([float(obs[k]) for k in sk.JOINT_KEYS])
        env_state = self._env_state()
        gp = self.sorter.grasp_pose(np.deg2rad(joints[:5]))[0] if hasattr(self, "sorter") else np.zeros(3)
        with self.lock:
            self.snap = (images, joints, env_state, gp)
            self.step += 1
        return env_state

    @staticmethod
    def _lerobot_version():
        try:
            import lerobot
            return getattr(lerobot, "__version__", "?")
        except Exception:  # noqa: BLE001
            return "?"

    def _on_step(self, obs, action):
        """Called by the Sorter right after every robot.send_action(action), with robot.get_observation()."""
        self.actions_sent += 1
        self.actions_total += 1
        every = self.args.print_every
        if every and self.actions_total % every == 0:
            self._print_action(obs, action)
        if self.rr is not None:
            try:
                self._plot(obs, action)
            except Exception as exc:  # noqa: BLE001
                print(f"Rerun plots stopped: {exc}")
                self.rr = None
        trace = self.trace
        if trace is not None:
            trace.add(obs, action)
        env_state = self._snapshot(obs)
        if self.viewer is not None and env_state is not None:
            try:
                self.viewer.update(obs, env_state, self.status, pick=self.markers["pick"],
                                   place=self.markers["place"])
            except Exception as exc:  # noqa: BLE001
                print(f"MuJoCo viewer stopped: {exc}")
                self.viewer = None

    def observation_npz(self):
        with self.lock:
            images, joints, env_state, _ = self.snap
        buf = io.BytesIO()
        arrays = {f"cam_{k}": v for k, v in images.items()}
        arrays["joints"] = joints
        if env_state is not None:
            arrays["env_state"] = env_state
        np.savez(buf, **arrays)
        return buf.getvalue()

    def state(self):
        with self.lock:
            images, joints, _, gp = self.snap
            return {"joints": dict(zip(sk.JOINT_KEYS, joints.tolist())), "grasp_point": gp.tolist(),
                    "busy": self.busy, "step": self.step, "cameras": sorted(images)}

    def trace_start(self, size):
        """Start collecting every step (camera frames, joints, action) for a LeRobot dataset episode."""
        from lerobot_recorder import StepTrace
        with self.lock:
            images, joints, _, _ = self.snap
        start = dict(images, **dict(zip(sk.JOINT_KEYS, joints.tolist())))
        self.trace = StepTrace(size, start)
        return {"ok": True}

    def trace_stop(self):
        trace, self.trace = self.trace, None
        if trace is None:
            return b""
        return trace.to_npz()

    # ---------------------------------------------------------------- jobs
    def submit(self, name, payload):
        with self.lock:
            if self.busy:
                return None
            self.busy = True
        box, done = {}, threading.Event()
        self.jobs.put((name, payload, box, done))
        done.wait()
        return box["result"]

    def _do(self, name, p):
        s = self.sorter
        if name == "pick":
            pos = np.asarray(p["position"], float)
            self.markers["pick"] = pos
            self.status = f"pick at ({pos[0]*100:.1f}, {pos[1]*100:.1f}) cm"
            print(self.status, flush=True)
            ok, info = sk.pick_motion(s, pos, p.get("yaw", 0.0), p.get("half_size"))
            return {"ok": True, "grasp_yaw": info, "gripper": float(self.snap[1][5])} if ok else \
                {"ok": False, "reason": info}
        if name == "place":
            xy = p["xy"]
            self.markers["place"] = ("", np.asarray(xy, float))
            self.status = f"place at ({xy[0]*100:.1f}, {xy[1]*100:.1f}) cm"
            print(self.status, flush=True)
            ok = sk.place_motion(s, p["held_position"], p["held_half_z"], p["grasp_yaw"], xy, p.get("surface_z", 0.0))
            return {"ok": bool(ok)} if ok else {"ok": False, "reason": "out of reach"}
        if name == "put_back":
            sk.put_back_motion(s, p["position"], p["grasp_yaw"])
            return {"ok": True}
        if name == "open":
            sk.open_motion(s)
            return {"ok": True}
        if name == "home":
            self.status = "home"
            s.go_home()
            return {"ok": True}
        if name == "move_joints":
            q = np.asarray(p["q"], float)
            if q.shape != (5,):
                return {"ok": False, "reason": "q needs 5 arm angles (rad)"}
            self.status = "calibration pose"
            s.move(q, float(p.get("gripper", 0.0)), float(p.get("duration", 1.5)), settle=0.6)
            return {"ok": True}
        if name == "act":                 # one raw joint action from a policy (perception/smolvla.py)
            a = np.asarray(p["action"], float)
            if a.shape != (6,):
                return {"ok": False, "error": "action needs 6 values (5 joints in degrees, gripper 0-100)"}
            self.status = "policy"
            q = np.deg2rad(a[:5])
            s.send(q, float(a[5]))
            s.q, s.grip = q, float(a[5])
            return {"ok": True}
        if name == "reset":
            self.robot.start_episode(seed=p.get("seed"))
            s.q = s.measured_q()
            s.grip = float(self.robot.get_observation()["gripper.pos"])
            self._snapshot(self.robot.get_observation())
            return {"ok": True}
        return {"ok": False, "error": f"unknown command {name}"}


def make_handler(worker):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):  # quiet: the backend polls /observation many times a second
            pass

        def _send(self, code, body, ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                st = worker.state()
                self._send(200, {"ok": True, "step": st["step"], "busy": st["busy"], "cameras": st["cameras"]})
            elif self.path == "/observation":
                self._send(200, worker.observation_npz(), "application/octet-stream")
            elif self.path == "/state":
                self._send(200, worker.state())
            else:
                self._send(404, {"error": f"no such path {self.path}"})

        def do_POST(self):
            name = self.path.strip("/")
            if name in ("trace_start", "trace_stop"):       # dataset recording (eval_voice.py run --dataset)
                n = int(self.headers.get("Content-Length") or 0)
                p = json.loads(self.rfile.read(n) or b"{}")
                if name == "trace_start":
                    self._send(200, worker.trace_start(tuple(p.get("size", (240, 320)))))
                else:
                    self._send(200, worker.trace_stop(), "application/octet-stream")
                return
            if name not in ("pick", "place", "put_back", "open", "home", "reset", "move_joints", "act"):
                self._send(404, {"error": f"no such command {self.path}"})
                return
            n = int(self.headers.get("Content-Length") or 0)
            try:
                payload = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError as exc:
                self._send(400, {"error": f"bad JSON: {exc}"})
                return
            result = worker.submit(name, payload)
            if result is None:
                self._send(409, {"error": "busy: another motion is running"})
            elif name == "act" and result.get("ok"):     # reply with the new observation (saves a request)
                self._send(200, worker.observation_npz(), "application/octet-stream")
            else:
                self._send(200, result)
    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--endpoint", default=None,
                    help="simulation server (lerobot-env-server), e.g. tcp/127.0.0.1:7448 (default: run the sim in here)")
    ap.add_argument("--seed", type=int, default=None, help="layout seed for the first episode")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to let a backend on another machine connect")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--viewer", action="store_true", help="MuJoCo window mirroring the robot (macOS: via mjpython)")
    ap.add_argument("--no-viewer", action="store_true", help="turn the window off (overrides --viewer)")
    ap.add_argument("--print-every", type=int, default=5,
                    help="print every Nth LeRobot action and observation (25 per second; 0 = off)")
    ap.add_argument("--rerun", action="store_true",
                    help="plot each joint's LeRobot action (commanded) and observation (measured) in Rerun")
    args = ap.parse_args()
    args.viewer = args.viewer and not args.no_viewer

    from platform_util import setup_gl
    setup_gl()                       # Linux without a display: offscreen rendering for the in-process sim

    worker = RobotWorker(args)
    worker.start()
    worker.ready.wait()
    if worker.failed is not None:
        sys.exit(f"robot server could not start: {worker.failed}")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(worker))
    st = worker.state()
    print(f"LeRobot robot server ready on http://{args.host}:{args.port}  "
          f"(cameras: {', '.join(st['cameras'])}; Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("stopping")
    finally:
        server.server_close()
        try:
            worker.robot.disconnect()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
