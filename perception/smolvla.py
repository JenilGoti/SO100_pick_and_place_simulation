"""SmolVLA for the simulated SO-ARM100: train it, let it drive the arm, and evaluate it on voice100.

SmolVLA is an end-to-end policy: camera frames + joint state + the command sentence in, joint actions
out (25 Hz). It sees two cameras: the fixed front camera and a camera on the gripper ("wrist", looking
along the jaws; SO100_WRIST_CAMERA=1 adds it to the simulation, this script sets that itself). It replaces the vision -> LLM -> resolver -> inverse-kinematics pipeline with one network,
so the two can be compared on the same spoken commands.

    # 0. data, fast: random layouts + template sentences, the scripted arm does each command from the
    #    simulator's true block positions (no speech, no LLM, no vision), recorded as LeRobot episodes
    .venv/bin/python perception/smolvla.py data --n 400 --seed-start 5000

    # 1. fine-tune smolvla_base on it (prints the lerobot-train command, then runs it)
    .venv/bin/python perception/smolvla.py train --success-only

    # 2. let it drive: one command, typed or spoken (add --robot-url for the three-terminal setup)
    .venv/bin/python perception/smolvla.py run --text "put the leftmost blue block on the second plate"
    .venv/bin/python perception/smolvla.py run --voice --robot-url http://127.0.0.1:8765

    # 3. evaluate on the same 100 spoken commands as eval_voice.py, side by side with a pipeline run
    .venv/bin/python perception/smolvla.py eval --compare eval/voice100/results/<pipeline run>
    #    -> eval/voice100/results/smolvla_<date>/results.csv, summary.json, summary.md

The policy defaults to the last checkpoint of step 1 (outputs/smolvla_so100/checkpoints/last/pretrained_model).
An episode ends when the arm has gone out and come back to the home pose with the gripper open (the
recorded demos end like that), or after --max-seconds.
"""

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

# SmolVLA's data and model were made with the pale plate colours: keep them (SO100_PASTEL_PLATES=0 to override).
os.environ.setdefault("SO100_PASTEL_PLATES", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from lerobot_recorder import JOINT_KEYS, _small, parse_size  # noqa: E402

DEFAULT_DATASET = os.path.join(ROOT, "datasets", "so100_smolvla")
POLICY_CAMERAS = ("front", "wrist")                    # -> SmolVLA's camera1, camera2
DEFAULT_OUT = os.path.join(ROOT, "outputs", "smolvla_so100")
DEFAULT_POLICY = os.path.join(DEFAULT_OUT, "checkpoints", "last", "pretrained_model")
RENAME_MAP = {"observation.images.front": "observation.images.camera1",
              "observation.images.wrist": "observation.images.camera2"}
HOME_DEG = np.rad2deg([0.0, -1.9, 1.75, 1.2, 0.0])     # sorter.HOME, degrees
FPS = 25


INSTALL_HINT = "Install SmolVLA's extras once:  .venv/bin/pip install 'lerobot[smolvla,training]==0.7.1'"


def need_extras(*modules):
    import importlib.util
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    if missing:
        sys.exit(f"missing {', '.join(missing)}. {INSTALL_HINT}")


def use_cameras(cameras):
    """Fixed default cameras unless --cameras is given (an SO100_CAMERAS left in the shell is ignored),
    plus the gripper camera."""
    os.environ["SO100_WRIST_CAMERA"] = "1"
    if cameras:
        os.environ["SO100_CAMERAS"] = cameras
    elif os.environ.pop("SO100_CAMERAS", None):
        print("note: ignoring SO100_CAMERAS, using the fixed default cameras (pass --cameras to change them)")


def torch_device(requested=None):
    from platform_util import auto_device
    d = auto_device(requested)
    return "cuda" if d not in ("mps", "cpu") and not str(d).startswith("cuda") else d


def bin_path(name):
    exe = os.path.join(os.path.dirname(sys.executable), name)
    return exe if os.path.exists(exe) else (shutil.which(name) or name)


# ----------------------------------------------------------------------------- command wording

def uses_ids(case):
    """"block 3" / "plate 2" name the pipeline's own numbering, which is not visible in the images:
    SmolVLA cannot learn it, so it is left out of its data and scored separately."""
    return case.get("block_phrase") == "id" or case.get("plate_phrase") == "id"


def visible_wording_only():
    """Make eval_voice.make_cases use only wording SmolVLA can ground in the images: colour,
    leftmost/rightmost, nearest/farthest, second from left/right, first/second/third/last plate."""
    import eval_voice as ev
    b, p = ev.block_phrases, ev.plate_phrases
    ev.block_phrases = lambda blocks: [x for x in b(blocks) if x[2] != "id"]
    ev.plate_phrases = lambda plates: [x for x in p(plates) if x[2] != "id"]


def cmd_testset(a):
    """A voice test set like voice100 (layouts from seed 1000, TTS audio), in visible wording only,
    so all of its commands count for SmolVLA. Run the pipeline on it too to compare."""
    import eval_voice as ev
    visible_wording_only()
    ev.cmd_make(a)


# ----------------------------------------------------------------------------- 0. fast training data

def cmd_data(a):
    """Scripted demos without Whisper, LLM or vision: the case's sentence is the task, the expected block
    and plate (known from the template) are picked and placed from the simulator's true positions."""
    from platform_util import setup_gl
    use_cameras(a.cameras)
    setup_gl(offscreen_video=True)
    import task_config as tc
    from arm_skills import LocalArm, surface_under
    from eval_voice import make_cases, truth_rows
    from lerobot_recorder import EpisodeRecorder, StepTrace
    from objects import DetectedObject
    from sort_objects import make_robot
    from sorter import Sorter

    robot = make_robot(ROOT, None, episode_length=10 ** 6)
    robot.connect()
    print(f"making {a.n} commands from layout seed {a.seed_start} ...", flush=True)
    if not a.with_ids:
        visible_wording_only()
    cases = make_cases(robot, a.n, a.seed_start, a.per_layout, np.random.default_rng(a.rng))
    size = parse_size(a.image_size)
    rec = EpisodeRecorder(a.dataset, a.repo_id, size, fps=FPS, success_only=not a.keep_failed,
                          cameras=POLICY_CAMERAS)
    with open(os.path.join(rec.root, "meta", "data_cases.jsonl"), "a") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
    robot.start_episode(seed=cases[0]["seed"])
    sorter = Sorter(robot, None, fps=FPS, log=lambda m: None)
    arm = LocalArm(sorter)

    def truth_objects(rows, skip=None):
        return [DetectedObject(kind=tc.OBJECT_TYPES[int(round(r[0]))], position=r[1:4].copy(), yaw=float(r[4]),
                               half_size=r[5:8].copy()) for s_, r in enumerate(rows) if r[0] >= 0 and s_ != skip]

    t_all, ok_n = time.time(), 0
    for c in cases:
        t0 = time.time()
        robot.start_episode(seed=c["seed"])
        sorter.q, sorter.grip = sorter.measured_q(), float(robot.get_observation()["gripper.pos"])
        slot, station = c["expected_slot"], c["expected_station"]
        rows = truth_rows(robot)
        trace = StepTrace(size, robot.get_observation(), cameras=POLICY_CAMERAS)
        sorter.on_step = trace.add
        note = ""
        try:
            r = rows[slot]
            picked, info = arm.pick(r[1:4], float(r[4]), r[5:8])
            if not picked:
                note = f"pick: {info}"
            else:
                robot.get_observation()
                held = truth_rows(robot)[slot]
                if held[3] < held[7] + 0.02:
                    note = "missed grasp"
                    arm.open()
                else:
                    xy = np.array(tc.STATIONS[station], float)
                    surf = surface_under(xy, truth_objects(truth_rows(robot), skip=slot), held[1:4])
                    if not arm.place(held[1:4], float(held[7]), info, xy, surf):
                        note = "place out of reach"
                        arm.put_back(r[1:4], info)
            arm.home()
        except Exception as exc:  # noqa: BLE001
            note = f"robot error: {exc}"
        sorter.on_step = None
        robot.get_observation()
        fin = truth_rows(robot)[slot][1:4]
        success = int(tc.station_of(fin[:2]) == station and fin[2] < 0.08)
        ok_n += success
        ep = rec.save(trace.arrays(), c["text"], {"id": c["id"], "seed": c["seed"], "success": success,
                                                   "expected_station": station, "note": note})
        print(f"[{c['id']:4d}] {'OK ' if success else 'FAIL'} {len(trace):4d} steps "
              f"{'' if ep is None else f'episode {ep}'} {note} | {c['text']}  ({time.time() - t0:.1f} s)", flush=True)
    robot.disconnect()
    failed = rec.finalize()
    print(f"\n{ok_n}/{len(cases)} succeeded; {rec.saved} episodes saved to {rec.root} "
          f"({rec.skipped} skipped) in {(time.time() - t_all) / 60:.1f} min")
    if failed:
        print(f"failed episodes kept (--keep-failed): {failed}; smolvla.py train --success-only leaves them out")


# ----------------------------------------------------------------------------- 1. training

def failed_episodes(dataset):
    path = os.path.join(dataset, "meta", "eval_episodes.jsonl")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return sorted({r["episode_index"] for r in rows if not r.get("success")})


def dataset_repo_id(dataset):
    with open(os.path.join(dataset, "meta", "info.json")) as f:
        info = json.load(f)
    return info.get("repo_id") or "local/" + os.path.basename(os.path.normpath(dataset))


# per device: (batch size, steps). A Mac GPU has no mixed precision in LeRobot and is several times slower
# than an NVIDIA GPU, so the Mac default is a shorter first run; resume or use Colab to train longer.
DEVICE_DEFAULTS = {"cuda": (32, 20000), "mps": (8, 5000), "cpu": (4, 1000)}


def train_command(a, dataset, repo_id, device):
    cmd = [bin_path("lerobot-train"),
           f"--dataset.repo_id={repo_id}", f"--dataset.root={dataset}",
           f"--rename_map={json.dumps(RENAME_MAP)}",
           "--policy.empty_cameras=1", f"--policy.device={device}", "--policy.push_to_hub=false",
           f"--batch_size={a.batch_size}", f"--steps={a.steps}", f"--save_freq={a.save_freq}",
           f"--log_freq={a.log_freq}", f"--num_workers={a.num_workers}",
           f"--output_dir={a.output_dir}", f"--job_name={os.path.basename(os.path.normpath(a.output_dir))}"]
    if a.resume:
        cmd = [bin_path("lerobot-train"), f"--config_path={a.output_dir}/checkpoints/last/pretrained_model/train_config.json",
               "--resume=true"]
    else:
        cmd.insert(1, f"--policy.path={a.base}")
    if device == "cuda":
        cmd.append("--policy.use_amp=true")
    if a.wandb:
        cmd.append("--wandb.enable=true")
    return cmd


def cmd_train(a):
    dataset = os.path.abspath(a.dataset)
    from lerobot_recorder import check_complete
    if not check_complete(dataset):
        sys.exit(f"{dataset} is not a LeRobot dataset: make one with  smolvla.py data --dataset {a.dataset}")
    if not a.dry_run:
        need_extras("transformers", "accelerate", "datasets")
    with open(os.path.join(dataset, "meta", "info.json")) as f:
        feats = json.load(f)["features"]
    missing = [c for c in POLICY_CAMERAS if f"observation.images.{c}" not in feats]
    if missing:
        sys.exit(f"{dataset} has no {', '.join(missing)} camera (recorded before the gripper camera was added): "
                 "make new data with  smolvla.py data")
    repo_id = dataset_repo_id(dataset)
    device = torch_device(a.device)
    batch, steps = DEVICE_DEFAULTS.get(device, (16, 20000))
    a.batch_size = a.batch_size or batch
    a.steps = a.steps or steps
    print(f"device {device}: batch size {a.batch_size}, {a.steps} steps")
    failed = failed_episodes(dataset)
    if a.success_only and failed and not a.resume:
        clean = dataset + "_ok"
        if os.path.exists(clean):
            print(f"using {clean} (delete it to rebuild it without the failed episodes)")
        else:
            cmd = [bin_path("lerobot-edit-dataset"), f"--repo_id={repo_id}", f"--root={dataset}",
                   f"--new_repo_id={repo_id}_ok", f"--new_root={clean}", "--operation.type=delete_episodes",
                   f"--operation.episode_indices={failed}"]
            print(f"dropping {len(failed)} failed episodes:\n  " + " ".join(cmd), flush=True)
            if not a.dry_run:
                subprocess.run(cmd, check=True)
        dataset, repo_id = clean, repo_id + "_ok"
    if os.path.exists(a.output_dir) and not a.resume and not a.dry_run:
        sys.exit(f"{a.output_dir} exists: add --resume to continue it, or pass a new --output-dir")
    cmd = train_command(a, dataset, repo_id, device)
    print("running:\n  " + " ".join(cmd if "--rename_map" not in " ".join(cmd) else
                                    [c if not c.startswith("--rename_map") else f"--rename_map='{json.dumps(RENAME_MAP)}'"
                                     for c in cmd]), flush=True)
    if a.dry_run:
        return
    sys.exit(subprocess.run(cmd).returncode)


# ----------------------------------------------------------------------------- 2. the policy driving the arm

class SmolVLADriver:
    """Loads a trained SmolVLA checkpoint and turns one observation into one joint action."""

    def __init__(self, path, device=None, image_size=None):
        need_extras("transformers")
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        if not os.path.exists(path) and os.sep in path:
            sys.exit(f"no policy at {path}: train one first (smolvla.py train) or pass --policy")
        self.torch = torch
        self.device = torch_device(device)
        self.policy = SmolVLAPolicy.from_pretrained(path).to(self.device).eval()
        self.policy.config.device = self.device
        self.pre, self.post = make_pre_post_processors(
            self.policy.config, pretrained_path=path,
            preprocessor_overrides={"device_processor": {"device": self.device},
                                    "rename_observations_processor": {"rename_map": RENAME_MAP}})
        self.size = image_size or self._train_image_size(path)

    @staticmethod
    def _train_image_size(path):
        """The image size of the dataset the policy was trained on (images are fed the same way)."""
        try:
            with open(os.path.join(path, "train_config.json")) as f:
                root = json.load(f)["dataset"]["root"]
            with open(os.path.join(root, "meta", "info.json")) as f:
                return tuple(json.load(f)["features"]["observation.images.front"]["shape"][:2])
        except Exception:  # noqa: BLE001
            return (240, 320)

    def reset(self):
        self.policy.reset()
        self.pre.reset() if hasattr(self.pre, "reset") else None

    def act(self, obs, task):
        from lerobot.policies.utils import prepare_observation_for_inference
        frame = {f"observation.images.{c}": _small(obs[c], self.size) for c in POLICY_CAMERAS}
        frame["observation.state"] = np.array([float(obs[k]) for k in JOINT_KEYS], np.float32)
        with self.torch.inference_mode():
            batch = self.pre(prepare_observation_for_inference(frame, self.device, task, "so100_follower"))
            action = self.post(self.policy.select_action(batch))
        a = action.squeeze(0).float().cpu().numpy()
        return dict(zip(JOINT_KEYS, a.tolist()))


class LocalStepper:
    """The simulation in this process, driven through LeRobot's SimRobot."""

    def __init__(self, robot):
        self.robot = robot

    def observe(self):
        return self.robot.get_observation()

    def step(self, action):
        self.robot.send_action(action)
        return self.robot.get_observation()

    def reset(self, seed):
        self.robot.start_episode(seed=seed)
        return self.robot.get_observation()


class RemoteStepper:
    """robot_server.py (three-terminal setup): /act sends one action and returns the new observation."""

    def __init__(self, url):
        from arm_skills import RemoteRobot, _request
        self.url = url.rstrip("/")
        self._request = _request
        self.robot = RemoteRobot(self.url)          # also keeps the simulator truth for the evaluation
        if "wrist" not in self.robot.info.get("cameras", []):
            sys.exit("the simulation has no gripper camera: restart terminal 1 (lerobot-env-server) with "
                     "SO100_WRIST_CAMERA=1 SO100_PASTEL_PLATES=1 in front of the command, then restart robot_server.py")

    def _parse(self, raw):
        from types import SimpleNamespace
        z = np.load(io.BytesIO(raw), allow_pickle=False)
        obs = {k[4:]: z[k] for k in z.files if k.startswith("cam_")}
        obs.update(zip(JOINT_KEYS, map(float, z["joints"])))
        if "env_state" in z.files:
            self.robot.latest = SimpleNamespace(obs={"observation.environment_state": z["env_state"][None]})
        return obs

    def observe(self):
        return self.robot.get_observation()

    def _post(self, name, payload, timeout, wait_s=60.0):
        """POST, waiting while the server is busy with another motion (HTTP 409), e.g. a home or reset
        still running, or another client (backend, an earlier run) still moving the arm."""
        t0, told = time.time(), False
        while True:
            try:
                return self._request(self.url + "/" + name, payload, timeout=timeout)
            except Exception as exc:  # noqa: BLE001
                if "409" not in str(exc) or time.time() - t0 > wait_s:
                    if "409" in str(exc):
                        sys.exit("the robot server stayed busy for a minute: another program is moving the arm "
                                 "(stop the backend / other runs in terminal 3), or restart terminal 2")
                    raise
                if not told:
                    print("  robot server busy with another motion, waiting ...", flush=True)
                    told = True
                time.sleep(0.2)

    def step(self, action):
        try:
            raw = self._post("act", {"action": [float(action[k]) for k in JOINT_KEYS]}, timeout=30)
        except Exception as exc:  # noqa: BLE001
            if "404" in str(exc) or "no such command" in str(exc):
                sys.exit("the robot server has no /act: restart robot_server.py with the new code")
            raise
        if raw[:1] == b"{":
            raise RuntimeError(f"robot server: {json.loads(raw).get('error')}")
        return self._parse(raw)

    def reset(self, seed):
        self._post("reset", {"seed": seed}, timeout=60)
        return self.observe()


class EndDetector:
    """Done when the arm went out (> out_deg from home), came back (< back_deg) with the gripper open,
    and stayed there for hold_s."""

    def __init__(self, out_deg=20.0, back_deg=8.0, open_below=25.0, hold_s=0.8):
        self.out_deg, self.back_deg, self.open_below = out_deg, back_deg, open_below
        self.hold = int(hold_s * FPS)
        self.went_out, self.still = False, 0

    def __call__(self, obs):
        q = np.array([float(obs[k]) for k in JOINT_KEYS[:5]])
        d = float(np.max(np.abs(q - HOME_DEG)))
        self.went_out |= d > self.out_deg
        home = self.went_out and d < self.back_deg and float(obs["gripper.pos"]) < self.open_below
        self.still = self.still + 1 if home else 0
        return self.still >= self.hold


def run_episode(driver, stepper, task, max_seconds=30.0, obs=None, on_step=None):
    """Policy loop at 25 Hz of simulated time. Returns (steps, seconds of wall time, ended_by)."""
    driver.reset()
    end = EndDetector()
    obs = stepper.observe() if obs is None else obs
    t0, n = time.time(), 0
    for n in range(1, int(max_seconds * FPS) + 1):
        action = driver.act(obs, task)
        obs = stepper.step(action)
        if on_step is not None:
            on_step(obs, action)
        if end(obs):
            return n, time.time() - t0, "home"
    return n, time.time() - t0, "timeout"


class LiveView:
    """Rerun window for smolvla.py run: the two pictures SmolVLA gets (front, gripper camera), the
    command, and per joint the action SmolVLA sends against the measured position, step by step."""

    def __init__(self, kind="rerun"):
        self.rr = None
        self.n = 0
        if kind != "rerun":
            return
        try:
            import rerun as rr
        except ImportError:
            print("live view off: rerun is not installed (.venv/bin/pip install rerun-sdk)")
            return
        self.rr = rr
        rr.init("so100_smolvla", spawn=True)
        try:
            import rerun.blueprint as rrb
            rr.send_blueprint(rrb.Blueprint(rrb.Vertical(
                rrb.Horizontal(rrb.Spatial2DView(origin="camera/front", name="front camera (camera1)"),
                               rrb.Spatial2DView(origin="camera/wrist", name="gripper camera (camera2)")),
                rrb.Horizontal(rrb.TimeSeriesView(origin="joints", name="SmolVLA action vs measured (deg)"),
                               rrb.TextLogView(origin="log", name="commands")),
                row_shares=[3, 2])))
        except Exception:  # noqa: BLE001  (older rerun: default layout)
            pass

    def _time(self):
        rr = self.rr
        if hasattr(rr, "set_time"):
            rr.set_time("step", sequence=self.n)
        else:
            rr.set_time_sequence("step", self.n)

    def text(self, msg):
        if self.rr is not None:
            self._time()
            self.rr.log("log", self.rr.TextLog(msg))

    def step(self, obs, action):
        if self.rr is None:
            return
        rr = self.rr
        self.n += 1
        self._time()
        for c in POLICY_CAMERAS:
            if c in obs:
                img = rr.Image(np.asarray(obs[c]))
                rr.log(f"camera/{c}", img.compress(jpeg_quality=85) if hasattr(img, "compress") else img)
        scalar = getattr(rr, "Scalars", None) or getattr(rr, "Scalar")
        for k in JOINT_KEYS:
            j = k.replace(".pos", "")
            rr.log(f"joints/{j}/action", scalar(float(action[k])))
            rr.log(f"joints/{j}/measured", scalar(float(obs[k])))


def make_stepper(a):
    from platform_util import setup_gl
    if a.robot_url:
        if a.cameras:
            print("note: --cameras only applies to the in-process simulation; with --robot-url set "
                  "SO100_CAMERAS in the terminal that runs the simulation")
        return RemoteStepper(a.robot_url)
    use_cameras(a.cameras)
    setup_gl(offscreen_video=True)
    from sort_objects import make_robot
    robot = make_robot(ROOT, None, episode_length=10 ** 6, render=True)
    robot.connect()
    robot.start_episode(seed=getattr(a, "seed", None))
    return LocalStepper(robot)


def cmd_run(a):
    if not a.text and not a.voice:
        sys.exit("give --text \"...\" or --voice")
    stepper = make_stepper(a)
    if a.seed is not None and a.robot_url:
        stepper.reset(a.seed)
    driver = SmolVLADriver(a.policy, a.device)
    view = LiveView(a.view)
    while True:
        text = a.text
        if a.voice:
            from voice import Recorder, Transcriber
            tr = getattr(cmd_run, "_tr", None) or Transcriber(a.whisper)
            cmd_run._tr = tr
            rec = Recorder(a.mic)
            k = input("Enter, speak the command, Enter ('q' quits): ").strip().lower()
            if k == "q":
                break
            rec.start()
            input("  recording ... Enter when done")
            text = tr(rec.stop())
            print(f"  heard: {text!r}")
            if not text:
                continue
        view.text(f"command: {text}")
        steps, secs, why = run_episode(driver, stepper, text, a.max_seconds, on_step=view.step)
        done = f"{text!r}: {steps} actions ({steps / FPS:.1f} s of motion, {secs:.1f} s wall), ended by {why}"
        view.text(done)
        print(done)
        if not a.voice:
            break


# ----------------------------------------------------------------------------- 3. evaluation on voice100

def cmd_eval(a):
    import csv
    import task_config as tc
    from eval_voice import _rate, _stat, load_cases, load_wav, truth_rows, truth_scene, wer
    cases = load_cases(a.dir)
    n_ids = sum(uses_ids(c) for c in cases)
    if not a.include_id_commands:
        cases = [c for c in cases if not uses_ids(c)]
        print(f"leaving out {n_ids} \"block N\" / \"plate N\" commands (--include-id-commands runs them too)")
    if a.limit:
        cases = cases[:a.limit]
    name = a.name or "smolvla_" + time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(a.dir, "results", name)
    os.makedirs(out_dir, exist_ok=True)
    stepper = make_stepper(a)
    print(f"loading SmolVLA {a.policy} ...", flush=True)
    driver = SmolVLADriver(a.policy, a.device)
    tr = None
    if not a.exact_text:
        from voice import Transcriber
        tr = Transcriber(a.whisper)
        tr.warm_up()
    fields = ["id", "seed", "voice", "block_phrase", "plate_phrase", "text", "transcript", "wer", "asr_s",
              "steps", "ended_by", "final_station", "success", "final_err_mm", "moved_other", "motion_s", "total_s"]
    rows, t_all = [], time.time()
    for c in cases:
        t0 = time.time()
        r = {k: "" for k in fields}
        r.update({k: c[k] for k in ("id", "seed", "voice", "block_phrase", "plate_phrase", "text")})
        obs = stepper.reset(c["seed"])
        rows0 = truth_rows(stepper.robot)
        if c.get("expected_block_id"):           # is this the scene the test case was made for?
            now = next((b.label for slot, b in truth_scene(rows0)[0] if slot == c["expected_slot"]), None)
            if now != c["expected_block_id"]:
                sys.exit(f"case {c['id']}: layout {c['seed']} is not the scene {a.dir}/cases.jsonl was made with "
                         f"(expected {c['expected_block_id']} at slot {c['expected_slot']}, the simulator has {now}).\n"
                         "Make the test set again with the current simulator: smolvla.py testset --n 100 "
                         "(or start the simulation with the setting used at testset time, e.g. SO100_FIXED_BLOCKS=1).")
        if tr is not None:
            r["transcript"] = tr(load_wav(os.path.join(a.dir, c["audio"])))
            r["asr_s"] = round(tr.last_seconds, 2)
        else:
            r["transcript"] = c["text"]
            r["asr_s"] = 0.0
        r["wer"] = round(wer(c["text"], r["transcript"]), 3)
        steps, secs, why = run_episode(driver, stepper, r["transcript"] or "(nothing heard)", a.max_seconds, obs=obs)
        r["steps"], r["ended_by"], r["motion_s"] = steps, why, round(secs, 1)
        stepper.observe()
        rows1 = truth_rows(stepper.robot)
        exp_slot, exp_station = c["expected_slot"], c["expected_station"]
        fin = rows1[exp_slot][1:4]
        st = tc.station_of(fin[:2])
        r["final_station"] = st or ""
        r["success"] = int(st == exp_station and fin[2] < 0.08)
        if r["success"]:
            r["final_err_mm"] = round(float(np.hypot(*(fin[:2] - np.array(tc.STATIONS[exp_station])))) * 1000, 1)
        r["moved_other"] = int(any(np.linalg.norm(rows1[s][1:3] - rows0[s][1:3]) > 0.01
                                   for s in range(len(rows0)) if s != exp_slot and rows0[s][0] >= 0))
        r["total_s"] = round(time.time() - t0, 1)
        rows.append(r)
        print(f"[{c['id']:3d}] {'OK ' if r['success'] else 'FAIL'} {why:<7} {steps:4d} steps "
              f"{'(moved another block) ' if r['moved_other'] else ''}| {c['text']!r} -> {r['transcript']!r}",
              flush=True)
        with open(os.path.join(out_dir, "results.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    by = {}
    for key in ("block_phrase", "plate_phrase", "voice"):
        groups = {}
        for r in rows:
            groups.setdefault(r[key] or "-", []).append(r)
        by[key] = {g: {"n": len(rs), "success_%": _rate(rs, "success")} for g, rs in sorted(groups.items())}
    all_rows = rows
    id_rows = [r for r in all_rows if uses_ids(r)]
    rows = [r for r in all_rows if not uses_ids(r)]          # the main score: wording SmolVLA can see
    s = {"n": len(rows), "n_id_commands": len(id_rows), "id_commands_success_%": _rate(id_rows, "success"),
         "policy": a.policy, "mode": "three-part workflow" if a.robot_url else "single process",
         "input": "exact sentence" if a.exact_text else f"Whisper {a.whisper} transcript",
         "minutes": round((time.time() - t_all) / 60, 1),
         "end_to_end_success_%": _rate(rows, "success"),
         "wer_mean_%": round(100 * float(np.mean([r["wer"] for r in rows])), 1) if rows else None,
         "moved_another_block_%": _rate(rows, "moved_other"),
         "ended_at_home_%": _rate([{**r, "x": int(r["ended_by"] == "home")} for r in rows], "x"),
         "final_position_error_mm": _stat(r["final_err_mm"] for r in rows),
         "seconds": {k: _stat(r[k] for r in rows) for k in ("asr_s", "motion_s", "total_s")},
         "by": by}
    if a.compare:
        s["compare"] = pipeline_subset(a.compare, {int(r["id"]) for r in rows})
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(s, f, indent=2)
    md = eval_md(s)
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(md)
    print("\n" + md + f"\nresults: {out_dir}/results.csv, summary.json, summary.md")


def pipeline_subset(run_dir, ids):
    """The pipeline's results on exactly the same commands (from its results.csv)."""
    import csv
    from eval_voice import _rate, _stat
    with open(os.path.join(run_dir, "results.csv")) as f:
        prow = [r for r in csv.DictReader(f) if int(r["id"]) in ids]
    return {"run": run_dir, "n": len(prow), "end_to_end_success_%": _rate(prow, "success"),
            "wer_mean_%": round(100 * float(np.mean([float(r["wer"]) for r in prow])), 1) if prow else None,
            "final_position_error_mm": _stat(r["final_err_mm"] for r in prow),
            "total_s": _stat(r["total_s"] for r in prow),
            "missing": len(ids) - len(prow)}


def eval_md(s):
    def f(x):
        return "-" if x is None else x
    p = s.get("compare")
    med = (s["final_position_error_mm"] or {}).get("median")
    tot = (s["seconds"]["total_s"] or {}).get("median")
    lines = [f"# SmolVLA on voice100 ({s['n']} commands in visible wording)", "",
             f"Policy `{s['policy']}`, {s['mode']}, input: {s['input']}, {s['minutes']} min", ""]
    if p:
        lines += ["| | SmolVLA | Pipeline (vision + LLM + IK) |", "|---|---|---|",
                  f"| **Right block on the right plate** | **{f(s['end_to_end_success_%'])} %** | "
                  f"**{f(p.get('end_to_end_success_%'))} %** |",
                  f"| Speech: word error rate | {f(s['wer_mean_%'])} % | {f(p.get('wer_mean_%'))} % |",
                  f"| Final position error, median | {f(med)} mm | "
                  f"{f((p.get('final_position_error_mm') or {}).get('median'))} mm |",
                  f"| Time per command, median | {f(tot)} s | {f((p.get('total_s') or {}).get('median'))} s |",
                  f"| Commands | {s['n']} | {f(p.get('n'))} |", "",
                  f"Both on the same commands, without \"block N\" / \"plate N\" wording. Pipeline run: `{p['run']}`"
                  + (f" ({p['missing']} of these commands are not in it)" if p.get("missing") else ""), ""]
    lines += ["| SmolVLA | Result |", "|---|---|",
              f"| **Right block on the right plate** | **{f(s['end_to_end_success_%'])} %** |",
              f"| Moved a block it was not asked to move | {f(s['moved_another_block_%'])} % |",
              f"| Came back home by itself (else timed out) | {f(s['ended_at_home_%'])} % |",
              f"| Final position error (block centre to plate centre) | median {f(med)} mm |",
              f"| Speech: word error rate | {f(s['wer_mean_%'])} % |"]
    if s.get("n_id_commands"):
        lines.append(f"| \"block N\" / \"plate N\" commands (not in the score above) | "
                     f"{f(s['id_commands_success_%'])} % of {s['n_id_commands']} |")
    for key, groups in s["by"].items():
        lines += ["", f"| {key} | n | success % |", "|---|---|---|"]
        lines += [f"| {g} | {v['n']} | {f(v['success_%'])} |" for g, v in groups.items()]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- command line

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ts = sub.add_parser("testset", help="voice test set without \"block N\" / \"plate N\" wording")
    ts.add_argument("--n", type=int, default=100)
    ts.add_argument("--dir", default=os.path.join(ROOT, "eval", "voice100_visible"))
    ts.add_argument("--seed-start", type=int, default=1000, help="first layout seed (data uses 5000+)")
    ts.add_argument("--per-layout", type=int, default=2)
    ts.add_argument("--rng", type=int, default=0)
    ts.add_argument("--tts", default="auto", choices=["auto", "say", "espeak", "piper"])
    ts.add_argument("--piper-model", default=None)

    d = sub.add_parser("data", help="fast training data: scripted demos from true positions, no speech/LLM/vision")
    d.add_argument("--n", type=int, default=400, help="number of commands (episodes)")
    d.add_argument("--seed-start", type=int, default=5000, help="first layout seed (voice100 uses 1000+)")
    d.add_argument("--per-layout", type=int, default=2, help="commands per layout")
    d.add_argument("--rng", type=int, default=0, help="seed for choosing sentences")
    d.add_argument("--dataset", default=DEFAULT_DATASET, help="appends if it already holds a dataset")
    d.add_argument("--repo-id", default="local/so100_smolvla")
    d.add_argument("--image-size", default="240x320", help="HxW")
    d.add_argument("--keep-failed", action="store_true", help="also save commands that failed (marked in meta)")
    d.add_argument("--cameras", default=None, help="camera places, same as SO100_CAMERAS (default: the fixed cameras)")
    d.add_argument("--with-ids", action="store_true",
                   help='also use "block 3" / "plate 2" commands (SmolVLA cannot see those numbers)')

    t = sub.add_parser("train", help="fine-tune smolvla_base with lerobot-train")
    t.add_argument("--dataset", default=DEFAULT_DATASET)
    t.add_argument("--success-only", action="store_true", help="train on a copy without the failed episodes")
    t.add_argument("--base", default="lerobot/smolvla_base", help="pretrained policy to start from")
    t.add_argument("--output-dir", default=DEFAULT_OUT)
    t.add_argument("--steps", type=int, default=None, help="default: 5000 on a Mac, 20000 on CUDA")
    t.add_argument("--batch-size", type=int, default=None, help="default: 8 on a Mac, 32 on CUDA")
    t.add_argument("--save-freq", type=int, default=1000)
    t.add_argument("--log-freq", type=int, default=100)
    t.add_argument("--num-workers", type=int, default=4)
    t.add_argument("--device", default=None, help="mps, cuda or cpu (default: the best available)")
    t.add_argument("--resume", action="store_true", help="continue the run in --output-dir")
    t.add_argument("--wandb", action="store_true")
    t.add_argument("--dry-run", action="store_true", help="only print the commands")

    def common(p):
        p.add_argument("--policy", default=DEFAULT_POLICY, help="trained checkpoint folder (or a Hub id)")
        p.add_argument("--robot-url", default=None, help="robot_server.py, e.g. http://127.0.0.1:8765 "
                                                         "(default: simulation in this process)")
        p.add_argument("--device", default=None)
        p.add_argument("--whisper", default="small")
        p.add_argument("--cameras", default=None,
                       help="camera places for the in-process simulation (default: the fixed cameras); "
                            "use the places the training data was recorded with")
        p.add_argument("--max-seconds", type=float, default=30.0, help="simulated seconds before giving up")

    r = sub.add_parser("run", help="SmolVLA carries out one typed or spoken command")
    common(r)
    r.add_argument("--text", default=None)
    r.add_argument("--voice", action="store_true", help="speak commands (repeats until 'q')")
    r.add_argument("--mic", default=None)
    r.add_argument("--seed", type=int, default=None, help="layout seed")
    r.add_argument("--view", choices=["rerun", "none"], default="rerun",
                   help="live Rerun window: both cameras, the command, SmolVLA's joint actions (default rerun)")

    e = sub.add_parser("eval", help="SmolVLA on the voice100 cases (made by eval_voice.py make)")
    common(e)
    vis_dir = os.path.join(ROOT, "eval", "voice100_visible")
    e.add_argument("--dir", default=vis_dir if os.path.exists(os.path.join(vis_dir, "cases.jsonl"))
                   else os.path.join(ROOT, "eval", "voice100"), help="test set (default: voice100_visible if made)")
    e.add_argument("--limit", type=int, default=0, help="only the first N cases (quick check)")
    e.add_argument("--name", default=None, help="results folder name (default: smolvla_date_time)")
    e.add_argument("--exact-text", action="store_true", help="give SmolVLA the exact sentence instead of Whisper's")
    e.add_argument("--include-id-commands", action="store_true",
                   help='also run the "block N" / "plate N" commands (reported separately)')
    e.add_argument("--compare", default=None, metavar="RESULTS_DIR",
                   help="an eval_voice.py results folder to put side by side in summary.md")
    a = ap.parse_args()
    {"testset": cmd_testset, "data": cmd_data, "train": cmd_train, "run": cmd_run, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
