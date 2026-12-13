"""Save eval commands as LeRobot dataset episodes, ready to fine-tune SmolVLA.

One episode = one executed command: every 25 Hz control step of the arm (pick, place, home) with
    observation.images.front / .side   camera frames (downscaled, default 240x320), stored as video
    observation.state                  the 6 joint positions measured before the action (degrees, gripper 0-100)
    action                             the 6 joint targets sent with robot.send_action()
    task                               the command sentence
Per-episode eval results (case id, success, ...) go to meta/eval_episodes.jsonl next to LeRobot's metadata.

StepTrace collects the steps (in this process through Sorter.on_step, or inside robot_server.py);
EpisodeRecorder writes them with LeRobotDataset.
"""

import atexit
import io
import json
import os

import numpy as np

JOINT_KEYS = ("shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos",
              "wrist_roll.pos", "gripper.pos")
CAMERAS = ("front", "side")


def parse_size(s):
    """'240x320' -> (240, 320)  (height x width)."""
    h, w = (int(v) for v in str(s).lower().split("x"))
    return h, w


def _small(img, size):
    import cv2
    img = np.asarray(img)
    if img.shape[:2] == tuple(size):
        return np.ascontiguousarray(img, dtype=np.uint8)
    return cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_AREA).astype(np.uint8)


class StepTrace:
    """Pairs each action with the observation that came BEFORE it (the LeRobot convention).

    start_obs: the observation the first action was chosen from. add(obs, action) is called right
    after send_action(action) with the new observation."""

    def __init__(self, size, start_obs, cameras=CAMERAS):
        self.size = tuple(size)
        self.cameras = tuple(cameras)
        self.images = {c: [] for c in self.cameras}
        self.state, self.action = [], []
        self._prev = self._grab(start_obs)

    def _grab(self, obs):
        return ({c: _small(obs[c], self.size) for c in self.cameras if c in obs},
                np.array([float(obs[k]) for k in JOINT_KEYS], np.float32))

    def add(self, obs, action):
        imgs, state = self._prev
        for c in self.cameras:
            self.images[c].append(imgs[c])
        self.state.append(state)
        self.action.append(np.array([float(action[k]) for k in JOINT_KEYS], np.float32))
        self._prev = self._grab(obs)

    def __len__(self):
        return len(self.action)

    def arrays(self):
        n = len(self)
        out = {f"img_{c}": np.stack(v) if n else np.zeros((0, *self.size, 3), np.uint8)
               for c, v in self.images.items()}
        out["state"] = np.stack(self.state) if n else np.zeros((0, 6), np.float32)
        out["action"] = np.stack(self.action) if n else np.zeros((0, 6), np.float32)
        return out

    def to_npz(self):
        buf = io.BytesIO()
        np.savez(buf, **self.arrays())
        return buf.getvalue()


def arrays_from_npz(raw):
    if not raw:
        return {"action": np.zeros((0, 6), np.float32)}
    z = np.load(io.BytesIO(raw), allow_pickle=False)
    return {k: z[k] for k in z.files}


def features(size, cameras=CAMERAS):
    h, w = size
    f = {f"observation.images.{c}": {"dtype": "video", "shape": (h, w, 3),
                                    "names": ["height", "width", "channels"]} for c in cameras}
    f["observation.state"] = {"dtype": "float32", "shape": (6,), "names": list(JOINT_KEYS)}
    f["action"] = {"dtype": "float32", "shape": (6,), "names": list(JOINT_KEYS)}
    return f


def check_complete(root):
    """A dataset whose run stopped before finalize() has no meta/episodes; LeRobot then looks for it
    on the Hugging Face Hub (401 / RepositoryNotFoundError). Say so plainly instead."""
    root = os.path.abspath(root)
    if not os.path.exists(os.path.join(root, "meta", "info.json")):
        return False
    if not os.path.isdir(os.path.join(root, "meta", "episodes")):
        raise SystemExit(f"{root} is incomplete: the run that wrote it stopped before it finished "
                         "(meta/episodes is missing), so LeRobot cannot read it. Rename or delete that folder "
                         "and record again.")
    return True


class EpisodeRecorder:
    """Writes one LeRobot episode per command into root (created, or appended to if it exists).

    Each episode is finalized as soon as it is saved (its own parquet and mp4 files), so the dataset is
    complete and readable after every command, even while a long run is still going or if it is stopped."""

    def __init__(self, root, repo_id="local/so100_voice_eval", size=(240, 320), fps=25, success_only=False,
                 cameras=CAMERAS):
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
        except ImportError as exc:
            raise SystemExit(f"--dataset needs LeRobot's dataset extra ({exc}).\n"
                             "Install it with:  .venv/bin/pip install 'lerobot[dataset]==0.7.1'") from None
        self._cls = LeRobotDataset
        self.root, self.repo_id, self.size, self.fps = os.path.abspath(root), repo_id, tuple(size), fps
        self.success_only = success_only
        self.cameras = tuple(cameras)
        self.ds = None
        if check_complete(self.root):
            self._open()
            have_cams = tuple(k.split(".")[-1] for k in self.ds.meta.features if k.startswith("observation.images."))
            if set(have_cams) != set(self.cameras):
                raise SystemExit(f"{self.root} was recorded with cameras {', '.join(have_cams)}, not "
                                 f"{', '.join(self.cameras)}: use a new dataset folder")
            have = tuple(self.ds.meta.features[f"observation.images.{self.cameras[0]}"]["shape"][:2])
            if have != self.size:
                raise SystemExit(f"{self.root} has {have[0]}x{have[1]} images; use --dataset-image-size "
                                 f"{have[0]}x{have[1]} or a new --dataset folder")
        else:
            self.ds = LeRobotDataset.create(repo_id, fps=fps, features=features(self.size, self.cameras), root=self.root,
                                            robot_type="so100_follower", use_videos=True)
        self.meta_path = os.path.join(self.root, "meta", "eval_episodes.jsonl")
        self.saved, self.skipped = 0, 0
        atexit.register(self._close)        # also on Ctrl-C or an error

    def _open(self):
        if self.ds is None:
            self.ds = self._cls.resume(self.repo_id, root=self.root)

    def _close(self):
        if self.ds is not None:
            self.ds.finalize()
            self.ds = None

    def save(self, arrays, task, info):
        """arrays: StepTrace.arrays() (or from robot_server). info: eval results, success included."""
        n = len(arrays["action"])
        if n == 0 or (self.success_only and not info.get("success")):
            self.skipped += 1
            return None
        self._open()
        for i in range(n):
            frame = {f"observation.images.{c}": arrays[f"img_{c}"][i] for c in self.cameras}
            frame["observation.state"] = arrays["state"][i]
            frame["action"] = arrays["action"][i]
            frame["task"] = task
            self.ds.add_frame(frame)
        ep = self.ds.meta.total_episodes
        self.ds.save_episode()
        self._close()                       # write the parquet footers now: readable after every episode
        with open(self.meta_path, "a") as f:
            f.write(json.dumps({"episode_index": ep, "frames": n, "task": task, **info}) + "\n")
        self.saved += 1
        return ep

    def finalize(self):
        """Close the dataset; returns the indices of failed episodes (from meta/eval_episodes.jsonl)."""
        self._close()
        failed = []
        if os.path.exists(self.meta_path):
            with open(self.meta_path) as f:
                rows = [json.loads(line) for line in f if line.strip()]
            failed = sorted({r["episode_index"] for r in rows if not r.get("success")})
        return failed
