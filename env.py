"""LeRobot EnvHub adapter for the local SO-ARM100 MuJoCo sorting scene.

Run with LeRobot's ``--robot.type=sim --robot.env.type=envhub`` interface.
LeRobot actions and observations use SO follower component names, arm angles in
degrees, and a gripper percentage (0=open, 100=closed). MuJoCo receives radians.

Scene: coloured blocks (types in task_config.OBJECT_TYPES) start in the red pick
zone; stations A/B/C sit on the right. Each object's type and pose is published as
``observation.environment_state`` (layout in task_config.OBJ_FIELDS), the reward
is the number of blocks resting in the station their rule names, and
``is_success`` is true once every block with a rule is in its station.
Two cameras are rendered: ``front`` and ``side``. Set SO100_CAMERAS (camera_placement.py) to put them
somewhere else; the backend then needs perception/calibrate.py.
"""

from functools import partial
import os
import sys

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

# EnvHub imports env.py by file path, which does not automatically add the
# local environment folder to sys.path. Add it so this adapter can reuse the
# existing pick_place.py task module and its relative Menagerie assets.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pick_place import block_names, build_model, reset as reset_scene
import task_config as tc


FPS = 25
IMAGE_HEIGHT = 480
IMAGE_WIDTH = 640
CAMERAS = ("front", "side")


def cameras():
    """front and side, plus the gripper camera "wrist" when SO100_WRIST_CAMERA=1 (opt-in, for SmolVLA)."""
    return CAMERAS + (("wrist",) if os.environ.get("SO100_WRIST_CAMERA", "") not in ("", "0") else ())
N_OBJECTS = 5
ARM_JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll")
STATE_NAMES = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)


def sim_settings(task: str, **make_env_kwargs) -> dict:
    """Describe the simulated arm using the real SO follower feature contract."""
    del task
    height = int(make_env_kwargs.get("image_height", IMAGE_HEIGHT))
    width = int(make_env_kwargs.get("image_width", IMAGE_WIDTH))
    return {
        "fps": FPS,
        "control_mode": "position",
        "semantics": "so100-degrees-gripper-percent-v1",
        "state_names": STATE_NAMES,
        "action_names": STATE_NAMES,
        "robot_type": "so_follower",
        "features": {
            **{f"observation.images.{cam}": (height, width, 3) for cam in cameras()},
            "observation.state": (6,),
            "observation.environment_state": (N_OBJECTS * tc.OBJ_STRIDE,),
            "action": (6,),
        },
    }


class SOArm100Env(gym.Env):
    """Joint-position controlled SO-ARM100 with an RGB front camera."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": FPS}

    def __init__(self, episode_length: int = 3000, image_height: int = IMAGE_HEIGHT,
                 image_width: int = IMAGE_WIDTH, render: bool = True):
        super().__init__()
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.render_images = bool(render)
        self._max_episode_steps = int(episode_length)
        self.task = "so_arm100_sort"
        self.task_description = "Sort the coloured blocks into their stations."

        stations = {n: (xy, tc.STATION_RGBA[n]) for n, xy in tc.STATIONS.items()}
        self.cameras = cameras()
        self.model = build_model(n_blocks=N_OBJECTS, stations=stations, show_place_zone=False,
                                 wrist_camera="wrist" in self.cameras)
        # opt-in: SO100_CAMERAS=random | random:<seed> | cams.json moves the cameras (see camera_placement.py)
        from camera_placement import apply_from_env
        apply_from_env(self.model)
        self._blocks = block_names(self.model)
        self._block_types = ["red"] * len(self._blocks)
        # 25 Hz control is an integer 20 MuJoCo steps at this scene's 2 ms step.
        self.model.opt.timestep = 1.0 / (FPS * 20)
        self.data = mujoco.MjData(self.model)
        self._renderers = {}
        self._steps = 0
        self._rng = np.random.default_rng()
        self._joint_ranges_deg = np.array(
            [np.rad2deg(self.model.jnt_range[self.model.joint(name).id]) for name in ARM_JOINTS],
            dtype=np.float32,
        )
        low = np.concatenate([self._joint_ranges_deg[:, 0], [0.0]]).astype(np.float32)
        high = np.concatenate([self._joint_ranges_deg[:, 1], [100.0]]).astype(np.float32)
        self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.observation_space = spaces.Dict(
            {
                "pixels": spaces.Dict(
                    {
                        cam: spaces.Box(
                            0, 255, (self.image_height, self.image_width, 3), dtype=np.uint8
                        )
                        for cam in self.cameras
                    }
                ),
                "agent_pos": spaces.Box(low=low, high=high, dtype=np.float32),
                "environment_state": spaces.Box(
                    -np.inf, np.inf, (N_OBJECTS * tc.OBJ_STRIDE,), dtype=np.float32
                ),
            }
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._rng = self.np_random
        self._assign_types()
        self._assign_sizes()
        reset_scene(self.model, self.data, self._rng)
        self._steps = 0
        return self._observation(), {"is_success": False}

    def _assign_sizes(self):
        """Random length x width x height per block, the same range as the training data
        (generate_dataset.py). SO100_FIXED_BLOCKS=1 keeps the old 2.5 cm cubes."""
        fixed = os.environ.get("SO100_FIXED_BLOCKS", "0") not in ("", "0")
        for name in self._blocks:
            gid = self.model.geom(f"{name}_geom").id
            if fixed:
                half = np.full(3, 0.0125)
            else:
                half = self._rng.uniform([0.020, 0.020, 0.016], [0.030, 0.030, 0.025]) / 2
            self.model.geom_size[gid, :3] = half
            self.model.geom_rbound[gid] = float(np.linalg.norm(half))
            if hasattr(self.model, "geom_aabb"):
                self.model.geom_aabb[gid] = [0.0, 0.0, 0.0, *half]

    def _assign_types(self):
        """Give each block a random type (at most MAX_PER_TYPE of each) and colour it."""
        pool = [t for t in tc.OBJECT_TYPES for _ in range(tc.MAX_PER_TYPE)]
        self._block_types = [str(t) for t in self._rng.permutation(pool)[: len(self._blocks)]]
        for name, kind in zip(self._blocks, self._block_types):
            self.model.geom_rgba[self.model.geom(f"{name}_geom").id] = tc.TYPE_RGBA[kind]

    def objects(self):
        """Ground-truth object list: (name, type, centre xyz, yaw, half sizes)."""
        out = []
        for name, kind in zip(self._blocks, self._block_types):
            body = self.model.body(name).id
            R = self.data.xmat[body].reshape(3, 3)
            half = self.model.geom_size[self.model.geom(f"{name}_geom").id].copy()
            out.append((name, kind, self.data.xpos[body].copy(), float(np.arctan2(R[1, 0], R[0, 0])), half))
        return out

    def _environment_state(self):
        state = np.zeros((N_OBJECTS, tc.OBJ_STRIDE), dtype=np.float32)
        state[:, 0] = -1
        for i, (_, kind, pos, yaw, half) in enumerate(self.objects()):
            state[i] = [tc.OBJECT_TYPES.index(kind), *pos, yaw, *half]
        return state.reshape(-1)

    def _sorted_count(self):
        """Blocks with a rule that rest (low, slow) inside their target station; and how many have a rule."""
        done = total = 0
        for name, kind, pos, _, half in self.objects():
            target = tc.RULES.get(kind)
            if target is None:
                continue
            total += 1
            body = self.model.body(name).id
            jid = self.model.joint(f"{name}_free").id
            speed = np.linalg.norm(self.data.qvel[self.model.jnt_dofadr[jid]:self.model.jnt_dofadr[jid] + 3])
            resting = pos[2] < 2 * half[2] * tc.MAX_PER_TYPE + 0.01 and speed < 0.02
            done += int(resting and tc.station_of(pos[:2]) == target)
        return done, total

    def step(self, action):
        command = np.asarray(action, dtype=np.float32).reshape(6)
        command = np.clip(command, self.action_space.low, self.action_space.high)

        # The model's first five actuators are arm joints in radians. The sixth
        # component follows the SO follower 0=open, 100=closed convention.
        self.data.ctrl[:5] = np.deg2rad(command[:5])
        jaw_open = 0.45
        jaw_closed = -0.15
        gripper_fraction = command[5] / 100.0
        self.data.ctrl[5] = jaw_open + gripper_fraction * (jaw_closed - jaw_open)
        for _ in range(20):
            mujoco.mj_step(self.model, self.data)

        self._steps += 1
        obs = self._observation()
        # Episodes end on the configured horizon only, so a controller can still
        # move the arm home after the last block; success is reported in info.
        sorted_blocks, total = self._sorted_count()
        terminated = False
        truncated = self._steps >= self._max_episode_steps
        info = {
            "is_success": total > 0 and sorted_blocks == total,
            "metrics": {"simulation_time": float(self.data.time), "sorted_blocks": float(sorted_blocks)},
        }
        return obs, float(sorted_blocks), terminated, truncated, info

    def _state(self):
        joints = np.rad2deg(self.data.qpos[:5]).astype(np.float32)
        jaw_open, jaw_closed = 0.45, -0.15
        jaw = float(self.data.qpos[5])
        gripper = 100.0 * (jaw_open - jaw) / (jaw_open - jaw_closed)
        return np.clip(
            np.concatenate([joints, [gripper]]), self.action_space.low, self.action_space.high
        ).astype(np.float32)

    def _observation(self):
        pixels = {}
        for cam in self.cameras:
            if self.render_images:
                if cam not in self._renderers:
                    self._renderers[cam] = mujoco.Renderer(
                        self.model, height=self.image_height, width=self.image_width
                    )
                self._renderers[cam].update_scene(self.data, camera=cam)
                pixels[cam] = self._renderers[cam].render()
            else:
                pixels[cam] = np.zeros((self.image_height, self.image_width, 3), dtype=np.uint8)
        return {
            "pixels": pixels,
            "agent_pos": self._state(),
            "environment_state": self._environment_state(),
        }

    def close(self):
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers = {}

def make_env(n_envs: int = 1, use_async_envs: bool = False, **kwargs):
    """EnvHub factory. LeRobot uses one instance when driving a sim robot.

    SO100_EPISODE_LENGTH (environment variable) overrides the 3000-step episode limit; the README's simulation command sets it
    very high so an interactive session never runs out of steps."""
    if "episode_length" not in kwargs and os.environ.get("SO100_EPISODE_LENGTH"):
        kwargs["episode_length"] = int(os.environ["SO100_EPISODE_LENGTH"])
    factory = partial(SOArm100Env, **kwargs)
    vector_cls = gym.vector.AsyncVectorEnv if use_async_envs else gym.vector.SyncVectorEnv
    return {"so_arm100": {0: vector_cls([factory] * n_envs)}}
