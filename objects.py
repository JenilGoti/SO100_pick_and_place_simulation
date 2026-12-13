"""Where the sorter gets its object list from.

The sorter only talks to an ``ObjectSource``. Step 1 uses ``SimStateSource``,
which reads the simulator's ground truth that env.py publishes as
``observation.environment_state``. Step 2 adds a camera-based source (two views,
triangulated) with the same ``detect()`` method, and the sorter does not change.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

import task_config as tc


@dataclass
class DetectedObject:
    """One object as the robot sees it, in the robot base frame (metres, radians)."""

    kind: str                 # object type, e.g. "red" (a key of task_config.RULES)
    position: np.ndarray      # centre (x, y, z)
    yaw: float                # rotation about the vertical axis
    half_size: np.ndarray     # half dimensions (x, y, z)
    label: str = ""           # optional id, for logs only; perception may not provide one


class ObjectSource(Protocol):
    def detect(self, robot) -> list[DetectedObject]:
        """Return the objects currently on the table (or in the gripper)."""
        ...


class SimStateSource:
    """Ground truth from the simulation, read from LeRobot's sim robot.

    LeRobot's ``SimRobot.get_observation()`` only returns joints and camera images,
    so the object state is read from the robot's latest step result, which keeps
    every observation the env published (locally or through lerobot-env-server).
    """

    key = "observation.environment_state"

    def detect(self, robot) -> list[DetectedObject]:
        obs = robot.latest.obs
        if self.key not in obs:
            raise RuntimeError(
                f"The env publishes no {self.key}; use the sorting env.py from this project."
            )
        rows = np.asarray(obs[self.key][0], dtype=float).reshape(-1, tc.OBJ_STRIDE)
        objects = []
        for i, row in enumerate(rows):
            type_id = int(round(row[0]))
            if type_id < 0:
                continue
            objects.append(
                DetectedObject(
                    kind=tc.OBJECT_TYPES[type_id],
                    position=row[1:4].copy(),
                    yaw=float(row[4]),
                    half_size=row[5:8].copy(),
                    label=f"{tc.OBJECT_TYPES[type_id]}#{i}",
                )
            )
        return objects
