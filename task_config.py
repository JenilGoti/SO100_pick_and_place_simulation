"""Shared definitions for the SO-ARM100 sorting task (scene, rules, state layout).

The environment, the object sources and the sorter all import this file, so a
change here (a new colour, a moved station, a different rule) applies everywhere.
"""

import os

import numpy as np

# Object types the scene can spawn, with their display colours (RGBA).
OBJECT_TYPES = ("red", "blue", "yellow")
TYPE_RGBA = {
    "red": (0.9, 0.2, 0.2, 1.0),
    "blue": (0.2, 0.5, 0.95, 1.0),
    "yellow": (0.95, 0.8, 0.1, 1.0),
}
# At most this many blocks of one type per layout, so each station holds a short stack.
MAX_PER_TYPE = 2

# Named stations on the right side of the table: station centre (x, y) in metres, robot base frame.
STATIONS = {
    "A": (0.06, -0.20),
    "B": (0.13, -0.20),
    "C": (0.13, -0.135),
}
# Pad colours = the training data's plate colours (generate_dataset.PALETTE red / blue / yellow). The old pale
# pastel pads looked like the pale-pink pick zone, which the model learned as background, so it missed them.
STATION_RGBA = {
    "A": (0.90, 0.18, 0.18, 1.0),
    "B": (0.12, 0.35, 0.92, 1.0),
    "C": (0.96, 0.78, 0.08, 1.0),
}
# Opt-in: SO100_PASTEL_PLATES=1 brings back the old pale pads (the SmolVLA data and model were made with them).
if os.environ.get("SO100_PASTEL_PLATES", "") not in ("", "0"):
    STATION_RGBA = {"A": (0.95, 0.55, 0.55, 1.0), "B": (0.55, 0.7, 1.0, 1.0), "C": (1.0, 0.9, 0.5, 1.0)}
STATION_RADIUS = 0.02          # a block counts as "in" a station when its centre is this close (xy)

# Sorting rules: object type -> station name. Types without a rule are left where they are.
RULES = {"red": "A", "blue": "B", "yellow": "C"}

# observation.environment_state layout: one row per object, flattened.
# [type_id, x, y, z, yaw, half_x, half_y, half_z]; type_id is the index in OBJECT_TYPES, -1 = empty slot.
OBJ_FIELDS = ("type_id", "x", "y", "z", "yaw", "half_x", "half_y", "half_z")
OBJ_STRIDE = len(OBJ_FIELDS)


def station_of(xy):
    """Return the station whose pad contains point `xy`, or None."""
    for name, centre in STATIONS.items():
        if np.hypot(xy[0] - centre[0], xy[1] - centre[1]) <= STATION_RADIUS:
            return name
    return None
