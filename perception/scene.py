"""Turn the tracked blocks and plates into the compact scene description the LLM reads.

All geometry happens here, in code: relations (what sits on what), left-to-right and
front-to-back ranks, distance to the robot. The LLM only ever reads these facts; it
never has to compare coordinates itself.

Directions are as seen from the front camera:
    left = -x, right = +x, front (towards the camera) = -y, back = +y
"""

import numpy as np

PLATE_HALF = 0.032          # station pads are 6.4 cm squares
STACK_DZ = (0.012, 0.045)   # a block counts as "on" another if it is this much higher and above it
LIFTED_Z = 0.035            # a block centre this high is off the table (in the gripper)

VIEW = ("as seen from the front camera: left = -x, right = +x, "
        "front (towards the camera) = -y, back (away from the camera) = +y; distances in cm")


COLUMN_TOL = 0.015          # objects closer than this in x are one column (front first)


def lr_key(pos):
    """Single-object version of lr_order (x in whole cm, then front first). Prefer lr_order:
    whole-cm rounding splits a column when the estimate is a few mm off (12.4 vs 12.9 cm)."""
    return (round(float(pos[0]) * 100), float(pos[1]))


def lr_order(items, pos=lambda it: it, tol=COLUMN_TOL):
    """Left-to-right order of plates (IDs, ranks, 'nth plate'; blocks keep lr_key): by x, and plates whose x
    is within tol of a column's leftmost object form one column, front (towards the camera) first.
    Robust to small position errors, unlike rounding x to whole cm."""
    items = sorted(items, key=lambda it: float(pos(it)[0]))
    out, col = [], []
    for it in items:
        if col and float(pos(it)[0]) - float(pos(col[0])[0]) > tol:
            out += sorted(col, key=lambda c: float(pos(c)[1]))
            col = []
        col.append(it)
    return out + sorted(col, key=lambda c: float(pos(c)[1]))


def _rank(values):
    """1-based rank of each value, smallest first."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), int)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks.tolist()


def build_scene(blocks, plates, gripper_state=None):
    """blocks: objects.DetectedObject list (label 'B<n>'); plates: vision_source.Plate list (id n).

    Returns a JSON-able dict."""
    b_rows = []
    for b in blocks:
        b_rows.append({"id": b.label, "color": b.kind,
                       "x_cm": round(float(b.position[0]) * 100, 1),
                       "y_cm": round(float(b.position[1]) * 100, 1),
                       "z_cm": round(float(b.position[2]) * 100, 1),
                       "_pos": np.asarray(b.position, float), "_half": np.asarray(b.half_size, float)})
    p_rows = [{"id": f"P{p.id}", "color": p.color,
               "x_cm": round(float(p.position[0]) * 100, 1), "y_cm": round(float(p.position[1]) * 100, 1),
               "_pos": np.asarray(p.position, float)} for p in plates]

    # relations
    for r in b_rows:
        x, y, z = r["_pos"]
        r["on"] = "table"
        below = [o for o in b_rows if o is not r and np.hypot(*(o["_pos"][:2] - r["_pos"][:2])) < 0.02
                 and STACK_DZ[0] < z - o["_pos"][2] < STACK_DZ[1]]
        if below:
            r["on"] = min(below, key=lambda o: abs(z - o["_pos"][2]))["id"]
            continue
        if z > LIFTED_Z:                 # high up with nothing below it: in the gripper
            r["on"] = "gripper"
            continue
        for p in p_rows:
            if abs(x - p["_pos"][0]) < PLATE_HALF and abs(y - p["_pos"][1]) < PLATE_HALF:
                r["on"] = p["id"]
                break
    for r in b_rows:                     # a stacked block is also on its base's plate
        base, seen = r, set()
        while base["on"].startswith("B") and base["on"] not in seen:
            seen.add(base["on"])
            base = next((o for o in b_rows if o["id"] == base["on"]), base)
            if base is r:
                break
        r["plate"] = base["on"] if base["on"].startswith("P") else None
    for r in b_rows:
        r["has_on_top"] = [o["id"] for o in b_rows if o["on"] == r["id"]]
    for p in p_rows:
        p["holds"] = [r["id"] for r in b_rows if r["plate"] == p["id"]]

    # ranks (computed here so the LLM never sorts numbers)
    if b_rows:
        xs = [r["_pos"][0] for r in b_rows]
        ys = [r["_pos"][1] for r in b_rows]
        for r, k1, k2 in zip(b_rows, _rank(xs), _rank(ys)):
            r["rank_left_to_right"], r["rank_front_to_back"] = k1, k2
        for colour in {r["color"] for r in b_rows}:
            same = [r for r in b_rows if r["color"] == colour]
            for r, k in zip(same, _rank([r["_pos"][0] for r in same])):
                r["rank_left_to_right_in_color"] = k
                r["count_of_color"] = len(same)
        for r in b_rows:
            r["dist_to_robot_cm"] = round(float(np.hypot(*r["_pos"][:2])) * 100, 1)
    if p_rows:
        order = lr_order(range(len(p_rows)), lambda i: p_rows[i]["_pos"])
        for k, i in enumerate(order, 1):
            p_rows[i]["rank_left_to_right"] = k

    holding = [r["id"] for r in b_rows if r["on"] == "gripper"]
    if gripper_state is None:
        gripper = f"holding {holding[0]}" if holding else "empty"
    else:
        gripper = (f"holding {holding[0]}" if holding else "holding") if gripper_state == "holding" else "empty"
    return {"view": VIEW, "gripper": gripper, "blocks": b_rows, "plates": p_rows}


def public(scene):
    """The scene without internal fields, for the LLM prompt."""
    def clean(rows):
        return [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    return {"view": scene["view"], "gripper": scene["gripper"],
            "blocks": clean(scene["blocks"]), "plates": clean(scene["plates"])}
