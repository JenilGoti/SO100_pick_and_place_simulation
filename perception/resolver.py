"""Deterministic resolution: Command (what was asked) + scene (what is there) -> concrete moves.

The LLM says e.g. {pick: red, rightmost} -> {plate, nth_from_left 3}; this file decides
which block and which plate that is, using the vision positions. Ambiguity (two
candidates, near-ties) produces a question instead of a guess.
"""

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from command_schema import Command
from scene import lr_key, lr_order

TIE_M = 0.01            # candidates closer than 1 cm in the sorted direction are a tie
MAX_STACK = 2           # same limit as the sorter (task_config.MAX_PER_TYPE)


@dataclass
class Move:
    block_id: str
    target_kind: str            # "plate" or "block"
    target_id: str
    target_xy: np.ndarray
    text: str                   # human-readable interpretation


@dataclass
class Resolution:
    moves: List[Move] = field(default_factory=list)
    other: List[str] = field(default_factory=list)       # "home", "list"
    question: Optional[str] = None                       # ask the user
    error: Optional[str] = None                          # cannot do it
    ask_about: Optional[str] = None                      # "pick" or "place": which part the question is about
    step_index: int = 0                                  # which step the question is about

    @property
    def ok(self):
        return self.question is None and self.error is None


def _describe(r):
    return f"{r['id']} ({r['color']}, x {r['x_cm']:+.1f} y {r['y_cm']:+.1f} cm)"


def _norm_id(s, prefix):
    if s is None:
        return None
    s = str(s).strip().upper().replace(" ", "")
    if s.isdigit():
        s = prefix + s
    return s


def _select(cands, select, nth, kind_word):
    """Apply a selector to candidate rows. Returns (rows, question_or_error)."""
    if select in (None, "any"):
        if len(cands) == 1:
            return cands, None
        return None, ("ask", f"There are {len(cands)} matching {kind_word}s: "
                             + ", ".join(_describe(c) for c in sorted(cands, key=lambda c: c['_pos'][0]))
                             + ". Which one?")
    if select == "all":
        return sorted(cands, key=lambda c: c["_pos"][0]), None
    key = {"leftmost": lambda c: c["_pos"][0], "rightmost": lambda c: -c["_pos"][0],
           "frontmost": lambda c: c["_pos"][1], "backmost": lambda c: -c["_pos"][1],
           "closest_to_robot": lambda c: np.hypot(*c["_pos"][:2]),
           "farthest_from_robot": lambda c: -np.hypot(*c["_pos"][:2]),
           "nth_from_left": lambda c: lr_key(c["_pos"]),
           "nth_from_right": lambda c: lr_key(c["_pos"])}[select]
    if select in ("nth_from_left", "nth_from_right") and kind_word == "plate":
        # plates: x within 1.5 cm is one column, so a few mm of vision error cannot reorder them
        ordered = lr_order(cands, lambda c: c["_pos"])
        if select == "nth_from_right":
            ordered = ordered[::-1]
    elif select == "nth_from_right":         # exact reverse of the left-to-right order
        ordered = sorted(cands, key=lambda c: lr_key(c["_pos"]))[::-1]
    else:
        ordered = sorted(cands, key=key)
    if select.startswith("nth"):
        n = nth or 1
        if n < 1 or n > len(ordered):
            return None, ("error", f"There are only {len(ordered)} matching {kind_word}s, so there is no number {n}.")
        pick = ordered[n - 1]
        axis_val = lambda c: c["_pos"][0]                  # noqa: E731
    else:
        n, pick = 1, ordered[0]
        axis_val = lambda c: float(np.atleast_1d(key(c))[0])  # noqa: E731
    if kind_word == "block":                                  # plates are fixed pads; ties only matter for blocks
        rivals = [c for c in ordered if c is not pick and abs(axis_val(c) - axis_val(pick)) < TIE_M]
        if rivals:
            return None, ("ask", f"{_describe(pick)} and " + ", ".join(_describe(c) for c in rivals)
                                 + f" are almost level for '{select.replace('_', ' ')}'. Which one?")
    return [pick], None


def resolve(cmd: Command, scene, last_block: Optional[str] = None) -> Resolution:
    blocks, plates = scene["blocks"], scene["plates"]
    res = Resolution()
    if cmd.clarify and not cmd.steps:
        res.question = cmd.clarify
        return res
    for si, step in enumerate(cmd.steps):
        if step.action in ("home", "list"):
            res.other.append(step.action)
            continue
        if step.action != "pick_place":
            continue
        if step.pick is None or step.place is None:
            res.question = "What should I pick, and where should it go?"
            return res

        # ---- which block(s)
        p = step.pick
        pid = _norm_id(p.id, "B")
        if pid in ("IT", "THAT", "THATONE"):
            if not last_block:
                res.question = "Which block do you mean by 'it'?"
                res.ask_about, res.step_index = "pick", si
                return res
            pid = last_block
        if pid:
            cands = [b for b in blocks if b["id"] == pid]
            if not cands:
                res.error = f"I don't see block {pid}. Visible: " + ", ".join(_describe(b) for b in blocks)
                return res
        else:
            cands = list(blocks)
            if p.color:
                cands = [b for b in cands if b["color"] == p.color.lower()]
            if p.on:
                on = _norm_id(p.on, "P")
                cands = [b for b in cands if b["on"].upper() == on or (b.get("plate") or "").upper() == on]
            cands = [b for b in cands if not b["has_on_top"] and b["on"] != "gripper"] or cands
            if not cands:
                what = " ".join(x for x in [p.color, "block"] if x)
                if p.on:
                    what += f" on {p.on}"
                res.error = (f"I don't see a {what}. Visible: " + (", ".join(_describe(b) for b in blocks) or "nothing"))
                return res
        chosen, problem = _select(cands, p.select if not pid else "any", p.nth, "block")
        if problem:
            res.question, res.error = (problem[1], None) if problem[0] == "ask" else (None, problem[1])
            res.ask_about, res.step_index = "pick", si
            return res

        # ---- where
        t = step.place
        if t.kind == "plate":
            tid = _norm_id(t.id, "P")
            pool = plates
            if tid:
                pool = [q for q in plates if q["id"] == tid]
                if not pool:
                    res.error = f"I don't see plate {tid}. Visible: " + ", ".join(_describe(q) for q in plates)
                    return res
            elif t.color:
                pool = [q for q in plates if (q["color"] or "") == t.color.lower()]
            if not pool:
                res.error = ("I don't see that plate. Visible: " + (", ".join(_describe(q) for q in plates) or "no plates"))
                return res
            targets, problem = _select(pool, t.select if not tid else "any", t.nth, "plate")
        else:
            tid = _norm_id(t.id, "B")
            pool = [b for b in blocks if b["id"] == tid] if tid else \
                [b for b in blocks if not t.color or b["color"] == t.color.lower()]
            pool = [b for b in pool if b["id"] not in {c["id"] for c in chosen}]
            if not pool:
                res.error = "I don't see a block to stack on that matches."
                return res
            targets, problem = _select(pool, t.select if not tid else "any", t.nth, "block")
        if problem:
            res.question, res.error = (problem[1], None) if problem[0] == "ask" else (None, problem[1])
            res.ask_about, res.step_index = "place", si
            return res
        target = targets[0]

        # ---- checks
        def depth(r):                      # how many blocks tall the stack is up to and including r
            d, cur, seen = 1, r, set()
            while cur["on"].startswith("B") and cur["on"] not in seen:
                seen.add(cur["on"])
                cur = next((o for o in blocks if o["id"] == cur["on"]), None)
                if cur is None:
                    break
                d += 1
            return d
        pending = len([m for m in res.moves if m.target_id == target["id"]])
        for b in chosen:
            if t.kind == "plate":
                if b["on"] == target["id"]:
                    res.error = f"{b['id']} is already on {target['id']}."
                    return res
                height = len([h for h in target["holds"] if h != b["id"]]) + pending
            else:
                if target["has_on_top"]:
                    res.error = f"{target['id']} already has {', '.join(target['has_on_top'])} on top."
                    return res
                height = depth(target) + pending
            if height >= MAX_STACK:
                res.error = (f"{target['id']} already has a stack of {height}; "
                             f"the limit is {MAX_STACK} blocks.")
                return res
            pending += 1
            where = f"plate {target['id']} ({target['color']}, {target.get('rank_left_to_right', '?')}. from left)" \
                if t.kind == "plate" else f"block {target['id']} ({target['color']})"
            how = (p.select if not pid and p.select not in ("any", None) else "")
            if how.startswith("nth"):
                how = f"{p.nth or 1}. {how.split('_', 1)[1].replace('_', ' ')}"
            res.moves.append(Move(b["id"], t.kind, target["id"], np.asarray(target["_pos"][:2], float),
                                  f"pick {b['id']} ({b['color']}{', ' + how.replace('_', ' ') if how else ''}) "
                                  f"and place it on {where}"))
    if not res.moves and not res.other and res.ok:
        res.question = cmd.clarify or "I didn't find a pick-and-place request in that. What should I do?"
    return res


# ----------------------------------------------------------------------------- answers to questions

_ORD = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4,
        "fifth": 5, "5th": 5, "last": 1}


def apply_answer(cmd: Command, res: Resolution, answer: str):
    """Fold a short answer ("front one", "B1", "the left", "second from right", "any")
    into the part of `cmd` the question was about. Returns the new Command, or None if
    the answer isn't understood (then the caller can ask the LLM)."""
    import re
    if res.ask_about not in ("pick", "place") or not cmd.steps:
        return None
    new = cmd.model_copy(deep=True)
    step = new.steps[min(res.step_index, len(new.steps) - 1)]
    part = step.pick if res.ask_about == "pick" else step.place
    if part is None:
        return None
    a = answer.lower().strip()
    m = re.search(r"\b([bp])?\s*(\d+)\b", a)
    if m and "from" not in a:
        prefix = "B" if res.ask_about == "pick" or getattr(part, "kind", "plate") == "block" else "P"
        part.id, part.select, part.nth = f"{prefix}{m.group(2)}", "any", None
        if res.ask_about == "pick":
            part.color, part.on = None, None
        return new
    nth = next((n for w, n in _ORD.items() if re.search(rf"\b{w}\b", a)), None)
    if nth is not None or re.search(r"\b(\d+)(st|nd|rd|th)\b", a):
        if nth is None:
            nth = int(re.search(r"\b(\d+)(st|nd|rd|th)\b", a).group(1))
        from_right = "right" in a or "last" in a
        part.select, part.nth = ("nth_from_right" if from_right else "nth_from_left"), nth
        return new
    for words, sel in ((("left",), "leftmost"), (("right",), "rightmost"),
                       (("front", "nearer the camera", "closer to the camera"), "frontmost"),
                       (("back", "rear", "behind"), "backmost"),
                       (("closest", "nearest", "close", "near"), "closest_to_robot"),
                       (("farthest", "furthest", "far"), "farthest_from_robot"),
                       (("any", "either", "whichever", "whatever", "doesn't matter", "dont care", "don't care"),
                        "leftmost")):
        if any(re.search(rf"\b{re.escape(w)}", a) for w in words):
            part.select, part.nth = sel, None
            return new
    if res.ask_about == "pick" and a in {"red", "blue", "yellow", "green", "orange", "purple", "cyan", "pink"}:
        part.color = a
        return new
    return None
