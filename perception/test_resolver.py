"""Unit tests for scene.py + resolver.py (no LLM, no simulator).

    .venv/bin/python perception/test_resolver.py
"""

import os
import sys
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from command_schema import Command, PickTarget, PlaceTarget, Step  # noqa: E402
from resolver import apply_answer, resolve                         # noqa: E402
from scene import build_scene                                      # noqa: E402

H = np.array([0.0125] * 3)


def blk(i, colour, x, y, z=0.0125):
    return NS(label=f"B{i}", kind=colour, position=np.array([x, y, z]), half_size=H, yaw=0.0)


def plate(i, colour, x, y):
    return NS(id=i, color=colour, position=np.array([x, y, 0.001]))


PLATES = [plate(1, "red", 0.061, -0.201), plate(2, "blue", 0.131, -0.201), plate(3, "yellow", 0.131, -0.136)]
SCENE_A = build_scene([blk(1, "blue", -0.104, -0.247), blk(2, "yellow", -0.166, -0.152), blk(3, "red", -0.111, -0.133),
                       blk(4, "red", -0.071, -0.201), blk(5, "yellow", -0.133, -0.199)], PLATES)
# B2 sits on plate P1, B6 is stacked on B2, two near-level reds (tie)
SCENE_B = build_scene([blk(1, "red", -0.10, -0.20), blk(7, "red", -0.095, -0.15),
                       blk(2, "blue", 0.060, -0.200), blk(6, "yellow", 0.061, -0.2005, 0.0375)], PLATES)


def cmd(pick, place, **kw):
    return Command(steps=[Step(action="pick_place", pick=PickTarget(**pick), place=PlaceTarget(**place))], **kw)


CASES = [
    # (scene, command, expected (block, target) list | "ask" | "error", last_block)
    (SCENE_A, cmd({"color": "red", "select": "rightmost"}, {"select": "nth_from_left", "nth": 3}), [("B4", "P3")], None),
    (SCENE_A, cmd({"color": "red", "select": "leftmost"}, {"id": "P2"}), [("B3", "P2")], None),
    (SCENE_A, cmd({"id": "B2"}, {"id": "1"}), [("B2", "P1")], None),
    (SCENE_A, cmd({"color": "blue"}, {"color": "yellow"}), [("B1", "P3")], None),
    (SCENE_A, cmd({"color": "yellow", "select": "nth_from_left", "nth": 2}, {"select": "nth_from_right", "nth": 1}),
     [("B5", "P3")], None),
    (SCENE_A, cmd({"color": "red"}, {"id": "P1"}), "ask", None),                         # two reds, no selector
    (SCENE_A, cmd({"color": "green"}, {"id": "P1"}), "error", None),                    # none visible
    (SCENE_A, cmd({"color": "red", "select": "rightmost"}, {"select": "nth_from_left", "nth": 5}), "error", None),
    (SCENE_A, cmd({"color": "red", "select": "closest_to_robot"}, {"id": "P1"}), [("B3", "P1")], None),
    (SCENE_A, cmd({"color": "yellow", "select": "frontmost"}, {"id": "P1"}), [("B5", "P1")], None),
    (SCENE_A, cmd({"color": "red", "select": "all"}, {"id": "P2"}), [("B3", "P2"), ("B4", "P2")], None),
    (SCENE_A, cmd({"id": "it"}, {"id": "P2"}), [("B5", "P2")], "B5"),
    (SCENE_A, cmd({"id": "it"}, {"id": "P2"}), "ask", None),
    (SCENE_A, cmd({"id": "B9"}, {"id": "P2"}), "error", None),
    (SCENE_A, cmd({"color": "blue"}, {"kind": "block", "color": "yellow", "select": "leftmost"}), [("B1", "B2")], None),
    (SCENE_A, Command(steps=[], clarify="Where to?"), "ask", None),
    (SCENE_B, cmd({"color": "red", "select": "rightmost"}, {"id": "P2"}), "ask", None),  # 0.5 cm apart: tie
    (SCENE_B, cmd({"color": "red", "select": "frontmost"}, {"id": "P1"}), "error", None),  # P1 already has 2
    (SCENE_B, cmd({"on": "P1"}, {"id": "P3"}), [("B6", "P3")], None),                   # top of the stack only
    (SCENE_B, cmd({"color": "red", "select": "frontmost"}, {"kind": "block", "id": "B2"}), "error", None),  # B2 covered
]


def check_scene():
    b = {r["id"]: r for r in SCENE_B["blocks"]}
    assert b["B2"]["on"] == "P1" and b["B6"]["on"] == "B2" and b["B6"]["plate"] == "P1", b
    assert SCENE_B["plates"][0]["holds"] == ["B2", "B6"], SCENE_B["plates"][0]
    a = {r["id"]: r for r in SCENE_A["blocks"]}
    assert a["B4"]["rank_left_to_right_in_color"] == 2 and a["B2"]["rank_left_to_right"] == 1
    assert [p["rank_left_to_right"] for p in SCENE_A["plates"]] == [1, 2, 3]


def main():
    check_scene()
    failed = 0
    for i, (scene, c, want, last) in enumerate(CASES):
        r = resolve(c, scene, last_block=last)
        got = "ask" if r.question else "error" if r.error else [(m.block_id, m.target_id) for m in r.moves]
        ok = got == want
        failed += not ok
        detail = r.question or r.error or "; ".join(m.text for m in r.moves)
        print(f"{'ok  ' if ok else 'FAIL'} {i:2d}  want {want}  got {got}   {detail}")
    # answers to "which one?" questions (the bug from the first live test)
    base = cmd({"color": "yellow"}, {"color": "red"})
    q = resolve(base, SCENE_A)
    assert q.question and q.ask_about == "pick", q
    for answer, want in [("front one", "B5"), ("B2", "B2"), ("2", "B2"), ("the left one", "B2"), ("right", "B5"),
                         ("any", "B2"), ("second from the left", "B5"), ("the back one", "B2"), ("nearest", "B2")]:
        new = apply_answer(base, q, answer)
        r = resolve(new, SCENE_A) if new else None
        got = r.moves[0].block_id if r and r.moves else None
        ok = got == want
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} answer '{answer}': want {want} got {got}")
    assert apply_answer(base, q, "hmm not sure") is None
    pq = resolve(cmd({"id": "B1"}, {}), SCENE_A)                      # plate not specified -> 3 plates
    assert pq.question and pq.ask_about == "place", pq
    r = resolve(apply_answer(cmd({"id": "B1"}, {}), pq, "third"), SCENE_A)
    print(("ok  " if r.moves and r.moves[0].target_id == "P3" else "FAIL") + " plate answer 'third' -> P3")
    failed += not (r.moves and r.moves[0].target_id == "P3")
    total = len(CASES) + 10
    print(f"\n{total - failed}/{total} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
