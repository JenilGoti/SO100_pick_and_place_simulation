"""Part 3 of 3: our backend. It sees, understands and decides; the LeRobot side moves the arm.

    live camera frames (from robot_server.py)  ->  YOLO26-seg masks  ->  two-view 3D positions
    ->  stable IDs (B1, P1 ...)  ->  your command (typed, LLM sentence or voice)  ->  pick/place goals
    ->  robot_server.py (LeRobot) does the motion, while the live view keeps updating

It is perception/pick_place_vision.py with --robot-url set, so every option of that script works here
(--voice, --model, --no-llm, --yes, --view, --video, --mic, --whisper ...).

Run (after the simulation server and robot_server.py, see README):
    .venv/bin/python perception/backend.py
    .venv/bin/python perception/backend.py --voice
Defaults: --robot-url http://127.0.0.1:8765 (or $ROBOT_URL), --weights $WEIGHTS or runs/seg/randcam-5/weights/best.pt
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)


def _has(flag):
    return any(a == flag or a.startswith(flag + "=") for a in sys.argv[1:])


if __name__ == "__main__":
    if "-h" not in sys.argv and "--help" not in sys.argv:
        if not _has("--robot-url"):
            sys.argv[1:1] = ["--robot-url", os.environ.get("ROBOT_URL", "http://127.0.0.1:8765")]
        if not _has("--weights"):
            w = os.environ.get("WEIGHTS") or os.path.join(ROOT, "runs", "seg", "randcam-5", "weights", "best.pt")
            if not os.path.exists(w):
                sys.exit(f"model weights not found: {w}\nPass --weights path/to/best.pt or export WEIGHTS=...")
            sys.argv[1:1] = ["--weights", w]
    from pick_place_vision import main
    main()
