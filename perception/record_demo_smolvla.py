"""Record a demo video of SmolVLA doing one command: voice -> Whisper -> SmolVLA -> LeRobot -> result.

Like record_demo.py (the vision + LLM pipeline), but the arm is driven end to end by the trained SmolVLA
policy: it gets the front and gripper cameras, the joint positions and the sentence, and sends a joint
action 25 times a second. The video shows both of SmolVLA's cameras with a caption bar for each stage, and
starts with the spoken command as sound.

Through the three-part workflow (terminal 1 needs the gripper camera, terminal 2 as usual):
    SO100_WRIST_CAMERA=1 SO100_PASTEL_PLATES=1 SO100_EPISODE_LENGTH=100000000 .venv/bin/lerobot-env-server --envhub="$PWD" --trust_remote_code=true
    .venv/bin/python .venv/bin/mjpython robot_server.py --endpoint tcp/127.0.0.1:7448 --seed 1 --viewer
    .venv/bin/python perception/record_demo_smolvla.py --robot-url http://127.0.0.1:8765 --seed 2024 \\
        --audio my_command.wav
Without servers (everything in this process):
    .venv/bin/python perception/record_demo_smolvla.py --seed 2024 --speak --text "put the red block on the first plate"

--speak turns --text into speech and feeds it to Whisper; --audio uses your own recording; with neither,
the text goes straight to SmolVLA. Use wording SmolVLA was trained on (colour, leftmost/rightmost, nearest,
first/second/third plate), not "block 3" / "plate 2".
"""

import argparse
import os
import sys
import tempfile
import time

import cv2
import numpy as np

# SmolVLA's data and model were made with the pale plate colours: keep them (SO100_PASTEL_PLATES=0 to override).
os.environ.setdefault("SO100_PASTEL_PLATES", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from record_demo import caption  # noqa: E402
import smolvla as sv  # noqa: E402

VIEW_H, VIEW_W = 360, 480


def views(obs):
    """front | gripper camera, side by side, each labelled."""
    pics = []
    for cam, name in (("front", "front camera (SmolVLA camera1)"), ("wrist", "gripper camera (SmolVLA camera2)")):
        img = cv2.resize(np.ascontiguousarray(obs[cam]), (VIEW_W, VIEW_H), interpolation=cv2.INTER_AREA)
        cv2.putText(img, name, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, name, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        pics.append(img)
    return np.concatenate(pics, axis=1)


def what_moved(rows0, rows1):
    """The block that moved most, and the plate (P1..P3, left to right) it ended on."""
    import task_config as tc
    from scene import lr_key
    order = [name for name, xy in sorted(tc.STATIONS.items(), key=lambda kv: lr_key(kv[1]))]
    moved = [(float(np.linalg.norm(rows1[s][1:3] - rows0[s][1:3])), s) for s in range(len(rows0)) if rows0[s][0] >= 0]
    if not moved or max(moved)[0] < 0.01:
        return None, None, None
    _, s = max(moved)
    colour = tc.OBJECT_TYPES[int(round(rows0[s][0]))]
    st = tc.station_of(rows1[s][1:3])
    plate = f"P{order.index(st) + 1}" if st in order and rows1[s][3] < 0.08 else None
    return s, colour, plate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", default="put the red block on the first plate")
    ap.add_argument("--speak", action="store_true", help="say the text with TTS and transcribe it with Whisper")
    ap.add_argument("--audio", default=None, help="your own recording (.wav) instead of --text/--speak")
    ap.add_argument("--seed", type=int, default=2024, help="layout")
    ap.add_argument("--robot-url", default=None, help="LeRobot robot server (three-part workflow)")
    ap.add_argument("--policy", default=sv.DEFAULT_POLICY, help="trained SmolVLA checkpoint folder")
    ap.add_argument("--device", default=None)
    ap.add_argument("--whisper", default="small")
    ap.add_argument("--max-seconds", type=float, default=30.0, help="simulated seconds before giving up")
    ap.add_argument("--cameras", default=None, help="camera places (default: the fixed cameras)")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "demo_smolvla.mp4"))
    ap.add_argument("--fps", type=int, default=10)
    a = ap.parse_args()

    from eval_voice import load_wav, pick_engine, speak, truth_rows, wer
    frames, cap = [], {"lines": ["SO-ARM100: simulation + LeRobot + SmolVLA (vision-language-action)"], "ok": None}

    def add(picture, seconds=0.0):
        frames.extend([caption(picture, cap["lines"], cap["ok"])] * max(1, int(round(seconds * a.fps))))

    stepper = sv.make_stepper(a)
    obs = stepper.reset(a.seed)
    rows0 = truth_rows(stepper.robot)
    mode = ("simulation server -> LeRobot robot server -> SmolVLA" if a.robot_url
            else "simulation + LeRobot + SmolVLA in one process")
    print(f"loading SmolVLA {a.policy} ...", flush=True)
    driver = sv.SmolVLADriver(a.policy, a.device)

    # 1. hear
    text, audio_path, audio_len = a.text, None, 0.0
    if a.audio or a.speak:
        from voice import Transcriber
        tr = Transcriber(a.whisper)
        audio_path = a.audio
        if audio_path is None:
            audio_path = os.path.join(tempfile.mkdtemp(), "command.wav")
            speak(a.text, audio_path, pick_engine("auto"))
        audio = load_wav(audio_path)
        audio_len = len(audio) / 16000
        cap["lines"] = ["1. Voice command", "   listening ..."]
        add(views(obs), audio_len + 0.6)
        text = tr(audio)
        cap["lines"] = [f"1. Voice: Whisper {a.whisper} ({tr.last_seconds:.1f} s)", f'   heard: "{text}"']
        if not a.audio:
            cap["lines"].append(f"   word error rate {wer(a.text, text) * 100:.0f} %")
        add(views(obs), 2.5)
        print(f"heard: {text!r}")
    # 2. what SmolVLA gets
    cap["lines"] = ["2. SmolVLA input: the sentence, two cameras, 6 joint positions",
                    f'   task: "{text}"', "   no object detector, no LLM, no inverse kinematics: one network"]
    add(views(obs), 3.0)
    # 3. drive
    every = max(1, round(sv.FPS / a.fps))

    def on_step(o, action):
        n = on_step.n = getattr(on_step, "n", 0) + 1
        if n % every == 0:
            cap["lines"] = ["3. SmolVLA drives the arm: robot.send_action() at 25 Hz", f'   "{text}"',
                            f"   step {n}  ({n / sv.FPS:.1f} s)   gripper {o['gripper.pos']:.0f} %   ({mode})"]
            add(views(o))
    steps, secs, why = sv.run_episode(driver, stepper, text, a.max_seconds, obs=obs, on_step=on_step)
    # 4. result
    obs = stepper.observe()
    rows1 = truth_rows(stepper.robot)
    slot, colour, plate = what_moved(rows0, rows1)
    if slot is None:
        result, ok = "no block was moved", False
    elif plate is None:
        result, ok = f"moved the {colour} block, but not onto a plate", False
    else:
        result, ok = f"the {colour} block is now on plate {plate} (left to right)", True
    cap["lines"] = ["4. Result (checked in the simulator)",
                    f"   {steps} actions, {steps / sv.FPS:.1f} s of motion, "
                    + ("back home by itself" if why == "home" else "stopped at the time limit"),
                    f"   {result}"]
    cap["ok"] = ok
    add(views(obs), 3.5)
    print(result)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    import imageio
    silent = a.out if audio_path is None else os.path.splitext(a.out)[0] + "_silent.mp4"
    imageio.mimsave(silent, frames, fps=a.fps, macro_block_size=1)
    if audio_path is not None:          # the spoken command as the sound track, starting at 0.4 s
        import subprocess
        import imageio_ffmpeg
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", silent, "-i", audio_path,
               "-filter_complex", "[1:a]adelay=400:all=1,apad[a]", "-map", "0:v", "-map", "[a]",
               "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", a.out]
        try:
            subprocess.run(cmd, check=True)
            os.remove(silent)
        except Exception as exc:  # noqa: BLE001
            print(f"could not add the audio ({exc}); the silent video is {silent}")
    print(f"video: {a.out} ({len(frames) / a.fps:.0f} s{', with the spoken command' if audio_path else ''})")


if __name__ == "__main__":
    main()
