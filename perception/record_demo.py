"""Record a short demo video of one full command: voice -> Whisper -> LLM -> vision -> LeRobot -> result.

The video shows the two cameras with the model's detections (B1, P1 ...) and a caption bar with each
stage: what was heard, the LLM's JSON, the plan, LeRobot moving the arm, and the simulator's check.
It writes an MP4 (starting with the spoken command as sound) and a small silent GIF that GitHub shows
inline in the README.

Through the three-part workflow (start terminals 1 and 2 from the README first):
    .venv/bin/python perception/record_demo.py --robot-url http://127.0.0.1:8765 --seed 1000 --speak \\
        --text "Pick the rightmost red block and place it on the third plate"
Without servers (everything in this process):
    .venv/bin/python perception/record_demo.py --seed 1000 --speak --text "..."

--speak turns the sentence into speech (macOS say / espeak-ng) and feeds that audio to Whisper, so the
voice stage is real. --audio my.wav uses your own recording instead. Without either, the text goes
straight to the LLM.
"""

import argparse
import os
import sys
import tempfile
import textwrap
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

BAR_H = 118


def caption(picture, lines, ok=None):
    """Picture with a dark caption bar on top (up to 4 lines)."""
    h, w = picture.shape[:2]
    bar = np.full((BAR_H, w, 3), 28, np.uint8)
    y = 26
    for i, line in enumerate(lines[:4]):
        colour = (255, 255, 255) if i == 0 else (200, 220, 255)
        if i == len(lines[:4]) - 1 and ok is not None:
            colour = (110, 230, 110) if ok else (90, 90, 240)
        cv2.putText(bar, line[:int(w / 9.5)], (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour[::-1], 1, cv2.LINE_AA)
        y += 28
    return np.vstack([bar, np.ascontiguousarray(picture)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", default="Pick the rightmost red block and place it on the third plate")
    ap.add_argument("--speak", action="store_true", help="say the text with TTS and transcribe it with Whisper")
    ap.add_argument("--audio", default=None, help="your own recording (.wav) instead of --text/--speak")
    ap.add_argument("--seed", type=int, default=1000, help="layout")
    ap.add_argument("--robot-url", default=None, help="LeRobot robot server (three-part workflow)")
    ap.add_argument("--weights", default=os.environ.get("WEIGHTS", os.path.join(ROOT, "runs/seg/randcam-5/weights/best.pt")))
    ap.add_argument("--device", default=None)
    ap.add_argument("--calibration", default=None,
                    help="camera poses from perception/calibrate.py (default: the scene's fixed cameras)")
    ap.add_argument("--model", default="qwen3:4b")
    ap.add_argument("--whisper", default="small")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "demo.mp4"))
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--gif-width", type=int, default=720, help="0 = no GIF")
    ap.add_argument("--fast", action="store_true",
                    help="while the arm moves, keep the last detection on screen instead of running the model "
                         "on every video frame afterwards (quicker, but the boxes stay behind)")
    a = ap.parse_args()

    from platform_util import auto_device, setup_gl
    if not a.robot_url:
        setup_gl(offscreen_video=True)
    a.device = auto_device(a.device)
    import imageio
    import task_config as tc
    from arm_skills import LocalArm, RemoteArm, RemoteRobot
    from eval_voice import execute, interpret, load_wav, pick_engine, speak, truth_rows, wer
    from llm_parser import LLMParser
    from scene import build_scene
    from vision_source import VisionSource

    frames, cap = [], {"lines": ["SO-ARM100: simulation + LeRobot + vision, LLM and voice"], "ok": None}

    def add(picture, seconds=0.0):
        pic = caption(picture, cap["lines"], cap["ok"])
        frames.extend([pic] * max(1, int(round(seconds * a.fps))))

    print("loading the vision model and the LLM ...", flush=True)
    vision = VisionSource(a.weights, device=a.device, verbose=False, calibration=a.calibration)
    parser = LLMParser(a.model)
    parser.check()

    def grab_frame(obs):
        """A frame while the arm moves. The model is too slow to run live at the video's frame rate, so the
        raw camera images are kept and the model runs on each of them when the video is written."""
        images = {c: np.asarray(obs[c]).copy() for c in vision.cameras}
        if a.fast:
            add(vision.draw(images))
        else:
            frames.append(("raw", images, list(cap["lines"]), cap["ok"], vision.block_ids.carrying))

    def grab():
        grab_frame(robot.get_observation())

    if a.robot_url:
        robot = RemoteRobot(a.robot_url)
        arm = RemoteArm(a.robot_url, while_waiting=grab, poll=1.0 / a.fps)
        arm._motion("/reset", {"seed": a.seed})
        robot.get_observation()
        mode = "simulation server -> LeRobot robot server -> backend"
    else:
        from sort_objects import make_robot
        from sorter import Sorter
        robot = make_robot(ROOT, None, episode_length=10 ** 6)
        robot.connect()
        robot.start_episode(seed=a.seed)
        step = {"n": 0}

        def on_step(obs, action):
            step["n"] += 1
            if step["n"] % max(1, round(25 / a.fps)) == 0:
                grab_frame(obs)
        arm = LocalArm(Sorter(robot, vision, fps=25, on_step=on_step, log=lambda m: None))
        mode = "single process"
    rows0 = truth_rows(robot)

    # 1. hear (the video starts with the spoken command; its audio is put on the MP4 at this point)
    blocks, plates = vision.observe(robot)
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
        add(vision.last_overlay, 0.4 + audio_len + 0.3)
        text = tr(audio)
        cap["lines"] = [f"1. Voice: Whisper {a.whisper} ({tr.last_seconds:.1f} s)", f'   heard: "{text}"']
        if not a.audio:
            cap["lines"].append(f"   word error rate {wer(a.text, text) * 100:.0f} %")
    else:
        cap["lines"] = ["1. Command (typed)", f'   "{text}"']
    add(vision.last_overlay, 2.5)

    # 2. look
    cap["lines"] = ["2. Vision: YOLO26-seg on both cameras -> 3D positions -> IDs",
                    f"   {len(blocks)} blocks: " + ", ".join(f"{b.label} {b.kind}" for b in blocks),
                    f"   {len(plates)} plates: " + ", ".join(f"P{p.id}" for p in plates)]
    add(vision.last_overlay, 2.5)

    # 3. understand
    scene = build_scene(blocks, plates, vision.last_gripper)
    res = interpret(parser, text, scene, rows0, blocks)
    js = textwrap.shorten(res["json"], 150)
    if res["move"] is None:
        cap["lines"] = [f"3. LLM {a.model}: {res['outcome']}", f"   {js}"]
        cap["ok"] = False
        add(vision.last_overlay, 3)
        print(f"no move ({res['outcome']}); try another --text or --seed")
    else:
        m = res["move"]
        cap["lines"] = [f"3. LLM {a.model} ({res['llm_s']:.1f} s) -> JSON, resolver -> plan", f"   {js}",
                        f"   plan: {m.text}"]
        add(vision.last_overlay, 3.5)
        # 4. act
        cap["lines"] = ["4. LeRobot: goals -> inverse kinematics -> send_action at 25 Hz", f"   {m.text}",
                        f"   ({mode})"]
        t0 = time.time()
        pick_ok, place_ok, note = execute(arm, vision, robot, m)
        # 5. check
        robot.get_observation()
        rows1 = truth_rows(robot)
        target = res["slot"]
        fin = rows1[target][1:4] if target is not None else None
        st = tc.station_of(fin[:2]) if fin is not None else None
        ok = bool(pick_ok and place_ok and st is not None and res["station"] == st)
        blocks, plates = vision.observe(robot)
        cap["lines"] = ["5. Result (checked in the simulator)",
                        f"   pick {'ok' if pick_ok else 'failed'}, place {'ok' if place_ok else 'failed'} {note}",
                        f"   motion {time.time() - t0:.1f} s",
                        "   SUCCESS: block is on the plate" if ok else "   not placed as asked"]
        cap["ok"] = ok
        add(vision.last_overlay, 3.5)
        print("success" if ok else f"not successful: {note}")

    if not a.robot_url:
        robot.disconnect()
    raw = [i for i, f in enumerate(frames) if isinstance(f, tuple)]
    if raw:
        print(f"running the model on the {len(raw)} frames recorded while the arm moved ...", flush=True)
        from types import SimpleNamespace

        class Snapshot:                     # looks like a robot to VisionSource.observe()
            latest = SimpleNamespace(obs={})
            images = {}

            def get_observation(self):
                return self.images
        snap, keep = Snapshot(), vision.block_ids.carrying
        for i in raw:
            _, snap.images, lines, ok, carrying = frames[i]
            vision.block_ids.carrying = carrying
            vision.observe(snap)
            frames[i] = caption(vision.last_overlay, lines, ok)
        vision.block_ids.carrying = keep
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    silent = a.out if audio_path is None else os.path.splitext(a.out)[0] + "_silent.mp4"
    imageio.mimsave(silent, frames, fps=a.fps, macro_block_size=1)
    if audio_path is not None:          # add the spoken command as the sound track, starting at 0.4 s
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
    if a.gif_width:
        gif = os.path.splitext(a.out)[0] + ".gif"
        small = []
        for f in frames[::2]:
            h, w = f.shape[:2]
            small.append(cv2.resize(f, (a.gif_width, int(h * a.gif_width / w)), interpolation=cv2.INTER_AREA))
        from PIL import Image
        pics = [Image.fromarray(f).convert("P", palette=Image.ADAPTIVE, colors=128) for f in small]
        pics[0].save(gif, save_all=True, append_images=pics[1:], duration=int(2000 / a.fps), loop=0, optimize=True)
        print(f"gif:   {gif} ({os.path.getsize(gif) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
