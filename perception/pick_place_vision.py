"""Interactive pick and place using only what the cameras see.

A live view (Rerun, like LeRobot's --display) shows both cameras with the model's predictions: every block gets a
number (B1, B2, ...) and every plate too (P1, P2, ...), with 3D positions computed
from the two views (perception/localize.py), never from the simulator. You then type
which block goes onto which plate, and the arm does it while the window keeps
updating. The positions used for the motion are the vision positions.

Run from the project folder, with the LeRobot environment:

    .venv/bin/python perception/pick_place_vision.py --weights runs/seg/small_1k/weights/best.pt --seed 1

Commands (type in the terminal, press Enter):
    2 1        pick block B2 and place it on plate P1
    2 A        place on station A instead (position from task_config, as a fallback)
    a sentence, e.g. "pick the rightmost red block and place it on the third plate"
    (with --voice: press Enter on an empty line, say the sentence, press Enter again)
               (needs Ollama: install it, then  ollama pull qwen3:4b ;
                .venv/bin/pip install ollama pydantic)
    l          refresh and list blocks and plates again
    h          move the arm home
    q          quit

The list also shows the vision error against the simulator's truth, only so you can
judge accuracy; the robot never uses those true positions.
"""

import argparse
import os
import queue
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)


# ----------------------------------------------------------------------------- live window

class LiveWindow:
    """Live picture of what the model sees. 'rerun' (default) opens the Rerun viewer,
    the same one LeRobot uses; 'matplotlib' opens a plain window; 'none' shows nothing."""

    def __init__(self, kind="rerun", title="SO-100 vision (live)"):
        self.kind = kind
        if kind == "rerun":
            try:
                import rerun as rr
            except ImportError:
                print("live view off: rerun is not installed (.venv/bin/pip install rerun-sdk); "
                      "continuing without a window")
                self.kind = kind = "none"
            else:
                self.rr = rr
                rr.init("so100_vision", spawn=True)
        elif kind == "matplotlib":
            import matplotlib.pyplot as plt
            for key in [k for k in plt.rcParams if k.startswith("keymap.")]:
                plt.rcParams[key] = []
            plt.ion()
            self.plt = plt
            self.fig, self.ax = plt.subplots(figsize=(13, 5.2))
            self.fig.canvas.manager.set_window_title(title)
            plt.subplots_adjust(left=0.005, right=0.995, top=0.95, bottom=0.005)
            self.ax.set_axis_off()
            self.im = None
            self.text = self.ax.set_title("", fontsize=10)
        self.last_status = None

    def show(self, picture, status=""):
        if self.kind == "rerun":
            self.rr.log("vision", self.rr.Image(picture))
            if status != self.last_status:
                self.rr.log("status", self.rr.TextLog(status))
        elif self.kind == "matplotlib":
            if self.im is None:
                self.im = self.ax.imshow(picture)
            else:
                self.im.set_data(picture)
            self.text.set_text(status)
            self.fig.canvas.draw_idle()
            self.plt.pause(0.001)
        self.last_status = status

    def alive(self):
        if self.kind == "matplotlib":
            return self.plt.fignum_exists(self.fig.number)
        return True


def read_commands(q):
    while True:
        try:
            line = input()
        except EOFError:
            q.put("q")
            return
        q.put(line.strip())


# ----------------------------------------------------------------------------- listing

def print_list(blocks, plates, vision, robot):
    import task_config as tc
    truth = vision.ground_truth(robot)
    print("\nBlocks (from the cameras):")
    for b in blocks:
        same = [p for k, p in (truth or []) if k == b.kind]
        err = f"   vision error {min(np.linalg.norm(b.position - p) for p in same) * 1000:.1f} mm" if same else ""
        x, y, z = b.position * 100
        lx, ly, lz = 2 * np.asarray(b.half_size) * 100
        print(f"  {b.label:<4}{b.kind:<7} x {x:6.1f}  y {y:6.1f}  z {z:5.1f} cm   yaw {np.rad2deg(b.yaw):4.0f}°"
              f"   size {lx:.1f}x{ly:.1f}x{lz:.1f} cm{err}")
    if not blocks:
        print("  (none found)")
    print("Plates (from the cameras):")
    for pl in plates:
        near = min(tc.STATIONS.items(), key=lambda kv: np.hypot(*(np.array(kv[1]) - pl.position[:2])))
        d = np.hypot(*(np.array(near[1]) - pl.position[:2])) * 1000
        x, y, _ = pl.position * 100
        print(f"  {'P' + str(pl.id):<4}{pl.color or '?':<7} x {x:6.1f}  y {y:6.1f} cm   seen by {'+'.join(pl.views):<10}"
              f"   (station {near[0]} is {d:.0f} mm away)")
    if not plates:
        print("  (none found; you can use station letters A/B/C instead)")
    print("Type '<block> <plate>' (e.g. '1 2'), a sentence, 'l' to refresh, 'h' home, 'q' quit.")


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--seed", type=int, default=None, help="layout seed (repeatable)")
    ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--device", default=None, help="0 (CUDA), mps, cpu (default: auto)")
    ap.add_argument("--live-every", type=int, default=12,
                    help="while the arm moves, run the model every N control steps (25 steps = 1 s)")
    ap.add_argument("--video", default=None, help="also save everything the window showed as an MP4")
    ap.add_argument("--endpoint", default=None, help="lerobot-env-server endpoint (optional)")
    ap.add_argument("--robot-url", default=None,
                    help="use the LeRobot robot server (robot_server.py), e.g. http://127.0.0.1:8765: this process then "
                         "only sees and decides, the robot server moves the arm")
    ap.add_argument("--model", default="qwen3:4b", help="Ollama model for language commands")
    ap.add_argument("--voice", action="store_true",
                    help="speak commands: press Enter to start talking, Enter again to stop (Whisper, local)")
    ap.add_argument("--whisper", default="small", help="Whisper size: tiny, base, small, turbo")
    ap.add_argument("--mic", default=None, help="microphone: number or part of the name (see perception/voice.py --list-devices)")
    ap.add_argument("--no-llm", action="store_true", help="typed '<block> <plate>' commands only")
    ap.add_argument("--yes", action="store_true", help="do language commands without asking for OK first")
    ap.add_argument("--calibration", default=None,
                    help="camera poses from perception/calibrate.py (default: the scene's fixed cameras)")
    ap.add_argument("--view", choices=["rerun", "matplotlib", "none"], default="rerun",
                    help="live view: Rerun viewer (default), a matplotlib window, or none")
    args = ap.parse_args()

    from platform_util import IS_LINUX, auto_device, has_display, setup_gl
    setup_gl()                                   # Linux without a display: offscreen EGL rendering
    args.device = auto_device(args.device)
    if IS_LINUX and not has_display() and args.view != "none":
        print("no display found (headless Linux): using --view none; add --video run.mp4 to see the run afterwards")
        args.view = "none"
    print("device:", args.device, "| MUJOCO_GL:", os.environ.get("MUJOCO_GL", "default"), flush=True)

    import task_config as tc
    from arm_skills import LocalArm, RemoteArm, RemoteRobot, find_held, surface_under
    from vision_source import VisionSource
    from llm_parser import fast_path

    print("loading the model ...", flush=True)
    vision = VisionSource(args.weights, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False,
                          calibration=args.calibration)
    if args.robot_url:
        print(f"connecting to the LeRobot robot server at {args.robot_url} ...", flush=True)
        robot = RemoteRobot(args.robot_url)          # camera frames + joints over HTTP
    else:
        from sort_objects import make_robot
        print("starting the simulation ...", flush=True)
        robot = make_robot(ROOT, args.endpoint)
        robot.connect()
        robot.start_episode(seed=args.seed)
    print(f"opening the live view ({args.view}) ...", flush=True)
    win = LiveWindow(args.view)
    frames = [] if args.video else None
    status = {"text": "waiting for your choice", "step": 0}

    def show(picture):
        win.show(picture, status["text"])
        if frames is not None:
            frames.append(picture)

    def on_step(obs, action):
        """Called by the sorter after every action: keep the window live during motion."""
        status["step"] += 1
        if status["step"] % args.live_every == 0:
            vision.observe(robot)
            show(vision.last_overlay)
        elif status["step"] % 2 == 0:
            # between model runs: new camera frames with the last detections drawn on them
            show(vision.draw({c: obs[c] for c in vision.cameras}))

    last_model = [0.0]

    def refresh():
        """While the robot server moves the arm: keep the live view going (model every live_every/25 s)."""
        if time.time() - last_model[0] >= args.live_every / 25.0:
            vision.observe(robot)
            show(vision.last_overlay)
            last_model[0] = time.time()
        else:
            obs = robot.get_observation()
            show(vision.draw({c: obs[c] for c in vision.cameras}))

    if args.robot_url:
        arm = RemoteArm(args.robot_url, while_waiting=refresh)
    else:
        from sorter import Sorter
        arm = LocalArm(Sorter(robot, vision, fps=25, on_step=on_step, log=lambda m: print(m)))
    commands = queue.Queue()
    threading.Thread(target=read_commands, args=(commands,), daemon=True).start()

    parser = None
    if not args.no_llm:
        try:
            from llm_parser import LLMParser
            parser = LLMParser(args.model)
            parser.check()
            print(f"language commands on (Ollama model {args.model})")
        except Exception as exc:
            print(f"language commands off: {exc}\n(typed commands like '1 2' still work)")
            parser = None

    voice = None
    if args.voice:
        try:
            from voice import Recorder, Transcriber
            voice = (Recorder(args.mic), Transcriber(args.whisper))
            print(f"microphone: {voice[0].name} | loading Whisper {args.whisper} ({voice[1].backend}) ...", flush=True)
            voice[1].warm_up()
            print("voice on: press Enter (empty line) to talk, Enter again to stop")
        except Exception as exc:
            print(f"voice off: {exc}")
            voice = None

    def listen():
        """Push-to-talk: record until the next Enter, then transcribe."""
        rec, tr = voice
        status["text"] = "listening ... (press Enter to stop)"
        print("  listening ... press Enter to stop")
        rec.start()
        try:
            idle_get()
        finally:
            audio = rec.stop()
        status["text"] = "transcribing ..."
        from voice import diagnose, level_text
        print(f"  recorded {len(audio) / 16000:.1f} s, {level_text(audio)}")
        hint = diagnose(audio)
        if hint:
            print("  ! " + hint)
        text = tr(audio)
        if text:
            print(f"  heard ({tr.last_seconds:.1f} s): {text!r}")
        elif tr.last_raw_text:
            print(f"  (heard nothing usable; Whisper returned {tr.last_raw_text!r})")
        else:
            print("  (heard nothing)")
        status["text"] = "waiting for your choice"
        return text

    def idle_get():
        """Wait for the next typed line while keeping the live view updated."""
        while win.alive():
            vision.observe(robot)
            show(vision.last_overlay)
            try:
                return commands.get_nowait()
            except queue.Empty:
                time.sleep(0.05)
        return "q"

    def do_move(bi, target_xy, target_name):
        """Pick block B<bi> (vision position) and place it at target_xy. Returns True on success."""
        blocks_now = {b.label: b for b in vision.last_blocks}
        obj = blocks_now.get(f"B{bi}")
        if obj is None:
            print(f"  B{bi} is not visible right now")
            return False
        status["text"] = (f"picking B{bi} {obj.kind} at ({obj.position[0]*100:.1f}, {obj.position[1]*100:.1f}) cm "
                          f"-> {target_name}")
        print(status["text"])
        vision.block_ids.carrying = bi          # this block may move far: keep its number
        ok = False
        try:
            picked, info = arm.pick(obj.position, obj.yaw, obj.half_size)          # robot: hover, grasp, lift
            if not picked:
                print(f"  pick failed: {info}")
            else:
                objects = vision.detect(robot)                     # backend: is it really in the jaws?
                held = find_held(objects, arm.grasp_point())
                if held is None:
                    print("  pick failed: missed grasp")
                    arm.open()
                else:
                    status["text"] = f"placing {obj.kind} on {target_name}"
                    surface = surface_under(target_xy, objects, held.position)   # stack on what is there
                    ok = arm.place(held.position, held.half_size[2], info, target_xy, surface)
                    print("  placed" if ok else "  target out of reach")
                    if ok:   # keep its number: tell the tracker where we put it
                        vision.block_ids.moved(bi, [target_xy[0], target_xy[1], held.position[2]])
                    else:
                        arm.put_back(obj.position, info)
            arm.home()
        except Exception as exc:  # noqa: BLE001  (robot server gone, episode over, ...)
            print(f"  robot error: {exc}")
            ok = False
        finally:
            vision.block_ids.carrying = None
            status["text"] = "waiting for your choice"
        return ok

    def target_now(kind, tid):
        """Fresh position of a plate/block id (things may have moved since the plan was made)."""
        if kind == "plate":
            pl = next((q for q in vision.last_plates if f"P{q.id}" == tid), None)
            return None if pl is None else pl.position[:2]
        b = next((o for o in vision.last_blocks if o.label == tid), None)
        return None if b is None else b.position[:2]

    print("first look through the cameras ...", flush=True)
    blocks, plates = vision.observe(robot)
    show(vision.last_overlay)
    print_list(blocks, plates, vision, robot)
    if parser:
        print("Or type a sentence, e.g. 'pick the rightmost red block and place it on the third plate'.")
    history, last_block, pending = [], None, None
    try:
        while win.alive():
            cmd = idle_get()
            if voice and cmd.lower() in ("", "v"):                  # push-to-talk
                cmd = listen()
            blocks, plates = vision.last_blocks, vision.last_plates
            if not cmd:
                continue
            if cmd.lower() == "q":
                break
            if cmd.lower() == "l":
                print_list(blocks, plates, vision, robot)
                continue
            if cmd.lower() == "h":
                status["text"] = "going home"
                arm.home()
                status["text"] = "waiting for your choice"
                continue

            fast = fast_path(cmd)
            if fast is not None:                                     # '1 2', 'B1 P2', '1 A'
                pending = None
                bi, tgt = fast
                if f"B{bi}" not in {b.label for b in blocks}:
                    print(f"No block B{bi} right now; visible: {', '.join(b.label for b in blocks) or 'none'}.")
                    continue
                if isinstance(tgt, int):
                    xy = target_now("plate", f"P{tgt}")
                    if xy is None:
                        print(f"No plate P{tgt} right now; visible: {', '.join(f'P{pl.id}' for pl in plates) or 'none'}.")
                        continue
                    name = f"P{tgt}"
                else:
                    xy, name = np.array(tc.STATIONS[tgt]), f"station {tgt}"
                if do_move(bi, xy, name):
                    last_block = f"B{bi}"
            elif parser is None:
                print("Type '<block> <plate>', e.g. '1 2' (or '1 A' for a station). "
                      "Language commands are off (see the message at start).")
                continue
            else:                                                    # natural language
                from resolver import apply_answer, resolve
                from scene import build_scene
                scene = build_scene(blocks, plates, vision.last_gripper)
                command = None
                if pending and len(cmd.split()) > 5:                 # a long line is a new command
                    pending = None
                if pending:                                          # this line answers our question
                    p_text, p_cmd, p_res = pending
                    command = apply_answer(p_cmd, p_res, cmd)        # "front one", "B1", "any" ... in code
                    if command is not None:
                        print(f"  [answer applied] {command.model_dump_json(exclude_none=True)}")
                        text = p_text
                    else:                                            # not a simple answer: ask the LLM again
                        text = f"{p_text}. To be specific: {cmd}"
                else:
                    text = cmd
                if command is None:
                    status["text"] = "thinking ..."
                    command = parser.parse(text, scene, history)
                    print(f"  [llm {parser.last_seconds:.1f} s] {command.model_dump_json(exclude_none=True)}")
                res = resolve(command, scene, last_block)
                if res.question:
                    print("?", res.question, " (answer e.g. 'B1', 'the left one', 'front', 'any'; or type a new command)")
                    history.append((cmd, f"asked: {res.question}"))
                    pending = (text, command, res)
                    status["text"] = "waiting for your answer"
                    continue
                pending = None
                if res.error:
                    print("!", res.error)
                    history.append((cmd, f"could not: {res.error}"))
                    status["text"] = "waiting for your choice"
                    continue
                for other in res.other:
                    if other == "home":
                        arm.home()
                    elif other == "list":
                        print_list(blocks, plates, vision, robot)
                if not res.moves:
                    continue
                print("Plan:")
                for i, m in enumerate(res.moves, 1):
                    print(f"  {i}. {m.text}")
                if not args.yes:
                    print("Go ahead? [Y/n]")
                    status["text"] = "waiting for your OK"
                    answer = idle_get().strip().lower()
                    if answer not in ("", "y", "yes", "ok", "go"):
                        print("cancelled")
                        status["text"] = "waiting for your choice"
                        continue
                for m in res.moves:
                    vision.observe(robot)                            # fresh look before every move
                    xy = target_now(m.target_kind, m.target_id)
                    if xy is None:
                        print(f"  {m.target_id} is not visible any more; stopping")
                        break
                    if not do_move(int(m.block_id[1:]), xy, m.target_id):
                        print("  stopping the plan here")
                        break
                    last_block = m.block_id
                history.append((cmd, "did: " + "; ".join(m.text for m in res.moves)))
            blocks, plates = vision.observe(robot)
            show(vision.last_overlay)
            print_list(blocks, plates, vision, robot)
    except KeyboardInterrupt:
        print("stopped")
    finally:
        robot.disconnect()
        if frames:
            try:
                import imageio
                imageio.mimsave(args.video, frames, fps=12)
                print(f"video: {args.video} ({len(frames)} frames)")
            except Exception as exc:
                print(f"could not save the video ({exc}); pip install imageio-ffmpeg")
        print("vision accuracy over the session:", vision.summary())


if __name__ == "__main__":
    main()
