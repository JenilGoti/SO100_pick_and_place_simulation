"""End-to-end evaluation with spoken commands: audio -> Whisper -> LLM -> resolver -> vision -> LeRobot -> result.

Three steps (run from the project folder):

    # 1. make the test set: 100 commands over random layouts, with the expected block and plate,
    #    spoken by text-to-speech (macOS: say, Linux: espeak-ng or piper)
    .venv/bin/python perception/eval_voice.py make --n 100

    # optional: replace the TTS audio with your own voice (reads each sentence to you, Enter / speak / Enter)
    .venv/bin/python perception/eval_voice.py record

    # 2a. run it through the real three-part workflow (start the simulation and LeRobot first, as in the README):
    #     terminal 1: lerobot-env-server ...   terminal 2: robot_server.py --endpoint ...   then:
    .venv/bin/python perception/eval_voice.py run --robot-url http://127.0.0.1:8765 --device mps
    # 2b. or everything in this one process (no servers; faster, same pipeline)
    .venv/bin/python perception/eval_voice.py run --device mps

    # 3. results: eval/voice100/results/<name>/results.csv, summary.json, summary.md

    # optional: also save every executed command as a LeRobot dataset episode (SmolVLA training data),
    #           works in both modes; --dataset-success-only keeps only commands that ended on the right plate
    .venv/bin/python perception/eval_voice.py run --device mps --dataset datasets/so100_voice_eval

How the truth is known: each case is a simulator layout (seed). The sentence is generated from a template
("put the leftmost blue block on the second plate"), and the expected block and plate are computed by
running the same resolver on the simulator's true positions. Ambiguous sentences are not used.

What is measured, per command:
    asr      word error rate of Whisper against the sentence, transcription time
    llm      did the LLM + resolver pick the expected block and plate (on the transcript, and on the exact
             sentence as a baseline so speech errors and language errors can be told apart)
    vision   localisation error of the target block before the move
    robot    pick ok, place ok, and the END RESULT: is the expected block resting on the expected plate,
             and how far is its centre from the plate centre
    time     per stage and total
"""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

DEFAULT_DIR = os.path.join(ROOT, "eval", "voice100")
ENV_KEY = "observation.environment_state"
ORD = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth"}
NUM = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six",
       "7": "seven", "8": "eight", "9": "nine", "10": "ten"}


# ----------------------------------------------------------------------------- simulator truth

def truth_rows(robot):
    import task_config as tc
    rows = np.asarray(robot.latest.obs[ENV_KEY][0], float).reshape(-1, tc.OBJ_STRIDE)
    return rows


def truth_scene(rows):
    """Blocks and plates from the simulator, numbered like the first vision look (left to right)."""
    import task_config as tc
    from objects import DetectedObject
    from scene import lr_order
    from vision_source import Plate
    blocks = []
    for slot, r in enumerate(rows):
        if r[0] < 0:
            continue
        blocks.append((slot, DetectedObject(kind=tc.OBJECT_TYPES[int(round(r[0]))], position=r[1:4].copy(),
                                            yaw=float(r[4]), half_size=r[5:8].copy())))
    blocks.sort(key=lambda sb: sb[1].position[0])          # vision numbers B1, B2 ... left to right
    for i, (_, b) in enumerate(blocks, 1):
        b.label = f"B{i}"
    stations = lr_order(tc.STATIONS.items(), lambda kv: kv[1])
    colour = {v: k for k, v in tc.RULES.items()}
    plates = [Plate(colour.get(name, "?"), np.array([xy[0], xy[1], 0.001]), ["truth"], id=i)
              for i, (name, xy) in enumerate(stations, 1)]
    return blocks, plates, [name for name, _ in stations]


# ----------------------------------------------------------------------------- sentence templates

VERBS = [("pick {b} and place it on {p}", 3), ("put {b} on {p}", 3), ("move {b} to {p}", 2),
         ("place {b} onto {p}", 1), ("grab {b} and drop it on {p}", 1), ("take {b} and put it on {p}", 1)]


def block_phrases(blocks):
    """(phrase, PickTarget kwargs, kind) for the blocks of one layout."""
    from collections import Counter
    counts = Counter(b.kind for _, b in blocks)
    out = []
    for c, n in counts.items():
        if n == 1:
            out.append((f"the {c} block", dict(color=c, select="any"), "colour"))
        else:
            out += [(f"the leftmost {c} block", dict(color=c, select="leftmost"), "colour+extreme"),
                    (f"the rightmost {c} block", dict(color=c, select="rightmost"), "colour+extreme"),
                    (f"the {c} block closest to the robot", dict(color=c, select="closest_to_robot"),
                     "colour+distance")]
    out += [("the leftmost block", dict(select="leftmost"), "extreme"),
            ("the rightmost block", dict(select="rightmost"), "extreme"),
            ("the block closest to the robot", dict(select="closest_to_robot"), "distance"),
            ("the block farthest from the robot", dict(select="farthest_from_robot"), "distance"),
            ("the second block from the left", dict(select="nth_from_left", nth=2), "ordinal"),
            ("the second block from the right", dict(select="nth_from_right", nth=2), "ordinal")]
    for i in range(1, len(blocks) + 1):
        out.append((f"block {i}", dict(id=f"B{i}"), "id"))
    return out


def plate_phrases(plates):
    out = []
    for i in range(1, len(plates) + 1):
        out.append((f"the {ORD[i]} plate", dict(select="nth_from_left", nth=i), "ordinal"))
        out.append((f"plate {i}", dict(id=f"P{i}"), "id"))
    out.append(("the leftmost plate", dict(select="leftmost"), "extreme"))
    out.append(("the last plate", dict(select="nth_from_right", nth=1), "extreme"))
    return out


def make_cases(robot, n, seed_start, per_layout, rng):
    from command_schema import Command, PickTarget, PlaceTarget, Step
    from resolver import resolve
    from scene import build_scene
    cases, seed = [], seed_start
    while len(cases) < n:
        robot.start_episode(seed=seed)
        rows = truth_rows(robot)
        blocks, plates, station_order = truth_scene(rows)
        scene = build_scene([b for _, b in blocks], plates)
        bp, pp = block_phrases(blocks), plate_phrases(plates)
        tried, made = 0, 0
        while made < per_layout and tried < 50 and len(cases) < n:
            tried += 1
            b_text, b_kw, b_kind = bp[rng.integers(len(bp))]
            p_text, p_kw, p_kind = pp[rng.integers(len(pp))]
            weights = np.array([w for _, w in VERBS], float)
            verb = VERBS[rng.choice(len(VERBS), p=weights / weights.sum())][0]
            text = verb.format(b=b_text, p=p_text)
            text = text[0].upper() + text[1:]
            if any(c["seed"] == seed and c["text"] == text for c in cases):
                continue
            cmd = Command(steps=[Step(action="pick_place", pick=PickTarget(**b_kw), place=PlaceTarget(**p_kw))])
            res = resolve(cmd, scene)
            if not res.ok or len(res.moves) != 1:          # ambiguous or impossible: not a fair test
                continue
            m = res.moves[0]
            slot = next(s for s, b in blocks if b.label == m.block_id)
            station = station_order[int(m.target_id[1:]) - 1]
            cases.append({"id": len(cases), "seed": seed, "text": text, "block_phrase": b_kind,
                          "plate_phrase": p_kind, "expected_slot": slot,
                          "expected_color": blocks[[s for s, _ in blocks].index(slot)][1].kind,
                          "expected_block_id": m.block_id, "expected_station": station,
                          "expected_plate_id": m.target_id})
            made += 1
        seed += 1
    return cases


# ----------------------------------------------------------------------------- text to speech

def mac_voices():
    try:
        out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True).stdout
    except Exception:  # noqa: BLE001
        return []
    have = {line.split()[0]: line for line in out.splitlines() if line.strip()}
    pref = ["Samantha", "Daniel", "Karen", "Moira", "Tessa", "Alex", "Fred", "Rishi"]
    return [v for v in pref if v in have and "en_" in have[v]]


def speak(text, path, engine, voice=None, piper_model=None):
    if engine == "say":
        cmd = ["say", "-o", path, "--data-format=LEI16@16000"] + (["-v", voice] if voice else []) + [text]
        subprocess.run(cmd, check=True)
    elif engine == "espeak":
        exe = shutil.which("espeak-ng") or shutil.which("espeak")
        subprocess.run([exe, "-v", voice or "en-us", "-s", "150", "-w", path, text], check=True)
    elif engine == "piper":
        subprocess.run(["piper", "--model", piper_model, "--output_file", path], input=text, text=True, check=True)
    else:
        raise ValueError(engine)


def pick_engine(requested):
    if requested != "auto":
        return requested
    if shutil.which("say"):
        return "say"
    if shutil.which("piper"):
        return "piper"
    if shutil.which("espeak-ng") or shutil.which("espeak"):
        return "espeak"
    sys.exit("no text-to-speech found. macOS has 'say'; on Linux: sudo apt install espeak-ng (or install piper)")


def load_wav(path):
    import wave
    with wave.open(path, "rb") as w:
        rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
    a = np.frombuffer(raw, dtype).astype(np.float32)
    a = (a - 128) / 128 if width == 1 else a / float(np.iinfo(dtype).max)
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    if rate != 16000:
        n = int(round(len(a) * 16000 / rate))
        a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)
    return a


# ----------------------------------------------------------------------------- scoring helpers

def norm_words(s):
    s = s.lower().replace("-", " ")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(r"\b([bp])(\d+)\b", r"\1 \2", s)                   # "b2" -> "b 2"
    return [NUM.get(w, w) for w in s.split()]


def wer(ref, hyp):
    r, h = norm_words(ref), norm_words(hyp)
    d = np.zeros((len(r) + 1, len(h) + 1), int)
    d[:, 0], d[0, :] = np.arange(len(r) + 1), np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return d[len(r), len(h)] / max(1, len(r))


def interpret(parser, text, scene, rows, vision_blocks):
    """LLM + resolver on one text. Returns dict with chosen slot / station, outcome and the move."""
    import task_config as tc
    from resolver import resolve
    out = {"outcome": "", "slot": None, "station": None, "llm_s": 0.0, "json": "", "move": None}
    try:
        cmd = parser.parse(text, scene, [])
    except Exception as exc:  # noqa: BLE001
        out["outcome"] = f"llm_error: {exc}"
        return out
    out["llm_s"] = parser.last_seconds
    out["json"] = cmd.model_dump_json(exclude_none=True)
    res = resolve(cmd, scene)
    if res.question:
        out["outcome"] = "asked"
        return out
    if res.error:
        out["outcome"] = "error"
        return out
    if len(res.moves) != 1:
        out["outcome"] = f"{len(res.moves)}_moves"
        return out
    m = res.moves[0]
    out["move"] = m
    b = next((o for o in vision_blocks if o.label == m.block_id), None)
    if b is not None:                       # which real block is that? nearest same-colour true block
        cands = [(s, r) for s, r in enumerate(rows) if r[0] >= 0 and tc.OBJECT_TYPES[int(round(r[0]))] == b.kind]
        cands = cands or [(s, r) for s, r in enumerate(rows) if r[0] >= 0]
        out["slot"] = min(cands, key=lambda sr: np.linalg.norm(sr[1][1:4] - b.position))[0]
    if m.target_kind == "plate":
        xy = np.asarray(m.target_xy, float)[:2]
        out["station"] = min(tc.STATIONS, key=lambda k: np.hypot(*(np.array(tc.STATIONS[k]) - xy)))
    out["outcome"] = "move"
    return out


def execute(arm, vision, robot, move):
    """Pick and place the resolved move, like pick_place_vision.do_move. Returns (pick_ok, place_ok, note)."""
    from arm_skills import find_held, surface_under
    obj = next((o for o in vision.last_blocks if o.label == move.block_id), None)
    if obj is None:
        return False, False, "block not visible"
    bi = int(move.block_id[1:])
    vision.block_ids.carrying = bi
    try:
        picked, info = arm.pick(obj.position, obj.yaw, obj.half_size)
        if not picked:
            arm.home()
            return False, False, f"pick: {info}"
        objects = vision.detect(robot)
        held = find_held(objects, arm.grasp_point())
        if held is None:
            arm.open()
            arm.home()
            return False, False, "missed grasp"
        xy = np.asarray(move.target_xy, float)[:2]
        ok = arm.place(held.position, held.half_size[2], info, xy, surface_under(xy, objects, held.position))
        if not ok:
            arm.put_back(obj.position, info)
        # tell the ID tracker where the block went, so it keeps its number (B4 stays B4 on the plate)
        vision.block_ids.moved(bi, [xy[0], xy[1], held.position[2]] if ok else obj.position)
        arm.home()
        return True, bool(ok), "" if ok else "place out of reach"
    finally:
        vision.block_ids.carrying = None


# ----------------------------------------------------------------------------- commands

def cmd_make(a):
    from sort_objects import make_robot
    os.makedirs(os.path.join(a.dir, "audio"), exist_ok=True)
    robot = make_robot(ROOT, None, episode_length=10 ** 6, render=False)
    robot.connect()
    cases = make_cases(robot, a.n, a.seed_start, a.per_layout, np.random.default_rng(a.rng))
    robot.disconnect()
    engine = pick_engine(a.tts)
    voices = mac_voices() if engine == "say" else ([None] if engine == "piper" else ["en-us", "en-gb"])
    voices = voices or [None]
    print(f"{len(cases)} commands; speaking them with {engine} ({', '.join(v or 'default' for v in voices)})")
    for c in cases:
        c["voice"] = voices[c["id"] % len(voices)]
        c["audio"] = f"audio/{c['id']:03d}.wav"
        speak(c["text"], os.path.join(a.dir, c["audio"]), engine, c["voice"], a.piper_model)
        print(f"  {c['id']:3d} seed {c['seed']:3d} [{c['voice'] or engine}] {c['text']}")
    with open(os.path.join(a.dir, "cases.jsonl"), "w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
    print(f"wrote {a.dir}/cases.jsonl and {len(cases)} wav files")


def load_cases(d):
    path = os.path.join(d, "cases.jsonl")
    if not os.path.exists(path):
        sys.exit(f"{path} not found: run  eval_voice.py make  first")
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def cmd_record(a):
    from voice import Recorder, level_text, save_wav
    cases = load_cases(a.dir)
    rec = Recorder(a.mic)
    print(f"microphone: {rec.name}. For each sentence: Enter, read it aloud, Enter. 's' skips, 'q' stops.")
    for c in cases[a.start:]:
        k = input(f"\n[{c['id']:3d}] {c['text']}\n  Enter to record: ").strip().lower()
        if k == "q":
            break
        if k == "s":
            continue
        rec.start()
        input("  recording ... Enter when done")
        audio = rec.stop()
        save_wav(os.path.join(a.dir, c["audio"]), audio)
        c["voice"] = "recorded"
        print(f"  saved ({len(audio) / 16000:.1f} s, {level_text(audio)})")
    with open(os.path.join(a.dir, "cases.jsonl"), "w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")


def cmd_run(a):
    from platform_util import auto_device, setup_gl
    if not a.robot_url:
        setup_gl(offscreen_video=True)
    a.device = auto_device(a.device)
    import task_config as tc
    from arm_skills import LocalArm, RemoteArm, RemoteRobot
    from llm_parser import LLMParser
    from scene import build_scene
    from sort_objects import make_robot
    from sorter import Sorter
    from vision_source import IdTracker, VisionSource
    from voice import Transcriber

    cases = load_cases(a.dir)
    if a.limit:
        cases = cases[:a.limit]
    name = a.name or time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(a.dir, "results", name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"device {a.device}; loading Whisper {a.whisper}, the LLM {a.model}, the vision model ...", flush=True)
    tr = Transcriber(a.whisper)
    tr.warm_up()
    parser = LLMParser(a.model)
    parser.check()
    vision = VisionSource(a.weights, imgsz=a.imgsz, conf=a.conf, device=a.device, verbose=False,
                          calibration=None if a.calibration == "auto" else a.calibration)
    if a.robot_url:
        # the real workflow: simulation (lerobot-env-server) <- LeRobot (robot_server.py) <- this backend
        robot = RemoteRobot(a.robot_url)
        arm = RemoteArm(a.robot_url)
        if not robot.info.get("cameras"):
            sys.exit("the robot server reports no cameras: is the simulation server running?")
        print(f"three-part workflow: robot server {a.robot_url} ok, cameras {robot.info['cameras']}", flush=True)
        sorter = None

        def reset(seed):
            arm._motion("/reset", {"seed": seed})
            robot.get_observation()
    else:
        robot = make_robot(ROOT, None, episode_length=10 ** 6)
        robot.connect()
        robot.start_episode(seed=cases[0]["seed"])
        sorter = Sorter(robot, vision, fps=25, log=lambda m: None)
        arm = LocalArm(sorter)

        def reset(seed):
            robot.start_episode(seed=seed)
            sorter.q = sorter.measured_q()
            sorter.grip = float(robot.get_observation()["gripper.pos"])

    if a.calibration == "auto":
        # find the camera poses with the arm itself before the first case (see perception/calibrate.py)
        from calibrate import calibrate_local, calibrate_remote, detector_from_segmenter
        cal_path = os.path.join(out_dir, "calibration.json")
        detect = detector_from_segmenter(vision.segmenter)
        if a.robot_url:
            ok = calibrate_remote(a.robot_url, detect, vision.cameras, cal_path)
        else:
            ok = calibrate_local(sorter, robot, detect, vision.cameras, cal_path)
        if not ok:
            sys.exit(f"camera calibration failed (see {cal_path}); try another camera layout or a better model")
        vision.calibration, vision._cams = cal_path, {}
        print(f"cameras calibrated: {cal_path}", flush=True)

    recorder, trace = None, None
    if a.dataset:
        from lerobot_recorder import EpisodeRecorder, StepTrace, arrays_from_npz, parse_size
        rec_size = parse_size(a.dataset_image_size)
        recorder = EpisodeRecorder(a.dataset, a.dataset_repo_id, rec_size, fps=25,
                                   success_only=a.dataset_success_only)
        print(f"recording LeRobot episodes to {recorder.root} ({rec_size[0]}x{rec_size[1]} images)", flush=True)

        def trace_start():
            nonlocal trace
            if a.robot_url:
                try:
                    arm._motion("/trace_start", {"size": list(rec_size)})
                except Exception as exc:  # noqa: BLE001
                    sys.exit(f"the robot server cannot record ({exc}): restart robot_server.py with the new code")
            else:
                trace = StepTrace(rec_size, robot.get_observation())
                sorter.on_step = lambda obs, action: trace.add(obs, action)

        def trace_stop():
            nonlocal trace
            if a.robot_url:
                from arm_skills import _request
                return arrays_from_npz(_request(a.robot_url.rstrip("/") + "/trace_stop", {}, timeout=120))
            sorter.on_step = None
            arrays, trace = trace.arrays(), None
            return arrays

    rows_out = []
    fields = ["id", "seed", "voice", "block_phrase", "plate_phrase", "text", "transcript", "wer", "asr_s",
              "text_outcome", "text_block_ok", "text_plate_ok", "outcome", "llm_json", "block_ok", "plate_ok",
              "understood", "frame_s", "vision_s", "llm_s", "vision_err_mm", "size_err_mm", "pick_ok", "place_ok", "note",
              "final_station", "success", "final_err_mm", "motion_s", "total_s"]
    if recorder:
        fields.append("episode")
    t_all = time.time()
    for c in cases:
        t0 = time.time()
        r = {k: "" for k in fields}
        r.update({k: c[k] for k in ("id", "seed", "voice", "block_phrase", "plate_phrase", "text")})
        # fresh layout, fresh IDs
        try:
            reset(c["seed"])
        except Exception as exc:  # noqa: BLE001
            sys.exit(f"could not start layout {c['seed']}: {exc}")
        tf = time.time()
        robot.get_observation()                      # camera frames from the LeRobot side
        r["frame_s"] = round(time.time() - tf, 3)
        vision.reset_trackers()
        rows0 = truth_rows(robot)
        exp_slot, exp_station = c["expected_slot"], c["expected_station"]
        if c.get("expected_block_id"):           # is this the scene the test case was made for?
            now = next((b.label for slot, b in truth_scene(rows0)[0] if slot == exp_slot), None)
            if now != c["expected_block_id"]:
                sys.exit(f"case {c['id']}: layout {c['seed']} is not the scene {a.dir}/cases.jsonl was made with "
                         f"(expected {c['expected_block_id']} at slot {exp_slot}, the simulator has {now}).\n"
                         "The block sizes/positions differ: start the simulation with the same setting as at "
                         "'make' time (e.g. SO100_FIXED_BLOCKS=1 for the original 2.5 cm cubes), or run "
                         "'eval_voice.py make' again.")

        # 1. speech
        audio = load_wav(os.path.join(a.dir, c["audio"]))
        r["transcript"] = tr(audio)
        r["asr_s"] = round(tr.last_seconds, 2)
        r["wer"] = round(wer(c["text"], r["transcript"]), 3)

        # 2. vision
        tv = time.time()
        blocks, plates = vision.observe(robot)
        r["vision_s"] = round(time.time() - tv, 2)
        tb = min((b for b in blocks), default=None,
                 key=lambda b: np.linalg.norm(b.position - rows0[exp_slot][1:4]))
        if tb is not None:
            r["vision_err_mm"] = round(float(np.linalg.norm(tb.position - rows0[exp_slot][1:4])) * 1000, 1)
            # size: compare sorted dimensions (length and width can swap with a 90-degree yaw)
            est = np.sort(2 * np.asarray(tb.half_size)[:2]), 2 * float(tb.half_size[2])
            tru = np.sort(2 * rows0[exp_slot][5:7]), 2 * float(rows0[exp_slot][7])
            r["size_err_mm"] = round(float(np.mean(np.abs(np.r_[est[0] - tru[0], est[1] - tru[1]]))) * 1000, 1)
        scene = build_scene(blocks, plates, vision.last_gripper)

        # 3. language: exact sentence (baseline) and the transcript
        if not a.no_text_baseline:
            base = interpret(parser, c["text"], scene, rows0, blocks)
            r["text_outcome"] = base["outcome"]
            r["text_block_ok"] = int(base["slot"] == exp_slot)
            r["text_plate_ok"] = int(base["station"] == exp_station)
        res = interpret(parser, r["transcript"] or "(nothing heard)", scene, rows0, blocks) \
            if r["transcript"] else {"outcome": "nothing_heard", "slot": None, "station": None, "llm_s": 0,
                                     "json": "", "move": None}
        r["outcome"], r["llm_json"], r["llm_s"] = res["outcome"], res["json"], round(res["llm_s"], 2)
        r["block_ok"] = int(res["slot"] == exp_slot)
        r["plate_ok"] = int(res["station"] == exp_station)
        r["understood"] = int(r["block_ok"] and r["plate_ok"])

        # 4. robot (only when there is a move; a wrong move is executed too: it is what would happen)
        tm = time.time()
        steps = None
        if res["move"] is not None:
            if recorder:
                trace_start()
            try:
                pick_ok, place_ok, note = execute(arm, vision, robot, res["move"])
            except Exception as exc:  # noqa: BLE001
                pick_ok, place_ok, note = False, False, f"robot error: {exc}"
            if recorder:
                steps = trace_stop()
            r["pick_ok"], r["place_ok"], r["note"] = int(pick_ok), int(place_ok), note
        else:
            r["pick_ok"], r["place_ok"], r["note"] = 0, 0, "no move"
        r["motion_s"] = round(time.time() - tm, 1)

        # 5. end result from the simulator: is the expected block resting on the expected plate?
        robot.get_observation()
        rows1 = truth_rows(robot)
        fin = rows1[exp_slot][1:4]
        st = tc.station_of(fin[:2])
        r["final_station"] = st or ""
        r["success"] = int(st == exp_station and fin[2] < 0.08)
        if r["success"]:
            r["final_err_mm"] = round(float(np.hypot(*(fin[:2] - np.array(tc.STATIONS[exp_station])))) * 1000, 1)
        if recorder and steps is not None:
            info = {k: r[k] for k in ("id", "seed", "transcript", "understood", "pick_ok", "place_ok",
                                      "success", "final_station")}
            info["expected_station"] = exp_station
            r["episode"] = recorder.save(steps, c["text"], info)
            if r["episode"] is None:
                r["episode"] = ""
        r["total_s"] = round(time.time() - t0, 1)
        rows_out.append(r)
        print(f"[{c['id']:3d}] {'OK ' if r['success'] else 'FAIL'} wer {r['wer']:.2f} {r['outcome']:<8} "
              f"block {'ok' if r['block_ok'] else 'x '} plate {'ok' if r['plate_ok'] else 'x '} "
              f"{r['note'] or ''}  | {c['text']!r} -> {r['transcript']!r}", flush=True)
        with open(os.path.join(out_dir, "results.csv"), "w", newline="") as f:   # rewritten each case
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows_out)
    robot.disconnect()
    if recorder:
        failed = recorder.finalize()
        print(f"\nLeRobot dataset: {recorder.root}  ({recorder.saved} episodes saved this run, "
              f"{recorder.skipped} skipped; per-episode results in meta/eval_episodes.jsonl)")
        if failed:
            print("failed episodes are kept; to drop them into a clean copy:\n"
                  f"  .venv/bin/lerobot-edit-dataset --repo_id {recorder.repo_id} --root {recorder.root} "
                  f"--new_repo_id {recorder.repo_id}_ok --new_root {recorder.root}_ok "
                  f"--operation.type delete_episodes --operation.episode_indices \"{failed}\"")
    summary = summarize(rows_out, a, time.time() - t_all)
    summary["mode"] = (f"three-part workflow (simulation server + LeRobot robot server {a.robot_url} + backend)"
                       if a.robot_url else "single process")
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(summary_md(summary))
    print("\n" + summary_md(summary))
    print(f"results: {out_dir}/results.csv, summary.json, summary.md")


def _rate(rows, key, cond=None):
    rs = [r for r in rows if cond is None or cond(r)]
    return None if not rs else round(100.0 * sum(int(r[key] or 0) for r in rs) / len(rs), 1)


def _stat(vals):
    v = [float(x) for x in vals if x not in ("", None)]
    return None if not v else {"mean": round(float(np.mean(v)), 2), "median": round(float(np.median(v)), 2),
                               "p95": round(float(np.percentile(v, 95)), 2)}


def summarize(rows, a, seconds):
    by = {}
    for key in ("block_phrase", "plate_phrase", "voice"):
        groups = {}
        for r in rows:
            groups.setdefault(r[key] or "-", []).append(r)
        by[key] = {g: {"n": len(rs), "success_%": _rate(rs, "success"), "understood_%": _rate(rs, "understood")}
                   for g, rs in sorted(groups.items())}
    s = {
        "n": len(rows), "mode": "", "weights": os.path.relpath(a.weights, ROOT) if os.path.isabs(a.weights) else a.weights, "llm": a.model, "whisper": a.whisper, "minutes": round(seconds / 60, 1),
        "end_to_end_success_%": _rate(rows, "success"),
        "asr": {"wer_mean_%": round(100 * float(np.mean([r["wer"] for r in rows])), 1),
                "exact_transcript_%": _rate([{**r, "x": int(r["wer"] == 0)} for r in rows], "x"),
                "seconds": _stat(r["asr_s"] for r in rows)},
        "understanding_on_exact_text_%": None if a.no_text_baseline else
            _rate([{**r, "x": int(r["text_block_ok"] and r["text_plate_ok"])} for r in rows], "x"),
        "understanding_on_transcript_%": _rate(rows, "understood"),
        "block_correct_%": _rate(rows, "block_ok"), "plate_correct_%": _rate(rows, "plate_ok"),
        "asked_back_%": _rate([{**r, "x": int(r["outcome"] == "asked")} for r in rows], "x"),
        "vision_target_error_mm": _stat(r["vision_err_mm"] for r in rows),
        "vision_size_error_mm": _stat(r["size_err_mm"] for r in rows),
        "pick_success_%": _rate(rows, "pick_ok", lambda r: r["outcome"] == "move"),
        "place_success_%": _rate(rows, "place_ok", lambda r: r["pick_ok"] == 1),
        "success_when_understood_%": _rate(rows, "success", lambda r: r["understood"] == 1),
        "final_position_error_mm": _stat(r["final_err_mm"] for r in rows),
        "seconds": {k: _stat(r[k] for r in rows)
                    for k in ("asr_s", "frame_s", "vision_s", "llm_s", "motion_s", "total_s")},
        "by": by,
    }
    return s


def summary_md(s):
    def f(x):
        return "-" if x is None else x
    lines = [f"# Voice end-to-end evaluation ({s['n']} spoken commands)", "",
             f"Mode: {s['mode']}", "",
             f"LLM `{s['llm']}`, Whisper `{s['whisper']}`, model `{s['weights']}`, {s['minutes']} min", "",
             "| Stage | Result |", "|---|---|",
             f"| **End result: expected block on expected plate** | **{f(s['end_to_end_success_%'])} %** |",
             f"| Speech: word error rate | {s['asr']['wer_mean_%']} % (exact transcript {f(s['asr']['exact_transcript_%'])} %) |",
             f"| Understanding on the exact sentence (LLM + resolver) | {f(s['understanding_on_exact_text_%'])} % |",
             f"| Understanding on the transcript | {f(s['understanding_on_transcript_%'])} % "
             f"(block {f(s['block_correct_%'])} %, plate {f(s['plate_correct_%'])} %, asked back {f(s['asked_back_%'])} %) |",
             f"| Vision: target block position error | median {f((s['vision_target_error_mm'] or {}).get('median'))} mm |",
             f"| Vision: target block size error (mean of L, W, H) | median {f((s.get('vision_size_error_mm') or {}).get('median'))} mm |",
             f"| Robot: pick success / place success | {f(s['pick_success_%'])} % / {f(s['place_success_%'])} % |",
             f"| Success when the command was understood | {f(s['success_when_understood_%'])} % |",
             f"| Final position error (block centre to plate centre) | median {f((s['final_position_error_mm'] or {}).get('median'))} mm |",
             "", "| Time per command (s) | median | p95 |", "|---|---|---|"]
    for k, v in s["seconds"].items():
        if v:
            lines.append(f"| {k[:-2]} | {v['median']} | {v['p95']} |")
    for key, groups in s["by"].items():
        lines += ["", f"| {key} | n | success % | understood % |", "|---|---|---|---|"]
        lines += [f"| {g} | {v['n']} | {f(v['success_%'])} | {f(v['understood_%'])} |" for g, v in groups.items()]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="make the test set (sentences, expected result, TTS audio)")
    m.add_argument("--n", type=int, default=100)
    m.add_argument("--dir", default=DEFAULT_DIR)
    m.add_argument("--seed-start", type=int, default=1000, help="first layout seed (different from training)")
    m.add_argument("--per-layout", type=int, default=2, help="commands per layout")
    m.add_argument("--rng", type=int, default=0, help="seed for choosing sentences")
    m.add_argument("--tts", default="auto", choices=["auto", "say", "espeak", "piper"])
    m.add_argument("--piper-model", default=None, help="voice .onnx for --tts piper")
    r = sub.add_parser("record", help="record the sentences with your own voice (replaces the TTS audio)")
    r.add_argument("--dir", default=DEFAULT_DIR)
    r.add_argument("--mic", default=None)
    r.add_argument("--start", type=int, default=0, help="continue from this case number")
    u = sub.add_parser("run", help="run all cases in the simulator and score them")
    u.add_argument("--dir", default=DEFAULT_DIR)
    u.add_argument("--weights", default=os.environ.get("WEIGHTS",
                                                       os.path.join(ROOT, "runs/seg/randcam/weights/best.pt")))
    u.add_argument("--device", default=None)
    u.add_argument("--calibration", default=None,
                   help="camera poses from perception/calibrate.py, or 'auto' to calibrate with the arm before "
                        "the first case (default: the scene's fixed cameras)")
    u.add_argument("--robot-url", default=None,
                   help="run through the three-part workflow: the LeRobot robot server, e.g. http://127.0.0.1:8765")
    u.add_argument("--imgsz", type=int, default=480)
    u.add_argument("--conf", type=float, default=0.35)
    u.add_argument("--model", default="qwen3:4b", help="Ollama model")
    u.add_argument("--whisper", default="small", help="tiny, base, small, turbo")
    u.add_argument("--limit", type=int, default=0, help="only the first N cases (quick check)")
    u.add_argument("--name", default=None, help="results folder name (default: date_time)")
    u.add_argument("--no-text-baseline", action="store_true", help="skip the LLM run on the exact sentence")
    u.add_argument("--dataset", default=None, metavar="DIR",
                   help="also save each executed command as a LeRobot dataset episode in DIR (for SmolVLA); "
                        "appends if DIR already holds a dataset")
    u.add_argument("--dataset-repo-id", default="local/so100_voice_eval", help="dataset name stored in its metadata")
    u.add_argument("--dataset-image-size", default="240x320", help="camera image size HxW in the dataset")
    u.add_argument("--dataset-success-only", action="store_true",
                   help="save only commands whose block ended on the expected plate")
    a = ap.parse_args()
    {"make": cmd_make, "record": cmd_record, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
