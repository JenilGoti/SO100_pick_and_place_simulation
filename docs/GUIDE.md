# Guide: files, options and checks

The short version is the [README](../README.md). This page has the details. Commands run from the project folder with the one Python 3.12 env `.venv`. On macOS a MuJoCo window needs `.venv/bin/python .venv/bin/mjpython script.py`; on Linux use `.venv/bin/python script.py`.

## Files

| File | Part | Role |
|---|---|---|
| `env.py` | simulation | LeRobot EnvHub env: SO-ARM100 MuJoCo scene, blocks with random length x width x height, stations A/B/C, `front` and `side` cameras. Served by `lerobot-env-server`. `SO100_FIXED_BLOCKS=1` gives 2.5 cm cubes. |
| `pick_place.py` | simulation | scene builder, inverse kinematics, grasp choice (also a standalone interactive viewer) |
| `task_config.py` | simulation | object colours, station positions, rules, state layout |
| `menagerie/trs_so_arm100/` | simulation | SO-ARM100 model from MuJoCo Menagerie (Apache-2.0) |
| `robot_server.py` | LeRobot | LeRobot `SimRobot` connected to the sim; turns goals into joint actions; HTTP API for the backend |
| `sorter.py`, `arm_skills.py` | LeRobot | smooth joint-space moves at 25 Hz, pick / place / put back / home |
| `sort_objects.py`, `objects.py` | LeRobot | `make_robot()` helper; automatic colour sorting from simulator truth (a LeRobot check without vision) |
| `live_view.py` | LeRobot | MuJoCo window that mirrors the robot (`--viewer`) |
| `perception/backend.py` | backend | starts `pick_place_vision.py` against the robot server |
| `perception/pick_place_vision.py` | backend | live view, block/plate list, typed / sentence / voice commands, executes plans |
| `perception/vision_source.py`, `localize.py`, `predict_video.py` | backend | YOLO26-seg masks, colour naming, two-camera 3D position, yaw and size of each block, plates, stable IDs (B1, P1) |
| `perception/scene.py`, `command_schema.py`, `llm_parser.py`, `resolver.py` | backend | scene facts, JSON schema, Ollama call, deterministic choice of block and plate |
| `perception/voice.py` | backend | push-to-talk microphone and local Whisper (mlx-whisper / faster-whisper) |
| `perception/platform_util.py` | all | device choice (CUDA / MPS / CPU), headless rendering on Linux |
| `generate_dataset.py`, `perception/convert.py`, `perception/train.py` | training | sim dataset with masks, YOLO-seg labels, training |
| `perception/test_resolver.py` | tests | resolver logic without the LLM (30 cases) |
| `perception/eval_voice.py` | evaluation | 100 spoken commands end to end |
| `perception/record_demo.py` | demo | video of one command with captions and sound |

## How the three parts talk

```text
lerobot-env-server (tcp 7448)  <-- LeRobot link -->  robot_server.py (http 8765)  <-- HTTP -->  backend
```

`robot_server.py` API: `GET /health`, `GET /observation` (npz: `cam_front`, `cam_side`, `joints`, `env_state`), `GET /state` (joints, grasp point), `POST /pick {position, yaw}`, `POST /place {held_position, held_half_z, grasp_yaw, xy, surface_z}`, `POST /put_back {position, grasp_yaw}`, `POST /open`, `POST /home`, `POST /reset {seed}`. Motions block until done; one at a time (HTTP 409 when busy). `env_state` is the simulator truth; the backend only prints it as "vision error" and never moves by it.

## Options

`robot_server.py`: `--endpoint tcp/127.0.0.1:7448` (leave out to run the sim inside), `--seed N`, `--viewer`, `--rerun` (plot commanded vs measured joints), `--print-every N` (log every Nth `send_action`, 0 = off), `--host 0.0.0.0 --port 8765` (backend on another machine).

`perception/backend.py` (and `pick_place_vision.py`): `--robot-url URL` (default `http://127.0.0.1:8765` or `$ROBOT_URL`), `--weights` (default `$WEIGHTS` or `runs/seg/small_1k/weights/best.pt`), `--device mps|0|cpu`, `--model qwen3:4b`, `--no-llm`, `--yes` (no "Go ahead?"), `--voice`, `--whisper tiny|base|small|turbo`, `--mic N`, `--view rerun|matplotlib|none`, `--video run.mp4`.

Commands in the backend: `2 1` (B2 onto P1), `2 A` (onto station A), a sentence, Enter on an empty line for voice, `l` list, `h` home, `q` quit. "Third plate" means third from the left; "plate 3" means the plate labelled P3. If it asks "which one?", answer `B1`, `the left one`, `front` or `any`.

## Check each part on its own

```bash
# simulation + kinematics, no window: 5 pick-and-place tasks, all OK
.venv/bin/python pick_place.py --test --seed 1
# LeRobot drives the arm from simulator truth (no vision): expect 5/5 layouts sorted
.venv/bin/python sort_objects.py --no-render --seed 100 --episodes 5
# robot server answering (after terminals 1 and 2 of the README)
curl -s http://127.0.0.1:8765/health
curl -s -X POST http://127.0.0.1:8765/home
# language logic without the LLM: 30/30
.venv/bin/python perception/test_resolver.py
# microphone and Whisper
.venv/bin/python perception/voice.py --list-devices
.venv/bin/python perception/voice.py --meter 5
.venv/bin/python perception/voice.py --save last.wav
# backend without the servers (simulation inside the same process)
.venv/bin/python perception/pick_place_vision.py --weights runs/seg/small_1k/weights/best.pt --seed 1
```

## Training details

```bash
.venv/bin/python generate_dataset.py --output datasets/so100_instances --episodes 100 --workers 4
.venv/bin/python perception/convert.py --src datasets/so100_instances --out datasets/so100_yolo
.venv/bin/python perception/train.py --smoke                       # 5 epochs on 2 % of the data
.venv/bin/python perception/train.py --model yolo26n-seg.pt --imgsz 480 --train-every 20 --val-every 10 \
    --epochs 30 --patience 8 --batch 8 --cache ram --device mps --name small_1k
cat runs/seg/small_1k/test_metrics.json                            # mask mAP on 10 held-out episodes
.venv/bin/python perception/predict_video.py --weights runs/seg/small_1k/weights/best.pt --episode 4
```

- Dataset: each episode has 2 to 6 blocks with random length x width x height (2.0-3.0 x 2.0-3.0 x 1.6-2.5 cm) and colours, and 3 or 4 plates. Masks are 16-bit instance IDs rendered by MuJoCo, so occlusion is exact.
- Labels: classes are block, plate, gripper_empty, gripper_holding and arm. Colour comes from the mask hue, not from the class. The split is by whole episode (80/10/10), and the test episodes are 4, 12, 23, 36, 47, 63, 75, 87, 92 and 94.
- Training: `--train-every N` / `--val-every N` use every Nth frame (fast runs). `--device 0` on NVIDIA. Ultralytics downloads the YOLO26 base weights itself.

## Linux

- Packages: `sudo apt install -y python3.12 python3.12-venv libgl1 libegl1 libglfw3 libosmesa6 ffmpeg libportaudio2` (Ubuntu 22.04: add `ppa:deadsnakes/ppa` for Python 3.12).
- No screen (SSH, server): `export MUJOCO_GL=egl` (or `osmesa` without a GPU), leave out `--viewer`, use `--view none --video run.mp4` in the backend.
- GPU: `--device 0`. Check it with `.venv/bin/python -c "import torch; print(torch.cuda.is_available())"`.
- Voice: faster-whisper (CUDA if available, else CPU). The microphone must be on the machine running the backend.
- Ollama: `curl -fsSL https://ollama.com/install.sh | sh`, then `ollama pull qwen3:4b`.
- Text-to-speech for the evaluation: `sudo apt install espeak-ng`.

## Troubleshooting

| Message | Fix |
|---|---|
| `cannot import name 'EnvClientConfig'` | Old LeRobot / Python 3.11 env: recreate `.venv` with Python 3.12 and `pip install -r requirements.txt`. |
| Terminal 2 hangs at "connecting LeRobot SimRobot" | Start the simulation server first. |
| `cannot reach the robot server` | Wait for "robot server ready" in terminal 2. |
| `robot error: ... episode ended` | Start the simulation with `SO100_EPISODE_LENGTH=100000000` in front, as in the README. |
| `zsh: trace trap` | Use the default `--view rerun` or `--view none`, not `matplotlib`. |
| `language commands off: Cannot reach Ollama` | Start Ollama; `ollama list` should show the model. |
| `(heard nothing)` / `pure silence` | macOS: System Settings > Privacy & Security > Microphone > enable the terminal, restart it. |
| `very quiet` | Wrong input: `voice.py --list-devices`, then `--mic N`. |
| Linux `gladLoadGL error` / EGL errors | `export MUJOCO_GL=egl`, or `osmesa` without a GPU. |
| Linux `PortAudio library not found` | `sudo apt install libportaudio2` |
| No MuJoCo window on macOS | Start through `mjpython` as shown, or leave out `--viewer`. |
