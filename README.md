# SO-ARM100 pick and place: simulation + LeRobot + vision, LLM and voice

A simulated SO-ARM100 arm, controlled through LeRobot. A camera-based backend finds the blocks and plates and understands commands like *"pick the rightmost red block and place it on the third plate"*, typed or spoken.

![One spoken command, end to end](docs/demo.gif)

## How it works

The SO-ARM100 model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/trs_so_arm100) and is simulated in MuJoCo. The scene has 5 red, blue or yellow blocks of random size (2–3 cm), 3 plates (P1–P3, left to right) and two cameras. LeRobot serves it as a sim robot, so it is driven exactly like a real SO-100.

```text
1. Simulation   MuJoCo: SO-ARM100, blocks, plates, 2 cameras        lerobot-env-server
                    ^ joint actions             | camera frames
2. LeRobot      SimRobot + inverse kinematics                       robot_server.py
                    ^ pick/place goal           | camera frames
3. Backend      voice -> Whisper -> LLM -> resolver                 perception/backend.py
                cameras -> YOLO26-seg -> 3D blocks and plates
```

The arm only moves by what the cameras see, never by the simulator's true positions.

To place the cameras anywhere, the arm can calibrate them: see [camera calibration](README_calibration.md).

## Setup (macOS or Linux, once)

```bash
# system packages
brew install python@3.12 ffmpeg                                                    # macOS
sudo apt install -y python3.12 python3.12-venv libgl1 libegl1 libosmesa6 ffmpeg libportaudio2   # Linux

# project
git clone https://github.com/<your-user>/<this-repo>.git so100 && cd so100
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# local LLM, for sentence commands (macOS: install the app from https://ollama.com instead of curl)
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3:4b
```

The robot model (`menagerie/`) and the trained vision model (`runs/seg/small_1k/weights/best.pt`) are in the repo.

## Run (three terminals)

```bash
# 1. simulation
SO100_EPISODE_LENGTH=100000000 .venv/bin/lerobot-env-server --envhub="$PWD" --trust_remote_code=true

# 2. LeRobot (MuJoCo window shows the arm)
.venv/bin/python .venv/bin/mjpython robot_server.py --endpoint tcp/127.0.0.1:7448 --seed 1 --viewer   # macOS
.venv/bin/python robot_server.py --endpoint tcp/127.0.0.1:7448 --seed 1 --viewer                      # Linux

# 3. backend (live camera view in Rerun)
.venv/bin/python perception/backend.py            # add --voice to speak
.venv/bin/python perception/backend.py --yes      # do sentence/voice commands without asking "Go ahead? [Y/n]"
```

Type in terminal 3:

| Command | Does |
|---|---|
| `2 1` | block B2 onto plate P1 |
| `pick the rightmost red block and place it on the third plate` | sentence (local LLM) |
| Enter, speak, Enter | voice (with `--voice`) |
| `l` / `h` / `q` | list, home, quit |

Terminal 2 prints every LeRobot `send_action` and observation; add `--rerun` there to plot commanded vs measured joints.

## Train your own model (optional)

```bash
.venv/bin/python generate_dataset.py --output datasets/so100_instances --episodes 100 --workers 4
.venv/bin/python perception/convert.py --src datasets/so100_instances --out datasets/so100_yolo
.venv/bin/python perception/train.py --model yolo26n-seg.pt --imgsz 480 --train-every 20 --val-every 10 \
    --epochs 30 --batch 8 --device mps --name small_1k          # Linux + NVIDIA: --device 0
```

## Evaluate end to end (100 spoken commands)

```bash
.venv/bin/python perception/eval_voice.py make --n 100     # layouts + sentences + expected result + TTS audio
.venv/bin/python perception/eval_voice.py record           # optional: your own voice instead of TTS

# full workflow: start terminals 1 and 2 from "Run" (leave out --viewer for speed), then in terminal 3:
.venv/bin/python perception/eval_voice.py run --robot-url http://127.0.0.1:8765 --device mps
# or all in one process, without the servers:
.venv/bin/python perception/eval_voice.py run --device mps
```

Writes `eval/voice100/results/<date>/results.csv` and `summary.md`. Linux TTS: `sudo apt install espeak-ng`.

**Results** (measured before blocks got random sizes, with 2.5 cm cubes; re-run `make` and `run` for the random-size scene. 100 spoken commands, 7 TTS voices, 50 unseen layouts, full three-part workflow on an Apple Silicon Mac; [summary](eval/voice100/results/20261212_203056/summary.md), [all rows](eval/voice100/results/20261212_203056/results.csv)):

| Stage | Result |
|---|---|
| **End result: right block resting on the right plate** | **97 %** |
| Speech (Whisper small): word error rate | 0.8 % |
| Understanding (LLM qwen3:4b + resolver), exact sentence / transcript | 97 % / 97 % |
| Vision: target block position error | median 1.3 mm |
| Robot: pick / place success | 99 % / 100 % |
| Final position error (block centre to plate centre) | median 2.9 mm |
| Time per command: speech / vision / LLM / motion / total | 0.3 / 0.1 / 2.6 / 4.7 / 11.9 s (median) |

The 3 failures were not speech or LLM errors: the LLM's JSON was right every time. Two were commands by block number ("block 5"), where the camera numbering differed from the true left-to-right order, and one was "the second block from the left" with two blocks almost level, so the system asked back instead of guessing.

## Record a demo video

With terminals 1 and 2 running (see "Run"):
```bash
.venv/bin/python perception/record_demo.py --robot-url http://127.0.0.1:8765 --seed 1000 --speak \
    --text "Pick the rightmost red block and place it on the third plate"
```
It writes `docs/demo.mp4`, which starts with the spoken command as sound, and a silent `docs/demo.gif` (shown at the top of this README): the cameras with detections and a caption for each stage (heard, LLM JSON, plan, LeRobot motion, result). If it prints "no move", try another `--seed` or sentence.

## Linux notes

- No screen (SSH or server): `export MUJOCO_GL=egl` and leave out `--viewer`.
- Voice uses faster-whisper on Linux and mlx-whisper on Apple Silicon. Both install from `requirements.txt`.

## Troubleshooting

| Problem | Fix |
|---|---|
| Terminal 2 hangs at "connecting" | Start terminal 1 first. |
| Backend: `cannot reach the robot server` | Wait for "robot server ready" in terminal 2. |
| `language commands off` | Start Ollama, then `ollama pull qwen3:4b`. |
| Voice hears nothing | Allow microphone access for the terminal (macOS), then check with `.venv/bin/python perception/voice.py --meter 5`. |
| No MuJoCo window on macOS | Start it through `mjpython` as shown, or leave out `--viewer`. |

## From simulation to the real SO-ARM100

The backend (voice, LLM, resolver, IDs) and the HTTP API stay the same. `robot_server.py` keeps its job: it turns goals into joint actions with the SO follower names, in degrees and gripper %. What changes:

| Topic | In this simulation | On the real robot |
|---|---|---|
| Part 1 + 2 | `lerobot-env-server` + LeRobot `SimRobot` | No sim server: `make_robot()` returns LeRobot's `so100_follower` (USB, Feetech servos) plus two real cameras. Run `lerobot-calibrate` first. |
| Joint angles | Exactly the MuJoCo model; 0° is the model's zero | Each servo has an offset and sometimes a flipped sign. Match the calibrated zero and directions to the MuJoCo model, or IK targets are wrong. 1° of joint error moves the gripper by up to ~8 mm. |
| Camera calibration | Exact, read from the MuJoCo cameras | Measure each camera's intrinsics (checkerboard) and its pose relative to the robot base (ArUco board or hand-eye). Two-view 3D depends on it. Trigger both cameras together; a time offset turns into position error. |
| Vision model | Trained on sim renders only: perfect masks, clean colours | Sim-to-real gap: lighting, shadows, reflections, real block colours and wear. Add a few hundred labelled real images, or retrain with randomised lighting and textures. Re-tune the hue thresholds for colour names. |
| Block size | Random length x width x height per block (2.0-3.0 x 2.0-3.0 x 1.6-2.5 cm) in training data, live scene and evaluation. Vision estimates each block's size from the two masks. The true size is known for scoring. | The same size estimate works, but there is no true size to check it against, and real edges are rounded and less sharp in the masks. |
| Grasp | MuJoCo friction; the jaw holds whatever it closes on | Slip, compliant jaws, servo current limits. Keep the camera check after lifting, and add the gripper position (jaw stopped before fully closed = holding). |
| Timing | The sim waits for each `send_action` | The arm moves in real time. Keep the 25 Hz loop steady, and expect USB and camera latency and motion blur while moving. |
| Truth and evaluation | `env_state` gives true positions: "vision error" and automatic scoring | No true positions. Score by hand, or with markers (AprilTags) and an extra top camera. |
| Reset | `--seed` rebuilds a layout instantly | A person places the blocks. Repeatable layouts need a printed template. |
| Safety | Nothing can break | Workspace and speed limits (LeRobot `max_relative_target`), an emergency stop, no people in reach, and slow first runs with `--yes` off. |

Everything else (each stage on its own, tests, options, the API between the parts) is in [docs/GUIDE.md](docs/GUIDE.md).
