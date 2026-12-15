# SO-ARM100 pick and place: simulation + LeRobot + vision, LLM and voice

A simulated SO-ARM100 arm, controlled through LeRobot. A camera-based backend finds the blocks and plates and understands commands like *"pick the rightmost red block and place it on the third plate"*, typed or spoken.

![One spoken command, end to end, fixed cameras](docs/demo.gif)

Video with sound: [docs/demo.mp4](docs/demo.mp4)

The project goes in two steps:

1. [Pick and place with fixed cameras](#1-pick-and-place-with-fixed-cameras): the scene's two cameras at known positions. 97 % of 100 voice commands end with the right block on the right plate.
2. [Pick and place with calibrated cameras](#2-pick-and-place-with-calibrated-cameras): the cameras anywhere, located by the arm itself. 93 % on 100 voice commands, with a harder scene.

## How it works

The SO-ARM100 model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/trs_so_arm100) and is simulated in MuJoCo. The scene has 5 red, blue or yellow blocks of random size (2–3 cm), 3 plates (P1–P3, left to right) and two cameras. LeRobot serves it as a sim robot, so it is driven exactly like a real SO-100.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart LR
    sim["<b>1 · Simulation</b><br/>MuJoCo: SO-ARM100,<br/>blocks, plates, 2 cameras<br/><code>lerobot-env-server</code>"]
    lerobot["<b>2 · LeRobot</b><br/>SimRobot +<br/>inverse kinematics<br/><code>robot_server.py</code>"]
    backend["<b>3 · Backend</b><br/>(voice → Whisper ), (resolver<br/>cameras → YOLO26-seg → 3D blocks, plates) <br/>→ LLM Agen<br/><code>perception/backend.py</code>"]
    sim -- "camera frames" --> lerobot
    lerobot -- "camera frames" --> backend
    backend -- "pick/place goal" --> lerobot
    lerobot -- "joint actions" --> sim
```

The arm only moves by what the cameras see, never by the simulator's true positions.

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

## 1. Pick and place with fixed cameras

The simulation renders the scene's fixed front and side cameras, whose positions are known exactly. This is the default: nothing to calibrate.

### Run (three terminals)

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

### Train your own model (optional)

```bash
.venv/bin/python generate_dataset.py --output datasets/so100_instances --episodes 100 --workers 4
.venv/bin/python perception/convert.py --src datasets/so100_instances --out datasets/so100_yolo
.venv/bin/python perception/train.py --model yolo26n-seg.pt --imgsz 480 --train-every 20 --val-every 10 \
    --epochs 30 --batch 8 --device mps --name small_1k          # Linux + NVIDIA: --device 0
```

**The model in use.** The vision model is [Ultralytics YOLO26n-seg](https://docs.ultralytics.com/) (the nano instance-segmentation model, starting from `yolo26n-seg.pt`), fine-tuned on frames rendered by our own simulation. Two checkpoints were trained (only `small_1k` is committed, see `.gitignore`):

| Checkpoint | Trained on | Used for |
|---|---|---|
| `runs/seg/small_1k/weights/best.pt` | the command above: 100 episodes, fixed cameras, every 20th training frame (858 train / 222 val images), 11 of the planned 30 epochs | the part 1 results below |
| `runs/seg/randcam/weights/best.pt` | fine-tuned from `small_1k` on 150 episodes, 70 % of them with random camera positions (1,638 train / 398 val images), 30 epochs ([command](#2-pick-and-place-with-calibrated-cameras)) | **the default**: `perception/backend.py` loads it unless you pass `--weights` or set `WEIGHTS`; the part 2 results |

What it needs:

- **Input:** RGB camera images only, 640 × 480 from the simulation, resized to 480 px inside the model. No depth, no joint angles, no text. The backend runs it on both cameras (`front` and `side`) every look; confidence threshold 0.35.
- **Output:** one mask per object, in 5 classes: `block`, `plate`, `gripper_empty`, `gripper_holding`, `arm`. Colour is not a class: it is read from the pixels inside each mask. The 3D position and size of each block come from combining the masks of both cameras with the known (or calibrated) camera poses, not from the model.
- **Speed:** median 0.1–0.3 s per look for both cameras on an Apple Silicon Mac (vision row of the result tables).

Scores of the model alone (mask and box mAP, the standard COCO detection metric):

| Checkpoint | Split | Mask mAP50 | Mask mAP50-95 | Box mAP50 | Box mAP50-95 |
|---|---|---|---|---|---|
| `randcam` | held-out test split, 10,158 images from 15 unseen episodes, from `runs/seg/randcam/test_metrics.json` | 0.960 | 0.699 | 0.963 | 0.843 |
| `small_1k` | validation split, last epoch of `runs/seg/small_1k/results.csv`; this run has no test-split score | 0.982 | 0.792 | 0.981 | 0.886 |

Mask mAP50-95 per class for `randcam` on the test split: block 0.51, plate 0.68, gripper_empty 0.70, gripper_holding 0.68, arm 0.93. Blocks score lowest because they are small, so a few pixels of mask edge cost a lot of overlap; in the full task this still gives a median block position error of 1.3–2.2 mm. The end-to-end scores (97 % with fixed cameras, 93 % with calibrated cameras) are in the result tables of parts 1 and 2.

### Evaluate end to end (100 voice commands)

```bash
.venv/bin/python perception/eval_voice.py make --n 100     # layouts + sentences + expected result + audio
.venv/bin/python perception/eval_voice.py record           # optional: record the commands in your own voice

# full workflow: start terminals 1 and 2 from "Run" (leave out --viewer for speed), then in terminal 3:
.venv/bin/python perception/eval_voice.py run --robot-url http://127.0.0.1:8765 --device mps
# or all in one process, without the servers:
.venv/bin/python perception/eval_voice.py run --device mps
```

Writes `eval/voice100/results/<date>/results.csv` and `summary.md`.

**Results** (fixed cameras, vision model `runs/seg/small_1k`, measured before blocks got random sizes, with 2.5 cm cubes. 100 voice commands in 7 voices, 50 unseen layouts, full three-part workflow on an Apple Silicon Mac; [summary](eval/voice100/results/20261212_203056/summary.md), [all rows](eval/voice100/results/20261212_203056/results.csv)):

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

## 2. Pick and place with calibrated cameras

![One spoken command, end to end, calibrated cameras](docs/demo_calibrated.gif)

Video with sound: [docs/demo_calibrated.mp4](docs/demo_calibrated.mp4)

The same pipeline, but the cameras can stand anywhere around the table. The arm locates them itself, with no
marker: it visits 25 poses, YOLO finds the gripper in each camera, and each camera's pose relative to the robot
base is solved (`perception/calibrate.py`). Sim accuracy: about 4 mm / 0.4 degrees per camera.

### Choosing the camera layout (`SO100_CAMERAS`)

Set it in front of the command that runs the simulation (terminal 1, or `robot_server.py` without `--endpoint`):

| Value | Cameras |
|---|---|
| not set | the scene's fixed front and side cameras (default, unchanged) |
| `random:7` | a random layout from seed 7: the same positions on every start; change the number for another layout |
| `random` | a new random layout on every start |
| `cams.json` | your own positions: `{"front": {"pos": [x, y, z], "look_at": [x, y, z]}, "side": {...}}` (m, base frame, optional `"roll_deg"`) |

On start the simulator prints where the cameras went, e.g. `cameras moved (random:42): front at [...] cm, side at
[...] cm, 117 deg apart`. Random layouts always follow the rules at the top of `camera_placement.py`: both cameras
see the whole setup (pick zone, plates, arm base and reach) fully in the picture, they are at least 90 degrees
apart around the table, 0.70-0.90 m from the middle of the setup and 25-60 degrees above it. The simulator, the
dataset generator and the calibration test all use these rules.

### Run: calibrate once, then use the file

Pick one layout, calibrate it once, and reuse the calibration file. Name the file after the layout.

```bash
# terminal 1: simulation with layout 7
SO100_CAMERAS=random:7 SO100_EPISODE_LENGTH=100000000 .venv/bin/lerobot-env-server --envhub="$PWD" --trust_remote_code=true
# terminal 2: robot server as usual (restart it after updating the code: it needs /move_joints)
.venv/bin/python .venv/bin/mjpython robot_server.py --endpoint tcp/127.0.0.1:7448 --seed 1 --viewer
# terminal 3: calibrate once (the arm moves through 25 poses, ~1 min; keep the table clear) ...
.venv/bin/python perception/calibrate.py --out calibration_cam7.json
# ... then use the file everywhere the cameras are used
.venv/bin/python perception/backend.py --calibration calibration_cam7.json
.venv/bin/python perception/eval_voice.py run --robot-url http://127.0.0.1:8765 --device mps --calibration calibration_cam7.json
.venv/bin/python perception/record_demo.py --robot-url http://127.0.0.1:8765 --calibration calibration_cam7.json
```

To switch layouts: change the seed (e.g. `random:42`), restart terminal 1, and calibrate again
(`--out calibration_cam42.json`). A calibration file only fits the layout it was made with. Without
`--calibration` every script uses the fixed scene cameras. The calibration also works with the fixed cameras:
start terminal 1 without `SO100_CAMERAS` and run calibrate.py as above. Check the `rms_px` values in the
calibration file: a few pixels is good; a camera missing from the file was not solved (too few gripper sightings).

Test without the servers (random layouts, reports camera and block errors):
`.venv/bin/python perception/test_calibration.py --trials 3` (add `--detector yolo --weights ...` for one model).

### Training data with random cameras

YOLO was trained on the fixed views, so from new angles and farther away it finds the gripper less often.
`--random-cameras 0.7` gives 70% of the episodes a random layout (same rules as above); the rest keep the fixed views:
```bash
.venv/bin/python generate_dataset.py --output datasets/so100_randcam --episodes 150 --workers 4 --random-cameras 0.7
.venv/bin/python perception/convert.py --src datasets/so100_randcam --out datasets/so100_yolo_randcam
.venv/bin/python perception/train.py --data datasets/so100_yolo_randcam/data.yaml --model runs/seg/small_1k/weights/best.pt \
    --imgsz 480 --train-every 20 --val-every 10 --epochs 30 --batch 8 --device mps --name randcam
.venv/bin/python perception/test_calibration.py --trials 5 --detector yolo --weights runs/seg/randcam/weights/best.pt
```
Try `--episodes 5` first; running it again adds episodes to the same folder.

### Evaluate with calibrated cameras

```bash
# test set (layouts + sentences + audio), once
.venv/bin/python perception/eval_voice.py make --n 100 --dir eval/voice100_cam7
# terminal 1 with the layout, terminal 2 as usual, calibration_cam7.json made once (see "Run" above):
SO100_CAMERAS=random:7 SO100_EPISODE_LENGTH=100000000 .venv/bin/lerobot-env-server --envhub="$PWD" --trust_remote_code=true
.venv/bin/python perception/eval_voice.py run --dir eval/voice100_cam7 --robot-url http://127.0.0.1:8765 --device mps \
    --calibration calibration_cam7.json --weights runs/seg/randcam/weights/best.pt
# or all in one process, calibrating automatically first (the arm visits 25 poses, ~1 min; saved in the results folder)
SO100_CAMERAS=random:7 .venv/bin/python perception/eval_voice.py run --dir eval/voice100_cam7 --device mps \
    --calibration auto --weights runs/seg/randcam/weights/best.pt
# (--calibration auto also works with --robot-url; a saved file works in both modes)
```

**Results** (100 voice commands in 7 voices, 50 unseen layouts, full three-part workflow on an Apple Silicon Mac. Cameras moved to layout `random:7` and located by the arm with `calibration_cam7.json`; vision model `runs/seg/randcam/weights/best.pt`, trained with random camera layouts. Files: [summary](eval/voice100_gap/results/20261213_140331/summary.md), [summary.json](eval/voice100_gap/results/20261213_140331/summary.json), [all rows](eval/voice100_gap/results/20261213_140331/results.csv)):

| Stage | Result |
|---|---|
| **End result: right block resting on the right plate** | **93 %** |
| Speech (Whisper small): word error rate | 0.4 % (exact transcript 98 %) |
| Understanding (LLM qwen3:4b + resolver), exact sentence / transcript | 100 % / 100 % |
| Vision: target block position / size error | median 2.2 mm / 1.3 mm |
| Robot: pick / place success | 93 % / 100 % |
| Final position error (block centre to plate centre) | median 3.2 mm |
| Time per command: speech / vision / LLM / motion / total | 0.95 / 0.3 / 6.4 / 7.0 / 23.4 s (median) |

All 7 failures were missed grasps. Speech, the LLM and the resolver picked the right block and plate in all 100 commands, and every block that was picked up landed on the right plate. In 6 of the 7, vision had the block within 4 mm; in one (seed 1014) it was 40 mm off.

## Why a modular pipeline instead of a VLA

A vision-language-action model (VLA) such as [SmolVLA](https://huggingface.co/docs/lerobot/smolvla) does everything in one network: camera frames, joint angles and the sentence go in, joint actions come out. This project splits the job instead: Whisper for speech, a small LLM for the sentence, YOLO26n-seg plus two-camera geometry for where things are, and inverse kinematics for the motion. We tried both on the same simulated arm.

| | This pipeline | SmolVLA (fine-tuned here) |
|---|---|---|
| Right block on the right plate | **97 %** of 100 voice commands (38 of 39 on the commands a VLA can be asked, without "block 3" / "plate 2") | **10 %** (1 of 10 commands, typed sentences, unseen layouts) |
| Moved a block it was not asked to move | not measured | 3 of 10 commands |
| Final position error | median 2.9 mm | median 12.5 mm |
| Time per command (median) | 11.9 s | 43.6 s (4 of 10 timed out instead of finishing) |
| Training data | 100 simulated episodes, 858 labelled images | 400 demonstrations, 97,200 frames |
| Training time on the Mac | about 1 h (vision model `small_1k` only) | about 11 h (12,500 steps, batch 8) |
| Model size on disk | 6.6 MB vision model + off-the-shelf Whisper small and qwen3:4b (about 2.5 GB) | 869 MB checkpoint |
| New scene (cameras moved) | still 93 %, after the arm calibrates the cameras by itself ([part 2](#2-pick-and-place-with-calibrated-cameras)) | needs new demonstrations and retraining |

The pipeline numbers come from `eval/voice100` and `eval/voice100_gap`; the SmolVLA numbers from `eval/voice100_visible/results/smolvla_20261214_084639`.

Why the pipeline does better here:

- **Each part can be checked on its own.** Every command reports speech error, what the LLM understood, the vision error in mm and whether the grasp worked. When something fails you know which part failed: in part 1 the LLM was right every time and the 3 failures came from block numbering; in part 2 all 7 failures were missed grasps. A VLA gives one success rate and no reason.
- **Exact geometry where it matters.** The arm moves to a 3D position measured from two cameras (median error 1.3–2.2 mm) and reached with inverse kinematics. A VLA has to learn this mapping from demonstrations, and with 400 of them its blocks ended a median 12.5 mm from the plate centre, and it missed 9 of 10 commands.
- **Language without training.** The LLM understands sentences it was never trained on ("the second block from the left") and can ask back when a command is unclear. SmolVLA saw 259 different sentences across 400 demos, so each wording has only a handful of examples; in 3 of 10 commands it moved a block it was not asked to move.
- **Little data and compute.** Only the vision model is trained, from simulated images labelled automatically. A VLA needs many demonstrations of the whole task and much more GPU time; typical SmolVLA fine-tunes use more than 10 times the training we could run on a Mac.
- **Safe to change.** A new camera position is handled by calibration, a new object colour by the colour names, a new phrasing by the LLM. For a VLA each of these means new data and retraining.

To be fair to SmolVLA: it was trained with far less compute than usual and scored on only 10 commands, so 10 % shows where this run stands, not the best a VLA can do. A VLA is the better fit for skills that are hard to write down as geometry, such as folding cloth or pouring, and it needs no hand-built parts. For picking known objects and placing them where a sentence says, the modular pipeline is more accurate, faster, cheaper to train and easier to debug.

<!-- SmolVLA: hidden for now (work in progress). Remove this comment line and the closing one to show it again.

## SmolVLA: a second, end-to-end policy (optional)

Next to the pipeline (Whisper, LLM, vision, scripted motion), `perception/smolvla.py` fine-tunes [SmolVLA](https://huggingface.co/docs/lerobot/smolvla): camera frames + joint angles + the sentence go in, joint actions come out, 25 times a second, through the same LeRobot robot. Install its extras once: `.venv/bin/pip install 'lerobot[smolvla,training]==0.7.1'`.

**Cameras.** SmolVLA sees two fixed cameras: **front** (its camera1) and a **wrist** camera on the gripper looking along the jaws (camera2). The wrist camera is opt-in (`SO100_WRIST_CAMERA=1`), so the rest of the project still renders only front and side; `smolvla.py` turns it on itself. The SmolVLA data and model use the old pale plate colours (`SO100_PASTEL_PLATES=1`, which `smolvla.py` sets itself; the rest of the project now uses strong colours). Keep the same cameras and colours for data, training and evaluation (an `SO100_CAMERAS` set in the shell is ignored; `--cameras` overrides).

**Wording.** SmolVLA only gets what it can see in the images: colour, leftmost/rightmost, nearest/farthest, second from the left/right, first/second/third/last plate. "Block 3" / "plate 2" are numbers that exist only inside the pipeline, so they are left out of SmolVLA data and evaluation.

### 1. Make training data

```bash
# fast: no speech, LLM or vision. Random block layouts from seed 5000 (the test set uses 1000+, so it stays unseen),
# template sentences, the scripted arm does each command from the true block positions.
.venv/bin/python perception/smolvla.py data --n 400 --seed-start 5000      # -> datasets/so100_smolvla
```
Each command is one LeRobot episode (its own parquet and mp4 files, readable after every command): `observation.images.front` / `.wrist` (240x320 video), `observation.state` (6 joints), `action` (6 joint targets), the sentence as the task. Only successful commands are kept (`--keep-failed` keeps all). Running again appends; a stopped run keeps every finished episode.

You can also record the real eval runs (Whisper + LLM + vision driving the arm) with `eval_voice.py run --dataset datasets/so100_voice_eval`; `--dataset-success-only` keeps only commands that ended on the right plate, and each result is in `meta/eval_episodes.jsonl`.

### 2. Train

On a Mac (Apple GPU, `mps`): batch 8, 5,000 steps, a checkpoint every 1,000 steps (`--save-freq`):
```bash
.venv/bin/python perception/smolvla.py train --success-only        # --dry-run prints the lerobot-train command
.venv/bin/python perception/smolvla.py train --resume              # continue a stopped run from its last checkpoint
```
Checkpoints go to `outputs/smolvla_so100/checkpoints/<step>/pretrained_model`, and `checkpoints/last` points at the newest one. On an NVIDIA GPU the defaults are batch 32, 20,000 steps. No NVIDIA GPU? Zip `datasets/so100_smolvla`, put it on Google Drive and run `docs/train_smolvla_colab.ipynb` on Colab (GPU runtime); it streams the training log, saves to Drive and ends with the steps to copy the model back into `outputs/smolvla_so100/`. On Kaggle (free T4/P100, about 30 GPU hours a week), upload the zip as a private dataset and run `docs/train_smolvla_kaggle.ipynb` with *Save Version → Save & Run All*; the steps are at its top, and it resumes when you add its previous output as input.

### Simple task: one block, one plate, one sentence

`--single COLOUR` makes the easiest version of the task, to check that SmolVLA learns at all before the harder sets: one block of that colour (`SO100_N_BLOCKS=1`, `SO100_BLOCK_COLOUR`) at a random place in the pick zone (a new place and size every layout seed), only that colour's plate on the table (`SO100_PLATES`, the other pads are hidden) and the same sentence every episode, "Put the red block on the red plate." `smolvla.py` sets those variables itself.
```bash
.venv/bin/python perception/smolvla.py data --single red --n 200 --dataset datasets/so100_smolvla_single_red --repo-id local/so100_smolvla_single_red   # ~8.5 s per episode, ~30 min
.venv/bin/python perception/smolvla.py train --success-only --dataset datasets/so100_smolvla_single_red --output-dir outputs/smolvla_single_red --steps 10000
.venv/bin/python perception/smolvla.py run --single red --policy outputs/smolvla_single_red/checkpoints/last/pretrained_model
.venv/bin/python perception/smolvla.py eval-single --single red --n 50 --policy outputs/smolvla_single_red/checkpoints/last/pretrained_model
```
Same lessons as the other runs: keep `--n-action-steps 10` (re-plan every 10 actions, the default) and train well past the Mac default of 5,000 steps (the colour run used 12,500). `eval-single` uses layout seeds from 90000, which the data never saw, and prints the success rate. With `--robot-url`, start the simulation terminal with `SO100_N_BLOCKS=1 SO100_BLOCK_COLOUR=red SO100_PLATES=A` as well.

### 3. Evaluate and compare with the pipeline

```bash
.venv/bin/python perception/smolvla.py testset --n 100                      # spoken test set, visible wording -> eval/voice100_visible
.venv/bin/python perception/smolvla.py eval --limit 4                       # quick check
.venv/bin/python perception/smolvla.py eval                                 # all of it
.venv/bin/python perception/eval_voice.py run --device mps --dir eval/voice100_visible   # the pipeline on the same commands
.venv/bin/python perception/smolvla.py eval --compare eval/voice100_visible/results/<pipeline run>
```
Success is the same as in `eval_voice.py`: the expected block ends up resting on the expected plate (its xy over that plate, height below 8 cm). It also reports how often SmolVLA moved a block it was not asked to move. SmolVLA hears Whisper's transcript (`--exact-text` gives it the written sentence). An episode ends when the arm returns home with the gripper open, or after 30 s. Results go to `results/smolvla_<date>/` (results.csv, summary.json, summary.md), and `--compare` adds a side-by-side table on exactly the same commands. On the original `eval/voice100`, only the 39 commands without "block N" / "plate N" are scored (the pipeline gets 97.4 % on those); that set was made with 2.5 cm cubes, so start the simulation with `SO100_FIXED_BLOCKS=1` for it. `eval` stops with a message if the simulator's scene is not the one a test set was made for.

### 4. Use it in the three-terminal workflow

Start terminal 1 with the wrist camera on, and restart terminal 2 after updating the code (it has an `/act` endpoint for policies):
```bash
# 1.
SO100_WRIST_CAMERA=1 SO100_PASTEL_PLATES=1 SO100_EPISODE_LENGTH=100000000 .venv/bin/lerobot-env-server --envhub="$PWD" --trust_remote_code=true
# 2. as in "Run"
# 3. SmolVLA instead of the backend: speak (or --text) and it drives the arm
.venv/bin/python perception/smolvla.py run --voice --robot-url http://127.0.0.1:8765
.venv/bin/python perception/smolvla.py run --text "put the leftmost blue block on the second plate" --robot-url http://127.0.0.1:8765
```
`run` opens a Rerun window: the front and gripper camera as SmolVLA sees them, the command, and per joint SmolVLA's action against the measured position (`--view none` turns it off). Without `--robot-url` everything runs in one process. `--policy` picks another checkpoint (default `outputs/smolvla_so100/checkpoints/last/pretrained_model`).

-->

## Record a demo video

With terminals 1 and 2 running (see "Run"):
```bash
.venv/bin/python perception/record_demo.py --robot-url http://127.0.0.1:8765 --seed 1000 --speak \
    --text "Pick the rightmost red block and place it on the third plate"
```
It writes `docs/demo.mp4`, which starts with the spoken command as sound, and a silent `docs/demo.gif` (shown at the top of this README): the cameras with detections and a caption for each stage (heard, LLM JSON, plan, LeRobot motion, result). If it prints "no move", try another `--seed` or sentence.

Calibrated cameras (terminal 1 started with `SO100_CAMERAS=random:7`): add `--calibration calibration_cam7.json --weights runs/seg/randcam/weights/best.pt --out docs/demo_calibrated.mp4`; it writes `docs/demo_calibrated.gif` next to it (shown in part 2).

<!-- SmolVLA demo video: hidden for now (work in progress).

SmolVLA version (it drives the arm itself; needs a trained checkpoint and, with `--robot-url`, terminal 1 started with `SO100_WRIST_CAMERA=1 SO100_PASTEL_PLATES=1`):
```bash
.venv/bin/python perception/record_demo_smolvla.py --seed 2024 --speak --text "put the red block on the first plate"
.venv/bin/python perception/record_demo_smolvla.py --seed 2024 --audio my_command.wav      # your own recording
```
It writes `docs/demo_smolvla.mp4`: front and gripper camera side by side, with a caption for each stage (heard by Whisper, what SmolVLA gets, driving with step count and gripper opening, result), and the command as sound. `--policy` picks a checkpoint, `--robot-url http://127.0.0.1:8765` uses terminals 1 and 2.

-->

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

The backend (voice, LLM, resolver, IDs) and the HTTP API stay the same. `robot_server.py` keeps its job: it turns goals into joint actions with the SO follower names, in degrees and gripper %. Because the arm is driven through LeRobot, the switch is mostly configuration: replace the sim robot with LeRobot's `so100_follower` and its cameras, and the rest of the code stays as it is. What changes:

| Topic | In this simulation | On the real robot |
|---|---|---|
| Part 1 + 2 | `lerobot-env-server` + LeRobot `SimRobot` | No sim server: `make_robot()` returns LeRobot's `so100_follower` (USB, Feetech servos) plus two real cameras. Run `lerobot-calibrate` first. |
| Joint angles | Exactly the MuJoCo model; 0° is the model's zero | Each servo has an offset and sometimes a flipped sign. Match the calibrated zero and directions to the MuJoCo model, or IK targets are wrong. 1° of joint error moves the gripper by up to ~8 mm. |
| Camera calibration | Exact, read from the MuJoCo cameras | Measure each camera's intrinsics (checkerboard) and its pose relative to the robot base (ArUco board or hand-eye). Two-view 3D depends on it. Trigger both cameras together; a time offset turns into position error. |
| Vision model | Trained on sim renders only: perfect masks, clean colours | Sim-to-real gap: lighting, shadows, reflections, real block colours and wear. Add a few hundred labelled real images, or retrain with randomised lighting and textures. Re-tune the hue thresholds for colour names. Use a larger model than the sim's YOLO26n-seg, e.g. YOLO26m-seg, or Grounding DINO / a vision-language model (Qwen2.5-VL) that names objects and colours from text. |
| Language model | qwen3:4b, run locally | A larger LLM (e.g. qwen3:14b or a cloud model) handles vaguer and more complex commands better, at the cost of speed. |
| Block size | Random length x width x height per block (2.0-3.0 x 2.0-3.0 x 1.6-2.5 cm) in training data, live scene and evaluation. Vision estimates each block's size from the two masks. The true size is known for scoring. | The same size estimate works, but there is no true size to check it against, and real edges are rounded and less sharp in the masks. |
| Grasp | MuJoCo friction; the jaw holds whatever it closes on | Slip, compliant jaws, servo current limits. Keep the camera check after lifting, and add the gripper position (jaw stopped before fully closed = holding). |
| Timing | The sim waits for each `send_action` | The arm moves in real time. Keep the 25 Hz loop steady, and expect USB and camera latency and motion blur while moving. |
| Truth and evaluation | `env_state` gives true positions: "vision error" and automatic scoring | No true positions. Score by hand, or with markers (AprilTags) and an extra top camera. |
| Reset | `--seed` rebuilds a layout instantly | A person places the blocks. Repeatable layouts need a printed template. |
| Safety | Nothing can break | Workspace and speed limits (LeRobot `max_relative_target`), an emergency stop, no people in reach, and slow first runs with `--yes` off. |

