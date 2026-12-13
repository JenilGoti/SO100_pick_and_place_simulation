"""Segment and track blocks, plates, gripper and arm in SO-100 videos.

For every frame it runs the trained YOLO-seg model with a multi-object tracker
(ByteTrack by default), then adds:
  * colour of each block / plate, read from its mask pixels (hue), smoothed per track
  * gripper state (empty / holding), smoothed over a few frames, and which block
    track is the held one (largest overlap with the area between the jaws)

Outputs (in runs/predict/<name>/):
  <cam>_tracked.mp4      annotated video per camera
  side_by_side.mp4       front | side, when both cameras are given
  <cam>_tracks.jsonl     per-frame detections: track id, class, colour, conf, bbox, centroid
  summary.json           counts, and accuracy against ground truth when --episode is used

Examples (run from the project folder):

    # a test episode, both cameras, compared with the simulator's labels
    .venv/bin/python perception/predict_video.py --weights runs/seg/small_1k/weights/best.pt --episode 4

    # any video file
    .venv/bin/python perception/predict_video.py --weights runs/seg/small_1k/weights/best.pt --source my_clip.mp4

    # show a live window while it runs
    .venv/bin/python perception/predict_video.py --weights ... --episode 4 --show
"""

import argparse
from collections import Counter, defaultdict, deque
import json
import os
import sys

import cv2
import numpy as np

CLASSES = ["block", "plate", "gripper_empty", "gripper_holding", "arm"]
DEFAULT_PALETTE = {  # RGB 0..1, same as generate_dataset.py
    "red": (0.90, 0.18, 0.18), "blue": (0.12, 0.35, 0.92), "yellow": (0.96, 0.78, 0.08),
    "green": (0.12, 0.72, 0.28), "orange": (0.96, 0.42, 0.08), "purple": (0.58, 0.22, 0.82),
    "cyan": (0.08, 0.72, 0.78), "pink": (0.94, 0.35, 0.62),
}
CLASS_BGR = {"gripper_empty": (0, 200, 255), "gripper_holding": (0, 0, 255), "arm": (200, 200, 200)}


# ----------------------------------------------------------------------------- colour

class ColourNamer:
    """Nearest palette colour by hue (robust to the scene's shading), with
    saturation used to ignore grey shadow and edge pixels."""

    def __init__(self, palette):
        self.names = list(palette)
        rgb = np.array([palette[n] for n in self.names], dtype=np.float32).reshape(1, -1, 3)
        hsv = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2HSV_FULL)[0].astype(np.float32)
        self.hue = hsv[:, 0] / 255.0 * 360.0
        self.sat = hsv[:, 1] / 255.0
        self.bgr = {n: tuple(int(255 * c) for c in palette[n][::-1]) for n in self.names}

    def __call__(self, frame_bgr, mask):
        px = frame_bgr[mask]
        if len(px) < 5:
            return None
        hsv = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV_FULL).reshape(-1, 3).astype(np.float32)
        good = hsv[:, 1] > 60                 # drop greyish shadow / anti-aliased edge pixels
        if good.sum() >= 5:
            hsv = hsv[good]
        ang = hsv[:, 0] / 255.0 * 2 * np.pi    # circular mean of hue
        hue = (np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) + 360) % 360
        sat = float(np.median(hsv[:, 1])) / 255.0
        d = np.abs(self.hue - hue)
        d = np.minimum(d, 360 - d) + 40 * np.abs(self.sat - sat)   # hue first, saturation as tiebreak
        return self.names[int(np.argmin(d))]


def load_palette(path):
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            labels = json.load(f).get("color_labels")
        if labels:
            return {k: tuple(v) for k, v in labels.items()}
    return DEFAULT_PALETTE


# ----------------------------------------------------------------------------- one camera

class CameraTracker:
    def __init__(self, weights, args, colour_namer, name):
        from ultralytics import YOLO
        self.model = YOLO(weights)          # one model per camera: each keeps its own tracker state
        self.args, self.namer, self.name = args, colour_namer, name
        self.colour_votes = defaultdict(Counter)       # track id -> colour votes
        self.grip_votes = deque(maxlen=args.grip_smooth)
        self.seen_tracks = defaultdict(set)            # class -> track ids seen

    def __call__(self, frame, index):
        a = self.args
        r = self.model.track(frame, persist=True, tracker=a.tracker, conf=a.conf, iou=0.5,
                             imgsz=a.imgsz, device=a.device, retina_masks=True, verbose=False)[0]
        dets = []
        if r.boxes is not None and len(r.boxes):
            cls = r.boxes.cls.int().cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
            xyxy = r.boxes.xyxy.cpu().numpy()
            ids = r.boxes.id.int().cpu().numpy() if r.boxes.id is not None else -np.ones(len(cls), int)
            masks = (r.masks.data.cpu().numpy() > 0.5) if r.masks is not None else None
            for k in range(len(cls)):
                m = masks[k] if masks is not None else None
                if m is not None and m.shape != frame.shape[:2]:
                    m = cv2.resize(m.astype(np.uint8), frame.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
                name = CLASSES[int(cls[k])]
                tid = int(ids[k])
                det = {"track_id": tid, "cls": name, "conf": round(float(conf[k]), 3),
                       "bbox_xyxy": [round(float(v), 1) for v in xyxy[k]], "mask": m}
                if m is not None and m.any():
                    ys, xs = np.nonzero(m)
                    det["centroid_px"] = [round(float(xs.mean()), 1), round(float(ys.mean()), 1)]
                    det["area_px"] = int(m.sum())
                if name in ("block", "plate") and m is not None:
                    c = self.namer(frame, m)
                    if c and tid >= 0:
                        self.colour_votes[tid][c] += 1
                        c = self.colour_votes[tid].most_common(1)[0][0]   # stable colour per track
                    det["color"] = c
                if tid >= 0:
                    self.seen_tracks[name if not name.startswith("gripper") else "gripper"].add(tid)
                dets.append(det)

        # gripper state: best gripper detection, smoothed by majority vote
        grippers = [d for d in dets if d["cls"].startswith("gripper")]
        raw = None
        if grippers:
            g = max(grippers, key=lambda d: d["conf"])
            raw = g["cls"] == "gripper_holding"
            self.grip_votes.append(raw)
        holding = (sum(self.grip_votes) > len(self.grip_votes) / 2) if self.grip_votes else None
        held = None
        if holding and grippers:
            held = self._held_block(g, [d for d in dets if d["cls"] == "block"])
        return {"frame": index, "camera": self.name, "detections": dets,
                "gripper": {"holding": holding, "raw_holding": raw, "held_track_id": held}}

    @staticmethod
    def _held_block(gripper, blocks):
        """Block overlapping the gripper (dilated) the most; falls back to nearest centroid."""
        if not blocks or gripper.get("mask") is None:
            return None
        zone = cv2.dilate(gripper["mask"].astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        best, score = None, 0
        for b in blocks:
            if b.get("mask") is None:
                continue
            s = int(np.logical_and(zone, b["mask"]).sum())
            if s > score:
                best, score = b, s
        if best is None and "centroid_px" in gripper:
            gx, gy = gripper["centroid_px"]
            best = min((b for b in blocks if "centroid_px" in b),
                       key=lambda b: (b["centroid_px"][0] - gx) ** 2 + (b["centroid_px"][1] - gy) ** 2,
                       default=None)
        return best["track_id"] if best else None


# ----------------------------------------------------------------------------- drawing

def draw(frame, result, namer):
    out = frame.copy()
    overlay = frame.copy()
    held = result["gripper"]["held_track_id"]
    for d in result["detections"]:
        m = d.get("mask")
        if d["cls"] in ("block", "plate"):
            colour = namer.bgr.get(d.get("color"), (255, 255, 255))
        else:
            colour = CLASS_BGR[d["cls"]]
        if m is not None:
            overlay[m] = colour
    out = cv2.addWeighted(overlay, 0.45, out, 0.55, 0)
    for d in result["detections"]:
        m = d.get("mask")
        if d["cls"] in ("block", "plate"):
            colour = namer.bgr.get(d.get("color"), (255, 255, 255))
        else:
            colour = CLASS_BGR[d["cls"]]
        if m is not None:
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, (0, 0, 0) if d["cls"] != "arm" else (90, 90, 90), 1)
        if d["cls"] == "arm":
            continue
        x1, y1 = int(d["bbox_xyxy"][0]), int(d["bbox_xyxy"][1])
        tag = {"block": "B", "plate": "P"}.get(d["cls"], "G")
        text = f"{tag}{d['track_id']} {d.get('color') or ''} {d['conf']:.2f}".replace("  ", " ")
        if d["cls"] == "block" and d["track_id"] == held and held is not None:
            text += " HELD"
            cv2.rectangle(out, (x1, y1), (int(d["bbox_xyxy"][2]), int(d["bbox_xyxy"][3])), (0, 0, 255), 2)
        cv2.putText(out, text, (x1, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3)
        cv2.putText(out, text, (x1, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, colour, 1)
    g = result["gripper"]["holding"]
    state = "gripper: ?" if g is None else ("gripper: HOLDING" if g else "gripper: empty")
    n_blocks = sum(d["cls"] == "block" for d in result["detections"])
    banner = f"{result['camera']}  frame {result['frame']}   {state}   blocks {n_blocks}"
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, banner, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 0, 255) if g else (255, 255, 255), 1)
    return out


# ----------------------------------------------------------------------------- ground truth

def load_ground_truth(episode_dir):
    with open(os.path.join(episode_dir, "annotations.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["frame"]: r for r in rows}


def compare(gt_row, result, min_visible_px=200):
    cam = gt_row["cameras"][result["camera"]]
    gt_blocks = [o for o in cam["instances"] if o["category"] == "block" and o["area_pixels"] >= min_visible_px]
    gt_colours = Counter(o["color_name"] for o in gt_blocks)
    pred_blocks = [d for d in result["detections"] if d["cls"] == "block"]
    pred_colours = Counter(d.get("color") for d in pred_blocks)
    return {
        "gripper_gt": bool(gt_row["arm"]["gripper"]["is_holding"]),
        "gripper_pred": result["gripper"]["holding"],
        "blocks_gt": len(gt_blocks),
        "blocks_pred": len(pred_blocks),
        "colours_matched": sum((gt_colours & pred_colours).values()),
    }


def score(rows):
    out = {}
    g = [r for r in rows if r["gripper_pred"] is not None]
    if g:
        tp = sum(r["gripper_gt"] and r["gripper_pred"] for r in g)
        fp = sum((not r["gripper_gt"]) and r["gripper_pred"] for r in g)
        fn = sum(r["gripper_gt"] and not r["gripper_pred"] for r in g)
        out["gripper_accuracy"] = round(sum(r["gripper_gt"] == r["gripper_pred"] for r in g) / len(g), 4)
        out["gripper_holding_precision"] = round(tp / (tp + fp), 4) if tp + fp else None
        out["gripper_holding_recall"] = round(tp / (tp + fn), 4) if tp + fn else None
    out["block_count_exact"] = round(sum(r["blocks_gt"] == r["blocks_pred"] for r in rows) / len(rows), 4)
    total_gt = sum(r["blocks_gt"] for r in rows)
    out["block_colour_recall"] = round(sum(r["colours_matched"] for r in rows) / total_gt, 4) if total_gt else None
    out["frames"] = len(rows)
    return out


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="trained model, e.g. runs/seg/randcam-5/weights/best.pt")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--episode", type=int, help="episode number in --dataset (uses its front and side videos)")
    src.add_argument("--source", nargs="+", help="one or more video files")
    p.add_argument("--dataset", default="datasets/so100_instances")
    p.add_argument("--cameras", nargs="+", default=["front", "side"], help="cameras to use with --episode")
    p.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml or botsort.yaml")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--imgsz", type=int, default=480, help="use the size you trained with")
    p.add_argument("--device", default=None, help="0 (CUDA), mps, cpu (default: auto)")
    p.add_argument("--grip-smooth", type=int, default=5, help="frames in the gripper-state vote")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = whole video)")
    p.add_argument("--out", default="runs/predict")
    p.add_argument("--name", default=None)
    p.add_argument("--show", action="store_true", help="show a live window (press q to stop)")
    args = p.parse_args()
    from platform_util import auto_device
    args.device = auto_device(args.device)

    try:
        import ultralytics  # noqa: F401
    except ImportError:
        sys.exit("ultralytics is not installed. Run:  .venv/bin/pip install -U ultralytics")

    if args.episode is not None:
        ep_dir = os.path.join(args.dataset, "episodes", f"episode_{args.episode:06d}")
        sources = {cam: os.path.join(ep_dir, "videos", f"{cam}.mp4") for cam in args.cameras}
        gt = load_ground_truth(ep_dir)
        name = args.name or f"episode_{args.episode:06d}"
    else:
        sources = {os.path.splitext(os.path.basename(s))[0]: s for s in args.source}
        gt = None
        name = args.name or "_".join(sources)
    for path in sources.values():
        if not os.path.exists(path):
            sys.exit(f"video not found: {path}")

    out_dir = os.path.join(args.out, name)
    os.makedirs(out_dir, exist_ok=True)
    namer = ColourNamer(load_palette(os.path.join(args.dataset, "dataset.json")))
    caps = {cam: cv2.VideoCapture(path) for cam, path in sources.items()}
    fps = caps[next(iter(caps))].get(cv2.CAP_PROP_FPS) or 10
    trackers = {cam: CameraTracker(args.weights, args, namer, cam) for cam in sources}
    writers, logs = {}, {cam: open(os.path.join(out_dir, f"{cam}_tracks.jsonl"), "w", encoding="utf-8")
                         for cam in sources}
    side_writer = None
    gt_rows = defaultdict(list)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    index = 0
    print(f"Tracking {', '.join(sources)} -> {out_dir}")
    while True:
        frames = {}
        for cam, cap in caps.items():
            ok, frame = cap.read()
            if not ok:
                break
            frames[cam] = frame
        if len(frames) < len(caps) or (args.max_frames and index >= args.max_frames):
            break
        drawn = []
        for cam, frame in frames.items():
            res = trackers[cam](frame, index)
            pic = draw(frame, res, namer)
            drawn.append(pic)
            if cam not in writers:
                writers[cam] = cv2.VideoWriter(os.path.join(out_dir, f"{cam}_tracked.mp4"), fourcc, fps,
                                               pic.shape[1::-1])
            writers[cam].write(pic)
            row = dict(res)
            row["detections"] = [{k: v for k, v in d.items() if k != "mask"} for d in res["detections"]]
            logs[cam].write(json.dumps(row, separators=(",", ":")) + "\n")
            if gt is not None and index in gt:
                gt_rows[cam].append(compare(gt[index], res))
        if len(drawn) > 1:
            both = np.hstack(drawn)
            if side_writer is None:
                side_writer = cv2.VideoWriter(os.path.join(out_dir, "side_by_side.mp4"), fourcc, fps,
                                              both.shape[1::-1])
            side_writer.write(both)
        if args.show:
            try:
                cv2.imshow("SO-100 tracking (q to stop)", np.hstack(drawn))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            except cv2.error:
                print("No window support in this OpenCV build (opencv-python-headless); "
                      "continuing without --show. Open the saved mp4 instead.")
                args.show = False
        index += 1
        if index % 50 == 0:
            print(f"  frame {index}", flush=True)

    for c in caps.values():
        c.release()
    for w in list(writers.values()) + ([side_writer] if side_writer else []):
        w.release()
    for f in logs.values():
        f.close()
    if args.show:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    summary = {"weights": args.weights, "frames": index, "cameras": {}}
    for cam, t in trackers.items():
        entry = {"unique_tracks": {k: len(v) for k, v in t.seen_tracks.items()}}
        if gt_rows.get(cam):
            entry["vs_ground_truth"] = score(gt_rows[cam])
        summary["cameras"][cam] = entry
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Videos and per-frame results: {out_dir}/")


if __name__ == "__main__":
    main()
