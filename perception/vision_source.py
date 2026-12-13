"""Camera-based ObjectSource for the sorter: YOLO-seg masks from both cameras -> 3D blocks.

    from perception.vision_source import VisionSource
    source = VisionSource("runs/seg/small_1k/weights/best.pt")
    objects = source.detect(robot)          # list[objects.DetectedObject], same as SimStateSource

It reads the front and side images from robot.get_observation(), segments them in
one batched forward pass, names each block's colour (red / blue / yellow, the
sorter's object types), and locates every block in 3D with perception/localize.py.
If the simulator's ground truth is available it also records the localisation
error of every call (self.errors), so you can see how accurate vision is.
"""

from dataclasses import dataclass
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import task_config as tc                                    # noqa: E402
from objects import DetectedObject                          # noqa: E402
from localize import ViewBlock, cameras_from_scene, cameras_from_calibration, localize_blocks, box_corners  # noqa: E402
from predict_video import ColourNamer                       # noqa: E402

CLASSES = ["block", "plate", "gripper_empty", "gripper_holding", "arm"]
PLATE_TOP_Z = 0.001          # station pads are thin boxes on the table


@dataclass
class Plate:
    color: str
    position: np.ndarray        # centre of the pad's top surface (m)
    views: list
    id: int = -1                # stable number (P<id>) given by VisionSource
    size: float = 0.0           # short side of the mask's footprint on the table (m), to reject non-plates


def locate_plates(plate_views, cams, max_dist=0.03, z=PLATE_TOP_Z):
    """Flat pads: intersect the ray through each mask's centre with the table plane,
    then merge the two cameras' estimates of the same pad (same colour, close)."""
    per_cam = []
    for cam, items in plate_views.items():
        if cam not in cams:
            continue
        for colour, m, conf in items:
            # fill holes left by blocks standing on the pad before taking the centre
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            hull = cv2.convexHull(np.concatenate(cnts))
            mo = cv2.moments(hull)
            if mo["m00"] <= 0:
                continue
            o, d = cams[cam].ray(np.array([mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]]))
            if abs(d[2]) < 1e-9 or (z - o[2]) / d[2] <= 0:
                continue
            p = o + (z - o[2]) / d[2] * d
            foot = []                                         # mask outline projected onto the table
            for uv in hull.reshape(-1, 2).astype(float):
                ho, hd = cams[cam].ray(uv)
                if abs(hd[2]) > 1e-9 and (z - ho[2]) / hd[2] > 0:
                    foot.append((ho + (z - ho[2]) / hd[2] * hd)[:2])
            size = float(min(cv2.minAreaRect(np.array(foot, np.float32))[1])) if len(foot) >= 3 else 0.0
            per_cam.append((cam, colour, p, size))
    plates = []
    for cam, colour, p, size in per_cam:
        for pl in plates:
            if pl.color == colour and cam not in pl.views and np.linalg.norm(pl.position[:2] - p[:2]) < max_dist:
                pl.position = (pl.position * len(pl.views) + p) / (len(pl.views) + 1)
                pl.views.append(cam)
                pl.size = max(pl.size, size)
                break
        else:
            plates.append(Plate(colour, p.copy(), [cam], size=size))
    from scene import lr_order
    return lr_order(plates, lambda pl: pl.position)


class IdTracker:
    """Keeps the same number for the same object across looks.

    Blocks that sit still are matched to known objects of the same colour, nearest
    first, within `max_jump` metres. The block being carried (set `carrying` to its
    number) may move any distance: it takes the nearest same-colour detection left
    over after the others are matched. An object that is not seen for a while
    (hidden behind the arm) keeps its number for `keep` looks."""

    def __init__(self, max_jump=0.04, keep=60):
        self.max_jump, self.keep = max_jump, keep
        self.known = {}          # id -> [colour, position, looks since last seen]
        self.next_id = 1             # 1-based: B1, B2 ... so "plate 3" means P3
        self.carrying = None

    def assign(self, items, colour_of, pos_of):
        ids, used = {}, set()

        def match(candidates, limit):
            pairs = []
            for i, it in enumerate(items):
                if i in ids:
                    continue
                for oid in candidates:
                    col, pos, _ = self.known[oid]
                    if oid not in used and col == colour_of(it):
                        d = float(np.linalg.norm(np.asarray(pos_of(it))[:2] - pos[:2]))
                        if d < limit:
                            pairs.append((d, i, oid))
            for d, i, oid in sorted(pairs):
                if i in ids or oid in used:
                    continue
                ids[i] = oid
                used.add(oid)

        still = [oid for oid in self.known if oid != self.carrying]
        match(still, self.max_jump)
        if self.carrying in self.known:
            match([self.carrying], np.inf)
        for i, it in enumerate(items):
            if i not in ids:
                ids[i] = self.next_id
                self.next_id += 1
            self.known[ids[i]] = [colour_of(it), np.array(pos_of(it), float), 0]
        for oid in list(self.known):
            if oid not in ids.values():
                self.known[oid][2] += 1
                if self.known[oid][2] > self.keep and oid != self.carrying:
                    del self.known[oid]
        return [ids[i] for i in range(len(items))]

    def moved(self, oid, new_position):
        """Tell the tracker an object was moved on purpose (e.g. after a place)."""
        if oid in self.known:
            self.known[oid][1] = np.array(new_position, float)


PLATE_SIZE = 0.064           # station pads are 6.4 cm squares (pick_place.build_model)
PLATE_MIN_NEW_SIZE = 0.04    # a NEW plate's footprint must be at least this wide (rejects thin false masks)
PLATE_MIN_GAP = 0.05         # pads cannot overlap: two plate centres closer than this are the same plate
                             # (a bit under PLATE_SIZE: the dataset generator's pads can be 5.8 cm apart)


def merge_overlapping(plates, min_gap=PLATE_MIN_GAP):
    """Plates cannot overlap, so detections closer than min_gap are one plate (e.g. a low-confidence duplicate
    box): keep the one seen by more cameras, average the positions."""
    out = []
    for pl in sorted(plates, key=lambda q: -len(q.views)):
        same = next((q for q in out if np.linalg.norm(q.position[:2] - pl.position[:2]) < min_gap), None)
        if same is None:
            out.append(pl)
            continue
        k = len(same.views)
        same.position = (same.position * k + pl.position * len(pl.views)) / (k + len(pl.views))
        same.views = same.views + [v for v in pl.views if v not in same.views]
        same.color = same.color or pl.color
        same.size = max(same.size, pl.size)
    return out


class PlateTracker(IdTracker):
    """Plates do not move and cannot overlap.

    * Once a plate is found it stays in the list (same P number, position averaged over looks) when a look
      misses it, e.g. while the arm or a block covers it.
    * A detection within PLATE_MIN_GAP of a known plate IS that plate (whatever colour the namer gave it this
      time), so one pad never gets two numbers; duplicate detections in one look are merged first, and two
      tracks that ever come closer than PLATE_MIN_GAP are merged into the older number.
    * Every plate ever found stays in memory until reset_trackers() (new layout): a detection that matches no
      known plate is added with a new number, one that matches keeps the existing plate. (Optional
      `drop_after`: forget a plate after that many looks with its spot clearly in view and empty; default off.)"""

    def __init__(self, max_jump=PLATE_MIN_GAP, drop_after=None, average=20, confirm=1, confirm_window=25):
        super().__init__(max_jump=max_jump, keep=10 ** 9)          # forgetting is done here, not by IdTracker
        self.drop_after, self.average, self.confirm = drop_after, average, confirm
        self.confirm_window = confirm_window
        self.plates = {}                                           # id -> [Plate, looks averaged, misses in view]
        self.candidates = []                                       # [Plate, looks seen, looks since] unnumbered

    def update(self, plates, cams, covered):
        """plates found in this look -> every known plate (found now, or remembered with views ["memory"]).
        covered: {camera: bool HxW of pixels hidden by the arm, the gripper or blocks}."""
        plates = merge_overlapping(plates, self.max_jump)
        # left to right, like locate_plates: new plates get their numbers in reading order (P1 = leftmost)
        from scene import lr_order
        plates = lr_order(plates, lambda pl: pl.position)
        # match each detection to the nearest known plate within max_jump (colour ignored: pads cannot overlap)
        pairs = sorted((float(np.linalg.norm(pl.position[:2] - self.plates[pid][0].position[:2])), i, pid)
                       for i, pl in enumerate(plates) for pid in self.plates)
        ids, used = {}, set()
        for d, i, pid in pairs:
            if d < self.max_jump and i not in ids and pid not in used:
                ids[i] = pid
                used.add(pid)
        out = []
        for cand in self.candidates:                               # candidates not seen again soon are dropped
            cand[2] += 1
        self.candidates = [c for c in self.candidates if c[2] <= self.confirm_window]
        for i, pl in enumerate(plates):
            pid = ids.get(i)
            if pid is None and pl.size < PLATE_MIN_NEW_SIZE:
                continue                                           # too thin to be a whole pad: not a new plate
            if pid is None and len(pl.views) < 2 and self.confirm > 1:
                # seen by one camera only: number it once it was found `confirm` times at the same spot,
                # so a one-off false detection (e.g. the red pick zone) never becomes a plate in memory
                cand = next((c for c in self.candidates
                             if np.linalg.norm(c[0].position[:2] - pl.position[:2]) < self.max_jump), None)
                if cand is None:
                    self.candidates.append([pl, 1, 0])
                    continue
                cand[1] += 1
                cand[2] = 0
                if cand[1] < self.confirm:
                    continue
                self.candidates.remove(cand)
            if pid is None:
                pid = self.next_id
                self.next_id += 1
                n = 1
            else:                                                  # a still pad: average out the detection noise
                old, n, _ = self.plates[pid]
                n = min(n + 1, self.average)
                pl.position = old.position + (pl.position - old.position) / n
                pl.color = old.color or pl.color                   # keep the first colour name
            pl.id = pid
            self.plates[pid] = [pl, n, 0]
            out.append(pl)
        for pid in list(self.plates):
            if pid in used or any(pl.id == pid for pl in out):
                continue
            pl, n, miss = self.plates[pid]
            if self.drop_after is not None and self._in_clear_view(pl.position, cams, covered):
                miss += 1
            if self.drop_after is not None and miss > self.drop_after:   # really gone (only if enabled)
                del self.plates[pid]
                continue
            self.plates[pid][2] = miss
            out.append(Plate(pl.color, pl.position.copy(), ["memory"], pid))
        # never two overlapping tracks: merge into the older (smaller) number
        out.sort(key=lambda p: p.id)
        kept = []
        for pl in out:
            older = next((q for q in kept if np.linalg.norm(q.position[:2] - pl.position[:2]) < self.max_jump), None)
            if older is None:
                kept.append(pl)
            else:
                self.plates.pop(pl.id, None)
        self.known = {pid: [v[0].color, v[0].position.copy(), 0] for pid, v in self.plates.items()}
        return kept

    @staticmethod
    def _in_clear_view(pos, cams, covered, r=8):
        for cam, c in cams.items():
            if cam not in covered:
                continue
            uv, depth = c.project(np.asarray(pos, float)[None])
            u, v = int(round(uv[0, 0])), int(round(uv[0, 1]))
            if depth[0] > 0 and r <= u < c.width - r and r <= v < c.height - r \
                    and not covered[cam][v - r:v + r + 1, u - r:u + r + 1].any():
                return True
        return False


class YoloSegmenter:
    """images {cam: RGB HxWx3} -> {cam: [(class_name, bool mask, conf)]}"""

    def __init__(self, weights, imgsz=480, conf=0.35, device=None):
        from ultralytics import YOLO
        from platform_util import auto_device
        self.model = YOLO(weights)
        self.imgsz, self.conf, self.device = imgsz, conf, auto_device(device)

    def __call__(self, images):
        cams = list(images)
        batch = [cv2.cvtColor(np.ascontiguousarray(images[c]), cv2.COLOR_RGB2BGR) for c in cams]
        results = self.model.predict(batch, imgsz=self.imgsz, conf=self.conf, device=self.device,
                                     retina_masks=True, verbose=False)
        out = {}
        for cam, img, r in zip(cams, batch, results):
            dets = []
            if r.masks is not None and len(r.boxes):
                masks = r.masks.data.cpu().numpy() > 0.5
                for k, (c, s) in enumerate(zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist())):
                    m = masks[k]
                    if m.shape != img.shape[:2]:
                        m = cv2.resize(m.astype(np.uint8), img.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
                    if m.sum() >= 15:
                        dets.append((self.model.names[c], m, float(s)))
            out[cam] = dets
        return out


class VisionSource:
    key = "observation.environment_state"     # ground truth, only used to measure errors

    def __init__(self, weights=None, imgsz=480, conf=0.35, device=None, half_size=None,
                 cameras=("front", "side"), segmenter=None, min_fit=0.25, log=print, verbose=True,
                 calibration=None):
        self.segmenter = segmenter or YoloSegmenter(weights, imgsz, conf, device)
        self.cameras = tuple(cameras)
        self.calibration = calibration         # calibration JSON from perception/calibrate.py; None = scene cameras
        if half_size is None:
            from pick_place import HALF
            half_size = [HALF] * 3
        self.half = np.asarray(half_size, float)
        self.namer = ColourNamer({k: v[:3] for k, v in tc.TYPE_RGBA.items() if k in tc.OBJECT_TYPES})
        self.min_fit = min_fit
        self.log, self.verbose = log, verbose
        self._cams = {}
        self.errors = []            # per detected block: distance to nearest same-colour true block (m)
        self.missed = 0             # true blocks with no detection near them
        self.calls = 0
        self.last_overlay = None    # front|side picture of the last detection, for videos
        self.last_time = 0.0
        self.last_blocks, self.last_plates = [], []
        self.last_gripper = None
        self.block_ids = IdTracker()           # stable B numbers across looks
        self.plate_ids = PlateTracker()                 # plates stay known while hidden, never overlap

    def reset_trackers(self):
        """Forget all block and plate numbers (new scene)."""
        self.block_ids = IdTracker()
        self.plate_ids = PlateTracker()

    def cams_for(self, shape):
        h, w = shape[:2]
        if (w, h) not in self._cams:
            if self.calibration:
                self._cams[(w, h)] = cameras_from_calibration(self.calibration, w, h, self.cameras)
            else:
                self._cams[(w, h)] = cameras_from_scene(w, h, self.cameras)
        return self._cams[(w, h)]

    def detect(self, robot):
        """Blocks only (what the Sorter needs), as objects.DetectedObject."""
        blocks, _ = self.observe(robot)
        return blocks

    def observe(self, robot):
        """One look through both cameras: (blocks, plates).

        blocks: list[DetectedObject]; plates: list[Plate] (flat pads, centre on the table)."""
        t0 = time.time()
        obs = robot.get_observation()
        images = {c: np.asarray(obs[c]) for c in self.cameras}
        cams = self.cams_for(images[self.cameras[0]].shape)
        seg = self.segmenter(images)

        views, occluders, plate_views = {}, {}, {}
        grip_votes = []
        for cam in self.cameras:
            h, w = images[cam].shape[:2]
            bgr = cv2.cvtColor(np.ascontiguousarray(images[cam]), cv2.COLOR_RGB2BGR)
            occ = np.zeros((h, w), bool)
            views[cam], plate_views[cam] = [], []
            for cls, m, conf in seg.get(cam, []):
                if cls == "block":
                    colour = self.namer(bgr, m)
                    if colour:
                        views[cam].append(ViewBlock(cam, colour, m, conf))
                elif cls == "plate":
                    plate_views[cam].append((self.namer(bgr, m), m, conf))
                else:                                    # gripper / arm can hide parts of blocks
                    occ |= m
                    if cls.startswith("gripper"):
                        grip_votes.append((conf, cls))
            occluders[cam] = occ
        located = localize_blocks(views, cams, self.half, occluders)
        plates = locate_plates(plate_views, cams)
        # gripper state from the model's gripper_empty / gripper_holding class (most confident view)
        self.last_gripper = (None if not grip_votes else
                             "holding" if max(grip_votes)[1] == "gripper_holding" else "empty")

        # left to right, so the first look numbers blocks in reading order; after that
        # the tracker keeps each block's number wherever it moves
        good = sorted((b for b in located if b.fit_iou >= self.min_fit), key=lambda b: b.position[0])
        block_ids = self.block_ids.assign(good, lambda b: b.color, lambda b: b.position)
        objects = [DetectedObject(kind=b.color, position=b.position, yaw=b.yaw, half_size=b.half_size,
                                  label=f"B{i}")
                   for i, b in sorted(zip(block_ids, good), key=lambda t: t[0])]
        covered = {}
        for cam in self.cameras:                    # where a missed plate may simply be hidden
            cov = occluders[cam].copy()
            for vb in views[cam]:
                cov |= vb.mask
            covered[cam] = cov
        plates = self.plate_ids.update(plates, cams, covered)
        self.last_time = time.time() - t0
        self.calls += 1
        self._measure(robot, objects)
        self.last_blocks, self.last_plates = objects, plates
        self.last_overlay = self._overlay(images, seg, objects, plates, cams)
        return objects, plates

    # ------------------------------------------------------------------ evaluation
    def ground_truth(self, robot):
        latest = getattr(robot, "latest", None)
        obs = getattr(latest, "obs", None) or {}
        if self.key not in obs:
            return None
        rows = np.asarray(obs[self.key][0], float).reshape(-1, tc.OBJ_STRIDE)
        return [(tc.OBJECT_TYPES[int(round(r[0]))], r[1:4]) for r in rows if r[0] >= 0]

    def _measure(self, robot, objects):
        gt = self.ground_truth(robot)
        if gt is None:
            if self.verbose:
                self.log(f"  [vision] {len(objects)} blocks in {self.last_time * 1000:.0f} ms")
            return
        errs = []
        for o in objects:
            same = [p for k, p in gt if k == o.kind]
            if same:
                errs.append(min(np.linalg.norm(o.position - p) for p in same))
        missed = sum(1 for k, p in gt if not any(o.kind == k and np.linalg.norm(o.position - p) < 0.02
                                                 for o in objects))
        self.errors += errs
        self.missed += missed
        if self.verbose:
            e = f"median error {np.median(errs) * 1000:.1f} mm, max {np.max(errs) * 1000:.1f} mm" if errs else "no matches"
            self.log(f"  [vision] {len(objects)} blocks found / {len(gt)} true, {missed} missed, {e}, "
                     f"{self.last_time * 1000:.0f} ms")

    def summary(self):
        e = np.array(self.errors)
        return {"detect_calls": self.calls, "blocks_measured": int(len(e)), "missed_true_blocks": self.missed,
                "median_error_mm": round(float(np.median(e)) * 1000, 2) if len(e) else None,
                "p95_error_mm": round(float(np.percentile(e, 95)) * 1000, 2) if len(e) else None,
                "max_error_mm": round(float(e.max()) * 1000, 2) if len(e) else None}

    # ------------------------------------------------------------------ drawing
    def draw(self, images):
        """Draw the last detected blocks and plates on new camera frames (no model run).
        Used between model runs so the boxes stay visible on a live view."""
        cams = self.cams_for(np.asarray(images[self.cameras[0]]).shape)
        return self._overlay(images, None, self.last_blocks, self.last_plates, cams, stale=True)

    def _overlay(self, images, seg, blocks, plates, cams, stale=False):
        pics = []
        rgb_of = {k: tuple(int(255 * c) for c in v[:3]) for k, v in tc.TYPE_RGBA.items()}
        for cam in self.cameras:
            img = np.ascontiguousarray(images[cam]).copy()
            tint = img.copy()
            for cls, m, _ in (seg or {}).get(cam, []):
                if cls == "plate":       # plates keep their own colour (a green tint made yellow plates look green)
                    continue
                # blocks light, arm and gripper grey (a yellow gripper tint looked like a yellow block)
                tint[m] = (255, 255, 255) if cls == "block" else (90, 90, 90)
            img = cv2.addWeighted(tint, 0.35, img, 0.65, 0)
            for pl in plates:
                uv, depth = cams[cam].project(pl.position[None])
                if depth[0] <= 0:
                    continue
                u, v = int(uv[0, 0]), int(uv[0, 1])
                cv2.drawMarker(img, (u, v), (0, 160, 0), cv2.MARKER_CROSS, 12, 2)
                txt = f"P{pl.id} {pl.color or '?'}"
                cv2.putText(img, txt, (u + 6, v + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
                cv2.putText(img, txt, (u + 6, v + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 160, 0), 1)
            for b in blocks:
                uv, depth = cams[cam].project(box_corners(b.position, b.yaw, b.half_size))
                if np.any(depth <= 0):
                    continue
                hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
                col = rgb_of.get(b.kind, (255, 255, 255))
                cv2.polylines(img, [hull], True, col, 2)
                x, y = uv[:, 0].min(), uv[:, 1].min()
                txt = f"{b.label} {b.kind}"
                cv2.putText(img, txt, (int(x), int(max(12, y - 4))), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
                cv2.putText(img, txt, (int(x), int(max(12, y - 4))), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)
            cv2.putText(img, f"{cam}: {len(blocks)} blocks, {len(plates)} plates, {self.last_time * 1000:.0f} ms"
                        + ("  (last detection)" if stale else ""),
                        (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            pics.append(img)
        return np.concatenate(pics, axis=1)
