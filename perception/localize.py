"""Two-view 3D localisation of blocks from instance masks.

Pipeline for one moment in time:
  1. Each camera gives block masks with a colour name (from perception/segment.py).
  2. Blocks of the same colour are matched between front and side by how close
     the two viewing rays through their mask centres pass to each other.
  3. The matched rays are triangulated to a first 3D centre.
  4. A box is fitted to both masks: first x, y, z and yaw with a nominal size, then
     also its length, width and height (blocks have different sizes), until the box's
     projected outline best overlaps each mask (pixels hidden behind other detected
     objects, e.g. the gripper, are ignored).
  5. A block seen by only one camera is placed on the table (z = half height)
     and fitted in that single view.

Camera calibration comes from the scene model (the cameras defined in
pick_place.build_model), exactly like using a calibrated real camera.
"""

from dataclasses import dataclass, field

import numpy as np
import cv2


# ----------------------------------------------------------------------------- cameras

@dataclass
class Camera:
    name: str
    K: np.ndarray            # 3x3 intrinsics (pixels)
    R_wc: np.ndarray         # world-from-camera rotation (MuJoCo convention: camera looks down -z, y up)
    pos: np.ndarray          # camera centre in world (m)
    width: int
    height: int

    def project(self, pts):
        """World points (N,3) -> pixels (N,2) and depth in front of the camera (N,)."""
        pc = (np.asarray(pts, float) - self.pos) @ self.R_wc          # camera coords
        depth = -pc[:, 2]
        depth_safe = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
        u = self.K[0, 2] + self.K[0, 0] * pc[:, 0] / depth_safe
        v = self.K[1, 2] - self.K[1, 1] * pc[:, 1] / depth_safe
        return np.stack([u, v], 1), depth

    def ray(self, uv):
        """Pixel (u, v) -> (origin, unit direction) in world."""
        x = (uv[0] - self.K[0, 2]) / self.K[0, 0]
        y = -(uv[1] - self.K[1, 2]) / self.K[1, 1]
        d = self.R_wc @ np.array([x, y, -1.0])
        return self.pos.copy(), d / np.linalg.norm(d)


def cameras_from_scene(width=640, height=480, names=("front", "side")):
    """Build calibrated cameras from the MuJoCo scene in pick_place.py."""
    import mujoco
    from pick_place import build_model
    m = build_model(n_blocks=0, show_place_zone=False)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cams = {}
    for n in names:
        cid = m.camera(n).id
        f = height / (2 * np.tan(np.deg2rad(float(m.cam_fovy[cid])) / 2))
        K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])
        cams[n] = Camera(n, K, d.cam_xmat[cid].reshape(3, 3).copy(), d.cam_xpos[cid].copy(), width, height)
    return cams


def cameras_from_episode_json(meta):
    """Cameras from the calibration saved in a dataset episode.json."""
    cams = {}
    for n, c in meta["cameras"].items():
        cams[n] = Camera(n, np.array(c["intrinsics"], float), np.array(c["camera_rotation_world_from_camera"], float),
                         np.array(c["camera_position_world_m"], float), int(c["width"]), int(c["height"]))
    return cams


def cameras_from_calibration(path, width=None, height=None, names=None):
    """Cameras from a calibration file written by perception/calibrate.py (same format as episode.json).
    The intrinsics are scaled if the live images have a different size than at calibration time."""
    import json
    with open(path, encoding="utf-8") as f:
        cams = cameras_from_episode_json(json.load(f))
    if names is not None:
        missing = [n for n in names if n not in cams]
        if missing:
            raise ValueError(f"{path} has no calibration for camera(s): {', '.join(missing)}")
        cams = {n: cams[n] for n in names}
    for c in cams.values():
        if width and height and (width, height) != (c.width, c.height):
            sx, sy = width / c.width, height / c.height
            c.K = np.diag([sx, sy, 1.0]) @ c.K
            c.width, c.height = width, height
    return cams


# ----------------------------------------------------------------------------- geometry helpers

def ray_gap(o1, d1, o2, d2):
    """Closest points of two rays: (midpoint, gap distance)."""
    w = o1 - o2
    a, b, c = d1 @ d1, d1 @ d2, d2 @ d2
    dd, e = d1 @ w, d2 @ w
    den = a * c - b * b
    if abs(den) < 1e-12:
        return (o1 + o2) / 2, np.inf
    s = (b * e - c * dd) / den
    t = (a * e - b * dd) / den
    p1, p2 = o1 + s * d1, o2 + t * d2
    return (p1 + p2) / 2, float(np.linalg.norm(p1 - p2))


def ray_plane(o, d, z):
    if abs(d[2]) < 1e-9:
        return None
    s = (z - o[2]) / d[2]
    return o + s * d if s > 0 else None


def box_corners(center, yaw, half):
    sx, sy, sz = half
    local = np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)])
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return local @ R.T + center


def nelder_mead(f, x0, steps, iters=120, tol=1e-4):
    """Small dependency-free Nelder-Mead minimiser."""
    n = len(x0)
    pts = [np.asarray(x0, float)]
    for i in range(n):
        p = pts[0].copy()
        p[i] += steps[i]
        pts.append(p)
    vals = [f(p) for p in pts]
    for _ in range(iters):
        order = np.argsort(vals)
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < tol:
            break
        centroid = np.mean(pts[:-1], axis=0)
        xr = centroid + (centroid - pts[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = centroid + 2 * (centroid - pts[-1])
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = centroid + 0.5 * (pts[-1] - centroid)
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                for i in range(1, len(pts)):
                    pts[i] = pts[0] + 0.5 * (pts[i] - pts[0])
                    vals[i] = f(pts[i])
    i = int(np.argmin(vals))
    return pts[i], vals[i]


# ----------------------------------------------------------------------------- fitting

@dataclass
class ViewBlock:
    """One block mask in one camera."""
    camera: str
    color: str
    mask: np.ndarray                     # bool HxW
    conf: float = 1.0
    centroid: np.ndarray = None

    def __post_init__(self):
        if self.centroid is None:
            ys, xs = np.nonzero(self.mask)
            self.centroid = np.array([xs.mean(), ys.mean()])


@dataclass
class LocatedBlock:
    color: str
    position: np.ndarray
    yaw: float
    half_size: np.ndarray
    views: list = field(default_factory=list)   # camera names used
    fit_iou: float = 0.0                         # mean overlap of fitted box and masks (1 = perfect)
    ray_gap_m: float = None


class _ViewTerm:
    """Precomputed crop of one mask (and occluders) for fast IoU evaluation."""

    def __init__(self, cam, mask, occluder, pad=25):
        ys, xs = np.nonzero(mask)
        self.x0 = max(0, xs.min() - pad)
        self.y0 = max(0, ys.min() - pad)
        x1 = min(cam.width, xs.max() + pad + 1)
        y1 = min(cam.height, ys.max() + pad + 1)
        self.cam = cam
        self.mask = mask[self.y0:y1, self.x0:x1]
        occ = occluder[self.y0:y1, self.x0:x1] if occluder is not None else np.zeros_like(self.mask)
        self.valid = (~occ) | self.mask           # ignore pixels hidden behind other objects
        self.shape = self.mask.shape
        self.area = self.mask.sum()

    def iou(self, center, yaw, half):
        uv, depth = self.cam.project(box_corners(center, yaw, half))
        if np.any(depth <= 0):
            return 0.0
        hull = cv2.convexHull((uv - [self.x0, self.y0]).astype(np.float32)).astype(np.int32)
        canvas = np.zeros(self.shape, np.uint8)
        cv2.fillConvexPoly(canvas, hull, 1)
        pred = canvas.astype(bool) & self.valid
        inter = np.count_nonzero(pred & self.mask)
        union = np.count_nonzero(pred | self.mask)
        # projected area outside the crop counts as error too
        outside = max(0.0, cv2.contourArea(hull.astype(np.float32)) - np.count_nonzero(canvas))
        return inter / (union + outside) if union else 0.0


def fit_box(terms, init_pos, half, fix_z=None):
    """Fit x, y, (z), yaw of a box of size `half` to one or more masks."""
    half = np.asarray(half, float)
    best = None
    for yaw0 in np.deg2rad([0.0, 30.0, 60.0]):       # yaw is 90-degree symmetric; 3 starts cover it
        if fix_z is None:
            def cost(p):
                return -np.mean([t.iou(p[:3], p[3], half) for t in terms])
            x0, steps = [*init_pos, yaw0], [0.004, 0.004, 0.004, np.deg2rad(12)]
        else:
            def cost(p):
                return -np.mean([t.iou(np.array([p[0], p[1], fix_z]), p[2], half) for t in terms])
            x0, steps = [init_pos[0], init_pos[1], yaw0], [0.004, 0.004, np.deg2rad(12)]
        p, v = nelder_mead(cost, x0, steps)
        if best is None or v < best[1]:
            best = (p, v)
    p, v = best
    if fix_z is None:
        pos, yaw = p[:3], p[3]
    else:
        pos, yaw = np.array([p[0], p[1], fix_z]), p[2]
    yaw = (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4            # canonical yaw in [-45, 45) deg
    return pos, float(yaw), float(-v)


# half sizes a block may have (m): 2.0-3.0 x 2.0-3.0 x 1.6-2.5 cm blocks, with some margin
SIZE_LO = np.array([0.0085, 0.0085, 0.0070])
SIZE_HI = np.array([0.0170, 0.0170, 0.0140])


def fit_box_size(terms, pos, yaw, half, on_table, table_z=0.0):
    """Refine position, yaw AND the three half sizes of a box (second stage after fit_box).

    on_table: the block rests on the table, so its centre height is table_z + half_z."""
    half = np.clip(np.asarray(half, float), SIZE_LO, SIZE_HI)

    def unpack(p):
        h = np.clip(p[-3:], SIZE_LO, SIZE_HI)
        if on_table:
            return np.array([p[0], p[1], table_z + h[2]]), p[2], h
        return np.asarray(p[:3]), p[3], h

    def cost(p):
        c, y, h = unpack(p)
        out = np.clip(p[-3:], SIZE_LO, SIZE_HI) - p[-3:]          # penalty for leaving the size range
        return -np.mean([t.iou(c, y, h) for t in terms]) + 20 * float(np.abs(out).sum())

    if on_table:
        x0, steps = [pos[0], pos[1], yaw, *half], [0.003, 0.003, np.deg2rad(8), 0.002, 0.002, 0.002]
    else:
        x0, steps = [*pos, yaw, *half], [0.003, 0.003, 0.003, np.deg2rad(8), 0.002, 0.002, 0.002]
    p, v = nelder_mead(cost, x0, steps, iters=400)
    c, y, h = unpack(p)
    k = int(np.floor((y + np.pi / 4) / (np.pi / 2)))                  # canonical yaw in [-45, 45) deg
    y -= k * np.pi / 2
    if k % 2:                                                         # a 90-degree turn swaps length and width
        h = h[[1, 0, 2]]
    return c, float(y), h, float(-v)


def localize_blocks(views, cams, half_size, occluders=None, max_gap=0.025, table_z=0.0, estimate_size=True):
    """views: {camera: [ViewBlock]}; occluders: {camera: bool HxW of every other detected object}.

    Returns a list of LocatedBlock in the world (robot base) frame."""
    half = np.asarray(half_size, float)
    names = [c for c in views if c in cams]
    occluders = occluders or {}
    results = []
    used = {c: set() for c in names}

    def occ_for(cam, vb):
        o = occluders.get(cam)
        others = [w.mask for w in views[cam] if w is not vb]
        out = np.zeros_like(vb.mask) if o is None else o.copy()
        for m in others:
            out |= m
        return out & ~vb.mask

    if len(names) >= 2:
        a, b = names[0], names[1]
        pairs = []
        for i, va in enumerate(views[a]):
            oa, da = cams[a].ray(va.centroid)
            for j, vb in enumerate(views[b]):
                if va.color != vb.color:
                    continue
                ob, db = cams[b].ray(vb.centroid)
                mid, gap = ray_gap(oa, da, ob, db)
                if gap < max_gap and mid[2] > table_z - 0.01:
                    pairs.append((gap, i, j, mid))
        for gap, i, j, mid in sorted(pairs, key=lambda t: t[0]):   # greedy, smallest gap first
            if i in used[a] or j in used[b]:
                continue
            used[a].add(i)
            used[b].add(j)
            va, vb = views[a][i], views[b][j]
            terms = [_ViewTerm(cams[a], va.mask, occ_for(a, va)), _ViewTerm(cams[b], vb.mask, occ_for(b, vb))]
            init = mid.copy()
            if abs(init[2] - (table_z + half[2])) < 0.008:                # resting on the table
                init[2] = table_z + half[2]
            pos, yaw, iou = fit_box(terms, init, half)
            h = half.copy()
            if estimate_size:                                           # blocks have different sizes
                on_table = pos[2] < table_z + 0.02
                pos2, yaw2, h2, iou2 = fit_box_size(terms, pos, yaw, half, on_table, table_z)
                if iou2 >= iou:
                    pos, yaw, h, iou = pos2, yaw2, h2, iou2
            results.append(LocatedBlock(va.color, pos, yaw, h, [a, b], iou, gap))

    for c in names:                                                     # single-view leftovers
        for i, vb in enumerate(views[c]):
            if i in used[c]:
                continue
            o, d = cams[c].ray(vb.centroid)
            z = table_z + half[2]
            init = ray_plane(o, d, z)
            if init is None:
                continue
            # skip if it is the same block already found from the two views
            if any(r.color == vb.color and np.linalg.norm(r.position[:2] - init[:2]) < 0.03 for r in results):
                continue
            terms = [_ViewTerm(cams[c], vb.mask, occ_for(c, vb))]
            pos, yaw, iou = fit_box(terms, init, half, fix_z=z)
            h = half.copy()
            if estimate_size:
                pos2, yaw2, h2, iou2 = fit_box_size(terms, pos, yaw, half, True, table_z)
                if iou2 >= iou:
                    pos, yaw, h, iou = pos2, yaw2, h2, iou2
            results.append(LocatedBlock(vb.color, pos, yaw, h, [c], iou, None))
    return results
