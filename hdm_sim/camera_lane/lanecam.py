"""Camera lane perception library (one wide camera, flat walkway), shared by the Gazebo node
(camera_lane.py) and the video tool (process_video.py).

* ``Camera``: geometry from a YAML config — image size, field of view or a calibration file
  (intrinsics + distortion from calibrate_camera.py), mounting height / pitch / roll / position.
  Precomputes, for every pixel of the processing image, where its ray meets the floor (inverse
  perspective mapping).
* ``segment_gazebo``: fixed colour rules for the Gazebo site.
* ``segment_adaptive``: for real video. Learns the walkway's colour every frame from a patch of
  floor just ahead of the robot (which is on the walkway), in Lab: chroma (a, b) must match, the
  lightness may drop to a third (shadows) or rise (sun); texture separates smooth paving from
  grass. Isolated patches inside the walkway (stains, puddles, shadow edges) stay walkway.
* ``segment_cnn``: small CNN (seg/), trained with synthetic shadows and sun patches.
* ``points``: ground, walkway-edge and object points, as hdm_core expects from a LiDAR.
* ``LaneEstimator``: the core's lane rule in Python (edge lines per side by RANSAC, reference
  y_ref = y_L - clamp(alpha*w, c_min, c_max), two-point near/far; with painted lines the robot's
  own lane between the nearest boundaries), for open-loop checks on video where no odometry exists.
"""
import math
import numpy as np
import cv2

try:
    import yaml
except ImportError:          # pragma: no cover
    yaml = None


class Camera:
    def __init__(self, cfg):
        c = dict(cfg)
        self.cfg = c
        self.W0, self.H0 = int(c["image_width"]), int(c["image_height"])
        self.W = int(c.get("process_width", 320))
        self.H = int(round(self.W * self.H0 / self.W0))
        s = self.W / self.W0
        if c.get("fx"):
            K = np.array([[c["fx"] * s, 0, c["cx"] * s], [0, c["fy"] * s, c["cy"] * s], [0, 0, 1.0]])
            self.dist = np.array(c.get("dist", [0, 0, 0, 0, 0]), float)
        else:
            f = (self.W / 2) / math.tan(math.radians(c["hfov_deg"]) / 2)
            K = np.array([[f, 0, (self.W - 1) / 2], [0, f, (self.H - 1) / 2], [0, 0, 1.0]])
            self.dist = np.zeros(5)
        self.K = K
        self.cam_x = float(c.get("cam_x", 0.3))          # ahead of the robot base (m)
        self.cam_z = float(c["height"])                   # lens above the floor (m)
        self.pitch = math.radians(float(c.get("pitch_deg", 15.0)))   # down is positive
        self.roll = math.radians(float(c.get("roll_deg", 0.0)))     # right side down is positive
        self.frame_x = float(c.get("frame_x", 0.2))      # node sensor frame origin (configured mount)
        self.frame_z = float(c.get("frame_z", 0.45))
        self.max_range = float(c.get("max_range", 12.0))
        self.curb_z = 0.12
        self.paint_max_width = float(c.get("paint_max_width", 0.35))   # m; wider paint blobs are not lane lines
        # undistorted normalised coordinates of every processing pixel
        uu, vv = np.meshgrid(np.arange(self.W, dtype=np.float32), np.arange(self.H, dtype=np.float32))
        pix = np.stack([uu.ravel(), vv.ravel()], 1).reshape(-1, 1, 2)
        if np.any(self.dist):
            nrm = cv2.undistortPoints(pix, K, self.dist).reshape(self.H, self.W, 2)
        else:
            nrm = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1]], -1)
        xn, yn = nrm[..., 0], nrm[..., 1]
        # optical frame (x right, y down, z forward) -> camera body (x fwd, y left, z up)
        bx, by, bz = np.ones_like(xn), -xn, -yn
        # roll about the forward axis, then pitch down about the left axis
        cr, sr = math.cos(self.roll), math.sin(self.roll)
        by, bz = cr * by - sr * bz, sr * by + cr * bz
        self.RAY = np.stack([bx, by, bz], -1) / np.sqrt(bx * bx + by * by + bz * bz)[..., None]   # unit, before pitch
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        self.dx, self.dz = cp * bx + sp * bz, -sp * bx + cp * bz
        self.dy = by
        with np.errstate(divide="ignore", invalid="ignore"):
            T = np.where(self.dz < -1e-4, -self.cam_z / self.dz, np.inf)
        self.GX, self.GY = self.cam_x + T * self.dx, T * self.dy
        self.GR = np.hypot(self.GX - self.cam_x, self.GY)
        self.BELOW = np.isfinite(T) & (self.GR < self.max_range)
        rows = np.nonzero(self.BELOW.any(1))[0]
        self.horizon_row = int(rows.min()) if len(rows) else 0

    @staticmethod
    def load(path, **over):
        cfg = yaml.safe_load(open(path))
        if cfg.get("calibration"):
            import os
            cal = yaml.safe_load(open(os.path.join(os.path.dirname(path), cfg["calibration"])))
            cfg.update({k: cal[k] for k in ("fx", "fy", "cx", "cy", "dist", "image_width", "image_height")})
        cfg.update(over)
        return Camera(cfg)

    def project(self, X, Y, Z):
        """Base-frame points -> processing-image pixels (u, v), NaN when behind the camera."""
        X, Y, Z = (np.asarray(a, float) for a in (X, Y, Z))
        bx, by, bz = X - self.cam_x, Y, Z - self.cam_z
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        fx_, fz_ = cp * bx - sp * bz, sp * bx + cp * bz
        cr, sr = math.cos(self.roll), math.sin(self.roll)
        fy_, fz2 = cr * by + sr * fz_, -sr * by + cr * fz_
        ok = fx_ > 0.05
        obj = np.stack([-fy_, -fz2, fx_], -1)[ok].reshape(-1, 1, 3).astype(np.float64)
        uv = np.full((len(X.ravel()), 2), np.nan)
        if len(obj):
            p, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), self.K, self.dist)
            uv[ok.ravel()] = p.reshape(-1, 2)
        return uv[:, 0], uv[:, 1]


    def set_pitch(self, pitch_deg):
        """Rebuild the floor geometry for another downward tilt (same object, so callers keep it)."""
        self.__init__(dict(self.cfg, pitch_deg=float(pitch_deg)))


# ----------------------------------------------------------------------------------------------
# Automatic pitch: walkway edges and the painted line are parallel on the floor, so in the camera
# they share one vanishing direction d. Each image line with the camera centre spans a plane; d is
# the direction lying in all those planes. For a level floor d = (cos t cos psi, sin psi, sin t cos psi)
# in the camera body frame before pitch (t = pitch down, psi = heading to the walkway), so
# t = atan2(d_z, d_x) whatever the heading. Needs no camera height and no metric scale.
def _line_plane(R, tol, min_rows, rng):
    """Plane through the origin containing most unit rays R (n, 3), one per image row (RANSAC: a
    boundary is straight near the robot but may bend, break at a pillar or junction farther on).
    Normal, or None if fewer than `min_rows` rays fit within `tol` rad."""
    n_r = len(R)
    if n_r < min_rows:
        return None
    best = None
    for _ in range(40):
        i, j = rng.integers(0, n_r, 2)
        if abs(int(i) - int(j)) < min_rows // 2:
            continue
        n = np.cross(R[i], R[j])
        nn = np.linalg.norm(n)
        if nn < 1e-6:
            continue
        inl = np.abs(R @ (n / nn)) < tol
        if inl.sum() >= min_rows and (best is None or inl.sum() > best.sum()):
            best = inl
    if best is None:
        return None
    _, _, vt = np.linalg.svd(R[best], full_matrices=False)
    return vt[-1]


def frame_lines(cam, walk, paint):
    """Image lines usable for the vanishing direction: left / right walkway boundary (only where it
    is inside the image) and the painted line (mean column per row). Each as unit rays (n, 3)."""
    W, H = cam.W, cam.H
    v0 = cam.horizon_row + 2
    span = max(12, H // 10)
    out = []
    rows = np.arange(v0, H)
    anyw = walk[v0:].any(1)
    if anyw.any():
        first = np.argmax(walk[v0:], 1)
        last = W - 1 - np.argmax(walk[v0:, ::-1], 1)
        for cols, inside in ((first, first >= 3), (last, last <= W - 4)):
            ok = anyw & inside
            if ok.sum() >= span and np.ptp(rows[ok]) >= span:
                out.append(cam.RAY[rows[ok], cols[ok]])
    pr = paint[v0:]
    cnt = pr.sum(1)
    ok = cnt > 0
    if ok.sum() >= span:
        u = (pr * np.arange(W)).sum(1)[ok] / cnt[ok]
        out.append(cam.RAY[rows[ok], np.round(u).astype(int)])
    return out


def pitch_from_frame(cam, walk, paint, tol=None):
    """Pitch down (deg) from one frame, or None (fewer than two straight lines, or they disagree)."""
    tol = tol or 0.8 / cam.K[0, 0]                       # 0.8 pixel
    rng = np.random.default_rng(0)
    span = max(12, cam.H // 10)
    normals = [n for n in (_line_plane(R, tol, span, rng) for R in frame_lines(cam, walk, paint)) if n is not None]
    if len(normals) < 2:
        return None
    N = np.array(normals)
    _, sv, vt = np.linalg.svd(N, full_matrices=True)
    d = vt[-1]
    # two lines always meet somewhere; a third must agree (parallel on the floor), and no two may
    # be nearly the same line
    if sv[1] < 0.05 or np.max(np.abs(N @ d)) > 0.01:
        return None
    if d[0] < 0:
        d = -d
    # the walkway runs roughly ahead; a far-off direction means two unrelated lines (a junction)
    if abs(math.degrees(math.atan2(d[1], d[0]))) > 25.0:
        return None
    t = math.degrees(math.atan2(d[2], d[0]))
    return t if 0.0 <= t <= 60.0 else None


class PitchTracker:
    """Median of recent per-frame estimates; moves the camera geometry when it differs by > `step`."""

    START_DEG = 30.0   # begin steep: a too-shallow guess hides the far floor (and with it the edges)

    def __init__(self, window=60, min_samples=15, step=0.3):
        from collections import deque
        self.est = deque(maxlen=window)
        self.min_samples, self.step = min_samples, step
        self.changes = 0

    def start(self, cam):
        """Call once before the first frame: start no shallower than START_DEG."""
        if math.degrees(cam.pitch) < self.START_DEG:
            cam.set_pitch(self.START_DEG)

    def update(self, cam, walk, paint):
        t = pitch_from_frame(cam, walk, paint)
        if t is not None:
            self.est.append(t)
        if len(self.est) >= self.min_samples:
            m = float(np.median(self.est))
            if abs(m - math.degrees(cam.pitch)) > self.step:
                cam.set_pitch(m)
                self.changes += 1
        return t


# ----------------------------------------------------------------------------------------------
def _finish(cam, walk, off, bright):
    """Shared clean-up: drop isolated off-ground patches, close gaps, keep the robot's walkway.

    Off-walkway ground lies beside the walkway, so only regions reaching the left or right side of
    the image count; patches elsewhere (stains, shadow edges, far rendering stripes) are walkway."""
    W, H = cam.W, cam.H
    n, lab = cv2.connectedComponents(off.astype(np.uint8), connectivity=8)
    touch = set(np.unique(lab[:, :2])) | set(np.unique(lab[:, -2:]))
    touch.discard(0)
    off = np.isin(lab, list(touch)) if touch else np.zeros_like(off)
    walk = cv2.morphologyEx(walk.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    walk = walk | (cam.BELOW & ~off & bright & (cv2.dilate(walk.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0))
    walk = cv2.morphologyEx(walk.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool) & cam.BELOW & ~off
    n, lab, stats, _ = cv2.connectedComponentsWithStats(walk.astype(np.uint8), connectivity=4)
    band = lab[H - H // 6:H, W // 8:W - W // 8]
    ids = [i for i in np.unique(band[band > 0]) if stats[i, cv2.CC_STAT_AREA] >= max(300, W * H // 200)]
    walk = np.isin(lab, ids) if ids else np.zeros_like(walk)
    return walk, off


def paint_mask(cam, hsv, k=12, max_area=None):
    """Yellow painted line on the walkway: yellow, and with plain paving within k pixels on both
    sides in the same row (a thin stripe, not a patch of dry grass or a yellow wall)."""
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    cand = (h >= 14) & (h <= 38) & (s >= 45) & (v >= 80) & cam.BELOW
    paving = ((s <= 40) & (v >= 90)).astype(np.int32)
    cs = np.pad(np.cumsum(paving, axis=1), ((0, 0), (1, 0)))        # cs[:, j] = sum of paving[:, :j]
    W = cam.W
    x = np.arange(W)
    lo_l, hi_l = np.clip(x - k, 0, W), x                             # columns [x-k, x)
    lo_r, hi_r = np.clip(x + 1, 0, W), np.clip(x + 1 + k, 0, W)      # columns (x, x+k]
    left = (cs[:, hi_l] - cs[:, lo_l]) > 0
    right = (cs[:, hi_r] - cs[:, lo_r]) > 0
    m = cand & left & right
    # drop big blobs (a stripe is long but thin) and specks
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    max_area = max_area or cam.W * cam.H // 40
    ok = np.zeros(n, bool)
    for i in range(1, n):
        a, bw, bh = stats[i, cv2.CC_STAT_AREA], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        ok[i] = 4 <= a <= max_area and a <= 0.6 * bw * bh + 8      # not a filled block
    return ok[lab]


def paint_shape(cam, paint):
    """Keep only paint blobs that are thin on the ground like a lane line: width across the blob's
    main direction (from the spread of its pixels' ground positions; a uniform stripe of width W
    has variance W^2/12 across it) at most cam.paint_max_width. A yellow arrow or symbol beside the
    lines is wider, and a line fitted through it would put a lane boundary inside the lane.
    Same as hdm_core camera.rs (paint_shape)."""
    mw = cam.paint_max_width
    if mw <= 0 or not paint.any():
        return paint
    n, lab = cv2.connectedComponents(paint.astype(np.uint8), connectivity=8)
    l = lab[paint]
    x, y = cam.GX[paint].astype(np.float64), cam.GY[paint].astype(np.float64)
    c = np.bincount(l, minlength=n).astype(np.float64)
    s = [np.bincount(l, w, minlength=n) for w in (x, y, x * x, y * y, x * y)]
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = s[0] / c, s[1] / c
        a, d, b = s[2] / c - mx * mx, s[3] / c - my * my, s[4] / c - mx * my
        lmin = 0.5 * (a + d) - np.sqrt((0.5 * (a - d)) ** 2 + b * b)
        ok = (c > 0) & (np.sqrt(12.0 * np.maximum(lmin, 0.0)) <= mw)
    ok[0] = False
    return ok[lab] & paint


def segment_gazebo(cam, bgr):
    small = cv2.resize(bgr, (cam.W, cam.H), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    walk = (s <= 16) & (v >= 150) & (v <= 245) & cam.BELOW
    off = (s >= 18) & (h >= 8) & (h <= 90) & cam.BELOW & ~walk
    walk, off = _finish(cam, walk, off, (s <= 48) & (v >= 130))
    sky = (v >= 225) & (h >= 85) & (h <= 135)
    return small, walk, off, sky, np.zeros_like(walk)


class AdaptiveModel:
    """Running estimate of the walkway's colour (Lab) and texture."""
    def __init__(self):
        self.m = None

    def update(self, lab, tex, seed):
        if seed.sum() < 40:
            return self.m is not None
        L, a, b, t = lab[..., 0][seed], lab[..., 1][seed], lab[..., 2][seed], tex[seed]
        mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
        cur = np.array([np.median(L), np.median(a), np.median(b), max(mad(a), 2.0), max(mad(b), 2.0), np.median(t)])
        self.m = cur if self.m is None else 0.8 * self.m + 0.2 * cur
        return True


def segment_adaptive(cam, bgr, model, chroma_k=3.5, l_lo=0.35, l_hi=1.6, tex_k=2.5):
    small = cv2.resize(bgr, (cam.W, cam.H), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    mu = cv2.blur(L, (5, 5))
    tex = np.sqrt(np.maximum(cv2.blur(L * L, (5, 5)) - mu * mu, 0))
    # floor patch 1.2-3 m ahead, +-0.5 m: assumed to be walkway (the robot drives on it)
    seed = cam.BELOW & (cam.GX > cam.cam_x + 1.2) & (cam.GX < cam.cam_x + 3.0) & (np.abs(cam.GY) < 0.5)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    paint = paint_mask(cam, hsv)
    seed &= ~paint                      # the paint is not the paving's colour
    if not model.update(lab, tex, seed):
        z = np.zeros_like(seed)
        return small, z, z, z, paint
    mL, ma, mb, sa, sb, mt = model.m
    d = np.hypot((lab[..., 1] - ma) / sa, (lab[..., 2] - mb) / sb)
    ratio = L / max(mL, 1.0)
    smooth = tex <= max(6.0, tex_k * mt + 3.0)
    walk = ((d < chroma_k) & (ratio > l_lo) & (ratio < l_hi) & smooth | paint) & cam.BELOW
    # off-walkway ground: vegetation / earth hues, or rough texture, below the horizon (never the paint)
    veg = (s >= 25) & (h >= 8) & (h <= 90)
    off = (veg | ~smooth) & cam.BELOW & ~walk & ~paint
    walk, off = _finish(cam, walk, off, (d < 2 * chroma_k) & (ratio > l_lo * 0.8) | paint)
    sky = (cam.dz > 0.02) & (v >= 170) & (s <= 90)
    return small, walk, off, sky, paint_shape(cam, paint & walk)


def load_cnn(path):
    """Walkway CNN (seg/infer_np.py, numpy only) from seg_model.bin."""
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "seg"))
    from infer_np import NpSeg
    return NpSeg(path)


def segment_cnn(cam, bgr, net, paint_src="cnn"):
    """Classes from the small CNN (0 other, 1 walkway, 2 yellow line), then the same clean-up as
    the colour rules: "other" ground touching the image sides is off-walkway, elsewhere an object."""
    assert paint_src in ("rule", "cnn", "both")
    small = cv2.resize(bgr, (cam.W, cam.H), interpolation=cv2.INTER_AREA)
    cls = net.classes(small)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1], hsv[..., 2]
    walk = (cls >= 1) & cam.BELOW
    off = (cls == 0) & cam.BELOW
    # yellow line ("cnn" is what hdm_core does): "rule" = the colour / shape rule only (the CNN's class 2 counts as walkway; at its
    # 80 x 45 output it gives blobs, also on sun patches); "cnn" = class 2 only; "both" = either
    paint = (cls == 2) & cam.BELOW if paint_src in ("cnn", "both") else np.zeros_like(walk)
    if paint_src in ("rule", "both"):
        pr = paint_mask(cam, hsv)
        paint |= pr
        walk |= pr
        off &= ~pr
    walk, off = _finish(cam, walk, off, walk)
    sky = (cam.dz > 0.02) & (v >= 170) & (s <= 90)
    return small, walk, off, sky, paint_shape(cam, paint & walk)


# ----------------------------------------------------------------------------------------------
def points(cam, walk, off, sky=None, ground_step=4):
    """(N, 3) points in the node's sensor frame: ground (z=0), walkway edge (curb height), objects."""
    out = []
    sel = np.zeros_like(walk)
    sel[::2, ::ground_step] = True
    m = walk & sel
    out.append(np.c_[cam.GX[m], cam.GY[m], np.zeros(m.sum())])
    nb = np.zeros_like(walk)
    nb[:, 1:] |= off[:, :-1]; nb[:, :-1] |= off[:, 1:]; nb[1:, :] |= off[:-1, :]
    e = walk & nb
    out.append(np.c_[cam.GX[e], cam.GY[e], np.full(e.sum(), cam.curb_z)])
    obj = cam.BELOW & ~walk & ~off
    obj[:cam.horizon_row, :] = False
    contact = obj[:-1, :] & (walk[1:, :] | off[1:, :])
    rows, cols = np.nonzero(contact)
    if len(rows):
        best = {}
        for r, c in zip(rows, cols):
            if r > best.get(c, -1):
                best[c] = r
        tall = ~walk & ~off & (~sky if sky is not None else True)
        pts = []
        for c, r in best.items():
            g = r + 1
            x, y = cam.GX[g, c], cam.GY[g, c]
            rng = math.hypot(x - cam.cam_x, y)
            top = r
            while top > 0 and tall[top - 1, c]:
                top -= 1
            hz = math.hypot(cam.dx[top, c], cam.dy[top, c])
            z_top = cam.cam_z + rng * cam.dz[top, c] / max(hz, 1e-6) if top > 0 else 2.0
            z_top = float(np.clip(z_top, 0.05, 2.0))
            for z in np.arange(0.06, z_top + 1e-6, 0.2):
                pts.append((x, y, z))
            pts.append((x, y, z_top))
        out.append(np.array(pts))
    P = np.vstack(out) if out else np.zeros((0, 3))
    P[:, 0] -= cam.frame_x
    P[:, 2] -= cam.frame_z
    return P


# ----------------------------------------------------------------------------------------------
class LaneEstimator:
    """hdm_core's lane rule on one frame's points (base frame), smoothed over frames.

    Edges: obstacle points 3 cm to 1 m above the floor (walkway edge, curbs, pillar bases, walls),
    nearest per 0.25 m slice on each side within 4.5 m, a line per side by RANSAC (>= 5 inliers
    within 0.12 m, spanning >= 1.5 m). Reference: y_ref(x) = y_L(x) - clamp(0.35 w, c_min, c_max)
    (c_min = 0.55 m, c_max = 2.0 m for the medium robot); one edge only: y_L - c_max."""
    def __init__(self, robot_width=0.6, clearance=0.25, alpha=0.35, c_max=2.0, near=1.5, far=4.0,
                 x_from=0.4, x_to=6.0, slice_=0.25, lateral=4.5):
        self.c_min = 0.5 * robot_width + clearance
        self.two_lane = 2 * (robot_width + 2 * clearance)
        self.robot_width = robot_width
        self.alpha, self.c_max, self.near, self.far = alpha, c_max, near, far
        self.xs = np.arange(x_from, x_to, slice_) + slice_ / 2
        self.slice, self.lateral = slice_, lateral
        self.left = self.right = None
        # painted lane lines: nearest left / right of the robot (a, b), frames since seen; the
        # remembered half width of the robot's own lane
        self.paint = [None, None]
        self.paint_age = [99, 99]
        self.half = None
        self.default_half = 0.8
        self.max_half = 2.0
        self.line_gate = 0.4       # m: a tracked line is only replaced by a fit this close to it
        self.max_skew, self.min_sep = 0.15, 1.0
        self.max_dir_skew = 0.15   # new paint lines within this slope of the tracked ones (0 = off)
        self._dir = None
        self.paint_max_x = 8.0     # m ahead: paint farther than this is not used for lines
        self.edge_mem, self.edge_mem_age = None, 99   # side (0 left / 1 right) whose edge bounded the lane
        self.edge_hold = 150       # frames (15 s at 10 Hz) the remembered edge side is used without paint

    def _ransac(self, xs, ys, rng):
        if len(xs) < 5:
            return None
        best = None
        for _ in range(40):
            i, j = rng.choice(len(xs), 2, replace=False)
            if abs(xs[i] - xs[j]) < 0.5:
                continue
            b = (ys[j] - ys[i]) / (xs[j] - xs[i])
            if abs(b) > 1.2:
                continue
            a = ys[i] - b * xs[i]
            inl = np.abs(ys - (a + b * xs)) < 0.12
            if inl.sum() >= 5 and np.ptp(xs[inl]) >= 1.5 and (best is None or inl.sum() > best[2].sum()):
                best = (a, b, inl)
        if best is None:
            return None
        inl = best[2]
        b, a = np.polyfit(xs[inl], ys[inl], 1)
        return np.array([a, b])

    def _fit_line(self, xs, ys, rng, first=None):
        """RANSAC line through painted-line points (dashes are fine; curves and short symbols fail).
        With `first`: only lines parallel to it (|db| <= 0.15) and >= 1 m from it at x = 2 m (lane
        lines are a lane apart; a fit across sun specks is neither)."""
        d = self._dir if self.max_dir_skew > 0 else None
        ok = lambda a, b: (d is None or abs(b - d) <= self.max_dir_skew) and \
            (first is None or (abs(b - first[1]) <= self.max_skew and
                               abs((a + 2 * b) - (first[0] + 2 * first[1])) >= self.min_sep))
        if len(xs) < 15:
            return None
        best = None
        for _ in range(60):
            i, j = rng.choice(len(xs), 2, replace=False)
            if abs(xs[i] - xs[j]) < 0.4:
                continue
            b = (ys[j] - ys[i]) / (xs[j] - xs[i])
            if abs(b) > 1.2:
                continue
            a = ys[i] - b * xs[i]
            if not ok(a, b):
                continue
            inl = np.abs(ys - (a + b * xs)) < 0.10
            if inl.sum() >= 15 and np.ptp(xs[inl]) >= 1.0 and (best is None or inl.sum() > best[2].sum()):
                best = (a, b, inl)
        if best is None:
            return None
        b, a = np.polyfit(xs[best[2]], ys[best[2]], 1)
        return np.array([a, b]) if ok(a, b) else None

    def _fit_lines(self, xy, rng, n=3):
        """Up to n lines, strongest first (each fit removes its inliers)."""
        out = []
        if xy is None:
            return out
        xs, ys = xy[:, 0], xy[:, 1]
        free = np.ones(len(xs), bool)
        for _ in range(n):
            ln = self._fit_line(xs[free], ys[free], rng, out[0] if out else None)
            if ln is None:
                break
            out.append(ln)
            free &= np.abs(ys - (ln[0] + ln[1] * xs)) >= 0.10
        return out

    def update(self, Pbase, line_xy=None):
        """Pbase: (N, 3) points in the robot base frame (x fwd, y left, z up); line_xy: (M, 2) floor
        points of painted lane lines in the same frame, or None."""
        rng = np.random.default_rng(0)
        ob = Pbase[(Pbase[:, 2] > 0.03) & (Pbase[:, 2] < 1.0)]
        L, R = [], []
        for x in self.xs:
            s = ob[np.abs(ob[:, 0] - x) <= self.slice / 2]
            l = s[(s[:, 1] > 0) & (s[:, 1] < self.lateral)]
            r = s[(s[:, 1] < 0) & (s[:, 1] > -self.lateral)]
            if len(l): L.append((x, l[:, 1].min()))
            if len(r): R.append((x, r[:, 1].max()))
        out = {}
        for side, pts in (("left", L), ("right", R)):
            line = self._ransac(np.array([p[0] for p in pts]), np.array([p[1] for p in pts]), rng) if len(pts) >= 5 else None
            prev = getattr(self, side)
            if line is not None:
                line = line if prev is None else 0.5 * prev + 0.5 * line
            setattr(self, side, line)
            out[side] = line
        # painted lines: track the nearest one left of the robot and the nearest right of it. While
        # tracked, only a fit within line_gate (at the robot, x = 0) replaces it, so another marking
        # cannot take its place; it is let go after 5 frames without one.
        if line_xy is not None:      # paint window as hdm_core's centre_line (max_x, max_y)
            line_xy = line_xy[(line_xy[:, 0] > 0) & (line_xy[:, 0] < self.paint_max_x) & (np.abs(line_xy[:, 1]) < 4.0)]
        # direction of the tracked lines (as hdm_core centre_line max_dir_skew): new fits must run
        # along it; a line through a painted arrow in the lane and a far dash does not
        tb = [self.paint[s][1] for s in (0, 1) if self.paint[s] is not None and self.paint_age[s] <= 5]
        self._dir = float(np.mean(tb)) if tb else None
        fits = self._fit_lines(line_xy, rng)
        taken = [False] * len(fits)
        for s in (0, 1):
            prev = self.paint[s] if self.paint_age[s] <= 5 else None
            cand = [(k, f) for k, f in enumerate(fits) if not taken[k]]
            if prev is not None:
                cand = [(k, f, abs(f[0] - prev[0])) for k, f in cand if abs(f[0] - prev[0]) < self.line_gate]
            else:
                cand = [(k, f, abs(f[0])) for k, f in cand if (f[0] > 0 if s == 0 else f[0] <= 0)]
            if cand:
                k, f, _ = min(cand, key=lambda c: c[2])
                taken[k] = True
                self.paint[s] = f if prev is None else 0.5 * prev + 0.5 * f
                self.paint_age[s] = 0
            else:
                self.paint_age[s] += 1
                if self.paint_age[s] > 5:
                    self.paint[s] = None
        # one physical line tracked as both sides (the robot crossed it): keep the fresher one
        if self.paint[0] is not None and self.paint[1] is not None and abs(self.paint[0][0] - self.paint[1][0]) < self.line_gate:
            drop = 1 if self.paint_age[0] <= self.paint_age[1] else 0
            self.paint[drop] = None
            self.paint_age[drop] = 99
        return self.reference()

    @property
    def centre(self):
        """Any painted line tracked (for drawing / old callers): the left one, else the right one."""
        return self.paint[0] if self.paint[0] is not None else self.paint[1]

    def bounds(self):
        """The robot's own lane: nearer of painted line and walkway edge on each side (at x = 0);
        edges dropped if they would leave less than 2 c_min."""
        pl, pr = self.paint
        el = self.left if self.left is not None and self.left[0] > 0 else None
        er = self.right if self.right is not None and self.right[0] < 0 else None
        near = lambda a, b, left: (a if b is None else b if a is None else (a if (a[0] < b[0]) == left else b))
        l, r = near(pl, el, True), near(pr, er, False)
        if l is not None and r is not None and l[0] - r[0] < 2 * self.c_min:
            return pl, pr
        return l, r

    def reference(self):
        y = lambda ln, x: ln[0] + ln[1] * x
        res = {"left": self.left, "right": self.right, "centre": self.centre, "paint": list(self.paint), "valid": False, "source": "none"}
        if self.centre is not None:
            # Own lane from painted lines (and edges): midpoint of the two boundaries (no camera-height
            # scale error, every lateral distance scales alike), or one boundary -+ remembered half.
            l, r = self.bounds()
            half = self.half if self.half else self.default_half
            refs = []
            for x in (self.near, self.far):
                if l is not None and r is not None:
                    refs.append(0.5 * (y(l, x) + y(r, x)))
                elif l is not None:
                    refs.append(y(l, x) - half)
                else:
                    refs.append(y(r, x) + half)
            if l is not None and r is not None:
                hw = 0.5 * (y(l, self.near) - y(r, self.near))
                if self.c_min < hw <= self.max_half:
                    self.half = hw if self.half is None else 0.9 * self.half + 0.1 * hw
            kind = lambda b, side: "-" if b is None else ("line" if b is self.paint[side] else "edge")
            # remember when the lane is a walkway edge on one side and a line on the other: if the
            # (faded) line is then lost, that edge -+ the half width still gives the lane
            k = (kind(l, 0), kind(r, 1))
            self.edge_mem = 0 if k == ("edge", "line") else 1 if k == ("line", "edge") else (None if k == ("line", "line") else self.edge_mem)
            self.edge_mem_age = 0
            yn, yf = refs
            b = (yf - yn) / (self.far - self.near)
            width = (y(l, self.near) - y(r, self.near)) if (l is not None and r is not None) else (2 * half)
            res.update(valid=True, near=yn, far=yf, offset=yn - b * self.near, heading=math.atan(b),
                       width=width, source=f"{kind(l, 0)}|{kind(r, 1)}")
            return res
        # no paint: hold the own lane from the remembered edge side (the edge must still be within
        # about one lane of the robot, else it is another edge)
        self.edge_mem_age += 1
        if self.edge_mem is not None and self.edge_mem_age <= self.edge_hold and self.half:
            e = self.left if self.edge_mem == 0 else self.right
            sgn = -1.0 if self.edge_mem == 0 else 1.0
            if e is not None and abs(y(e, 0.0)) < 2 * self.half + 0.5:
                yn, yf = y(e, self.near) + sgn * self.half, y(e, self.far) + sgn * self.half
                b = (yf - yn) / (self.far - self.near)
                res.update(valid=True, near=yn, far=yf, offset=yn - b * self.near, heading=math.atan(b),
                           width=2 * self.half, source="edge(held)")
                return res
        if self.left is None:
            return res
        refs = []
        for x in (self.near, self.far):
            yl = y(self.left, x)
            if self.right is None:
                refs.append(yl - self.c_max); w = None
                continue
            yr = y(self.right, x); w = yl - yr
            if w <= self.robot_width:
                return res
            if w < self.two_lane:
                refs.append(0.5 * (yl + yr)); continue
            refs.append(yl - float(np.clip(self.alpha * w, self.c_min, max(self.c_max, self.c_min))))
        yn, yf = refs
        b = (yf - yn) / (self.far - self.near)
        res.update(valid=True, near=yn, far=yf, offset=yn - b * self.near, heading=math.atan(b),
                   width=(y(self.left, self.near) - y(self.right, self.near)) if self.right is not None else None,
                   source="edges")
        return res
