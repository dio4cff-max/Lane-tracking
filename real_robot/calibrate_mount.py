#!/usr/bin/env python3
"""Estimate where the 3D LiDAR sits on the robot (hdm.yaml mount.*) from a recorded drive.

    bag_to_scans.py BAG scans.bin                        (hdm_sim/scripts; LiDAR in its own frame + /odom)
    calibrate_mount.py scans.bin [--mount-x 0.2] [--yaml out.yaml]

Drive for this: flat floor, walls / pillars / furniture within ~10 m, about a minute: straight
stretches AND turns both ways (turns make the sideways offset observable), slowly (<= 0.5 m/s).

* height z, roll, pitch: a plane fitted robustly (RANSAC + refit) to the floor 1-4 m around the
  sensor in every scan; median over scans.
* yaw and sideways offset y (and x, if the drive has enough turning): 2D hand-eye calibration.
  Each pair of scans ~0.5 s apart is registered (ICP on the levelled points 0.3-2 m above the
  floor) -> sensor motion B; the odometry gives robot motion A; the mount X satisfies A X = X B.
  Translation part: (R_A - I) m - R_yaw t_B = -t_A, linear in (m_x, m_y, cos yaw, sin yaw).
  Odometry scale errors bias m; pairs with a small ICP residual and turning are weighted up.
The mis-mount study in the paper (0.3 m, 3 deg unknown to the node -> no Gazebo run reached the
goal) is why this matters. Check the result against a tape measure before using it.
"""
import argparse
import math
import struct
import sys

import numpy as np
from scipy.spatial import cKDTree


def read_scans(path, every=1):
    b = open(path, "rb").read()
    o, k, out = 0, 0, []
    while o + 28 <= len(b):
        t, x, y, yaw, v, n = struct.unpack_from("<dffffI", b, o)
        o += 28
        if k % every == 0:
            p = np.frombuffer(b, dtype="<f4", count=3 * n, offset=o).reshape(n, 3)
            p = p[np.isfinite(p).all(1)].astype(np.float64)
            out.append((t, np.array([x, y, yaw]), v, p))
        o += 12 * n
        k += 1
    return out


def fit_floor(p, rng, h_guess):
    """Plane n.x = d (n up) through floor points 1-4 m away; returns (n, d) or None."""
    r = np.hypot(p[:, 0], p[:, 1])
    c = p[(r > 1.0) & (r < 4.0) & (np.abs(p[:, 2] + h_guess) < 0.35)]
    if len(c) < 100:
        return None
    best, best_in = None, 0
    for _ in range(60):
        s = c[rng.choice(len(c), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-6:
            continue
        n /= np.linalg.norm(n)
        if n[2] < 0:
            n = -n
        if n[2] < math.cos(math.radians(15)):
            continue
        d = n @ s[0]
        inl = np.abs(c @ n - d) < 0.02
        if inl.sum() > best_in:
            best, best_in = inl, inl.sum()
    if best is None or best_in < 0.3 * len(c):
        return None
    q = c[best]
    m = q.mean(0)
    _, _, vt = np.linalg.svd(q - m)
    n = vt[2] if vt[2][2] > 0 else -vt[2]
    return n, n @ m


def level_rot(n):
    """Rotation taking the floor normal n to +z (roll/pitch removed, yaw kept)."""
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(n, z), n @ z
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def structure_2d(p, R, h, voxel=0.08):
    """Levelled points 0.3-2 m above the floor, 1-15 m away, voxel-thinned, as 2D."""
    q = p @ R.T
    z = q[:, 2] + h
    r = np.hypot(q[:, 0], q[:, 1])
    q = q[(z > 0.3) & (z < 2.0) & (r < 15.0) & (r > 1.0), :2]   # r > 1 m: not the robot's own body
    if len(q) == 0:
        return q
    _, i = np.unique(np.floor(q / voxel).astype(np.int64), axis=0, return_index=True)
    return q[i]


def icp2d(src, dst, init, iters=30, gate=0.5):
    """Transform (th, tx, ty) with dst ~ R src + t. Returns (th, t, rms, inlier fraction)."""
    tree = cKDTree(dst)
    th, t = init[0], np.array(init[1:], dtype=float)
    for k in range(iters):
        c, s = math.cos(th), math.sin(th)
        q = src @ np.array([[c, -s], [s, c]]).T + t
        d, j = tree.query(q, distance_upper_bound=gate)
        m = np.isfinite(d)
        if m.sum() < 30:
            return None
        a, b = src[m], dst[j[m]]
        ma, mb = a.mean(0), b.mean(0)
        H = (a - ma).T @ (b - mb)
        th = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        c, s = math.cos(th), math.sin(th)
        t = mb - np.array([[c, -s], [s, c]]) @ ma
        gate = max(0.15, gate * 0.8)
    return th, t, float(np.sqrt(np.mean(d[m] ** 2))), float(m.mean())


def rel(a, b):
    """Pose b expressed in the frame of pose a (x, y, yaw)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, math.atan2(math.sin(b[2] - a[2]), math.cos(b[2] - a[2]))])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scans")
    ap.add_argument("--mount-x", type=float, default=None, help="measured x (m); fixed instead of estimated")
    ap.add_argument("--height-guess", type=float, default=0.45)
    ap.add_argument("--gap", type=float, default=0.5, help="seconds between the scans of a pair")
    ap.add_argument("--every", type=int, default=1, help="use every Nth scan")
    ap.add_argument("--yaml", help="write mount: {...} here")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    scans = read_scans(a.scans, a.every)
    if len(scans) < 20:
        sys.exit(f"only {len(scans)} scans")
    # ---- floor: height, roll, pitch
    planes = [fit_floor(p, rng, a.height_guess) for _, _, _, p in scans]
    ok = [q for q in planes if q is not None]
    if len(ok) < 10:
        sys.exit("floor not found in enough scans (is the sensor height near --height-guess?)")
    N = np.array([q[0] for q in ok])
    D = np.array([q[1] for q in ok])
    n = np.median(N, 0)
    n /= np.linalg.norm(n)
    h = -float(np.median(D))
    # hdm_core mount: sensor -> base = Rz(yaw) Ry(pitch) Rx(roll) (pitch + = nose down), so the floor
    # normal (base +z) seen in the sensor frame is (-sin p, cos p sin r, cos p cos r)
    pitch = math.atan2(-n[0], math.hypot(n[1], n[2]))
    roll = math.atan2(n[1], n[2])
    R = level_rot(n)
    print(f"floor: {len(ok)}/{len(scans)} scans, height {h:.3f} m (sd {np.std(D) * 100:.1f} cm), "
          f"roll {math.degrees(roll):+.2f} deg, pitch {math.degrees(pitch):+.2f} deg (nose down +)")
    # ---- hand-eye: yaw, y (x)
    st = [structure_2d(p, R, h) for _, _, _, p in scans]
    ts = np.array([s[0] for s in scans])
    rows, rhs, wts, used, rot_sum = [], [], [], 0, 0.0
    mx0 = a.mount_x if a.mount_x is not None else 0.2
    for i in range(len(scans)):
        j = int(np.searchsorted(ts, ts[i] + a.gap))
        if j >= len(scans) or len(st[i]) < 50 or len(st[j]) < 50:
            continue
        A = rel(scans[i][1], scans[j][1])
        if math.hypot(A[0], A[1]) < 0.05 and abs(A[2]) < math.radians(2):
            continue   # standing: nothing to learn
        # predicted sensor motion with the prior mount (x = mx0, y = 0, yaw = 0): B = X^-1 A X
        cA, sA = math.cos(A[2]), math.sin(A[2])
        m0 = np.array([mx0, 0.0])
        tB0 = np.array([[cA, -sA], [sA, cA]]) @ m0 + A[:2] - m0
        r = icp2d(st[j], st[i], (A[2], tB0[0], tB0[1]))
        if r is None or r[2] > 0.08 or r[3] < 0.5:
            continue
        thB, tB, rms, frac = r
        if abs(math.atan2(math.sin(thB - A[2]), math.cos(thB - A[2]))) > math.radians(3):
            continue   # odometry and LiDAR disagree on the turn: slip or a bad match
        w = frac / (0.02 + rms)
        rows += [[cA - 1, -sA, -tB[0], tB[1]], [sA, cA - 1, -tB[1], -tB[0]]]
        rhs += [-A[0], -A[1]]
        wts += [w, w]
        used += 1
        rot_sum += abs(A[2])
    if used < 10:
        sys.exit(f"only {used} usable scan pairs: drive more, with turns, near walls or pillars")
    M, b, W = np.array(rows), np.array(rhs), np.sqrt(np.array(wts))
    if a.mount_x is not None:   # x measured: move its column to the right-hand side
        b = b - M[:, 0] * a.mount_x
        M = M[:, 1:]
    sol, *_ = np.linalg.lstsq(M * W[:, None], b * W, rcond=None)
    c, s = sol[-2], sol[-1]
    yaw = math.atan2(s, c)
    # refit the offsets with the yaw fixed (c, s on the unit circle)
    cs = np.array([math.cos(yaw), math.sin(yaw)])
    b2 = b - M[:, -2:] @ cs
    off, *_ = np.linalg.lstsq(M[:, :-2] * W[:, None], b2 * W, rcond=None)
    mx = a.mount_x if a.mount_x is not None else float(off[0])
    my = float(off[-1])
    res = (M[:, :-2] @ off + M[:, -2:] @ cs - b)
    print(f"hand-eye: {used} scan pairs, turning {math.degrees(rot_sum):.0f} deg in total, |scale| {math.hypot(c, s):.3f} "
          f"(1 = odometry and LiDAR agree on distance), residual {np.sqrt(np.mean(res ** 2)) * 100:.1f} cm")
    if rot_sum < math.radians(180):
        print("  warning: little turning -> the offsets (x, y) are poorly determined; drive turns both ways")
    print(f"mount: x {mx:.3f}{' (given)' if a.mount_x is not None else ''}  y {my:+.3f}  z {h:.3f}  "
          f"roll {roll:+.4f}  pitch {pitch:+.4f}  yaw {yaw:+.4f} rad ({math.degrees(yaw):+.2f} deg)")
    if a.yaml:
        with open(a.yaml, "w") as f:
            f.write(f"# calibrate_mount.py {a.scans}: {used} pairs, check against a tape measure\n")
            f.write(f"mount:\n  x: {mx:.3f}\n  y: {my:.3f}\n  z: {h:.3f}\n  roll: {roll:.4f}\n  pitch: {pitch:.4f}\n  yaw: {yaw:.4f}\n")
        print("wrote", a.yaml)


if __name__ == "__main__":
    main()
