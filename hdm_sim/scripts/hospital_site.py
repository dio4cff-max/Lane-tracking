"""Real-scale geometry of the hospital covered walkway, traced from a Google Maps
satellite screenshot (1836 x 829 px).

Scale: the map's 20 m scale bar is 73 px  ->  0.274 m/px. Checked against parked
cars (about 16 px = 4.4 m long).

Frame: origin = where the pathology-building connector meets the main walkway
(robot start). x = east, y = north, metres.

Everything marked ASSUMED is not visible from above (the roof hides it) and must
be confirmed on site.
"""
import numpy as np

SCALE = 20.0 / 73.0               # m per pixel
ORIGIN_PX = (620.5, 478.0)


def m(px, py):
    """Satellite pixel -> metres."""
    return ((px - ORIGIN_PX[0]) * SCALE, (ORIGIN_PX[1] - py) * SCALE)


def px(x, y):
    """Metres -> satellite pixel."""
    return (ORIGIN_PX[0] + x / SCALE, ORIGIN_PX[1] - y / SCALE)


# --- Covered walkway -------------------------------------------------------
WALK_W = 5.0                      # roof width measured 4.9-5.5 m
# ASSUMED cross-section, left to right in the direction of travel:
LANES = [("pedestrian", 1.0), ("cart", 1.5), ("cart", 1.5), ("pedestrian", 1.0)]
BEND_R = 5.0                      # centreline radius of the rounded corners
ROBOT_LANE_OFFSET = WALK_W / 2 - LANES[0][1] - LANES[1][1] / 2   # +0.75 m: centre of left cart lane

# Route of the medicine / linen carts: pathology building -> medical excellence building.
ROUTE_PX = [(620.5, 478), (620.5, 544), (732, 544), (732, 699), (1155, 699), (1155, 403), (1335, 403), (1335, 258)]
ROUTE_TURNS = ["left", "right", "left", "left", "right", "left"]
ROUTE_STRING = ";".join(f"{t}@1" for t in ROUTE_TURNS)
START_Y = -1.0   # robot start, metres south of the route origin (see hospital_world.START)


def route_map_string():
    """Route with map distances: each leg's length from the previous corner (start for leg 1)
    to the next cross walkway's centre line, e.g. 'left@1:17.1;right@1:30.6;...'."""
    pts = [((x - ORIGIN_PX[0]) * SCALE, (ORIGIN_PX[1] - y) * SCALE) for x, y in ROUTE_PX]
    legs = []
    for i, t in enumerate(ROUTE_TURNS):
        a, b = pts[i], pts[i + 1]
        d = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
        if i == 0:
            d += START_Y   # start is START_Y past the origin
        legs.append(f"{t}@1:{d:.1f}")
    return ";".join(legs)


def round_trip_string(uturn_before_end=3.0):
    """There and back: the outward route, wait + U-turn `uturn_before_end` m before the end
    of the last walkway, the same turns in reverse order with left/right swapped, and a
    stop back at the start."""
    pts = [((x - ORIGIN_PX[0]) * SCALE, (ORIGIN_PX[1] - y) * SCALE) for x, y in ROUTE_PX]
    seg = [((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5 for a, b in zip(pts[:-1], pts[1:])]
    out = route_map_string().split(";")
    u = seg[-1] - uturn_before_end
    out.append(f"uturn:{u:.1f}")
    flip = {"left": "right", "right": "left"}
    back = [u] + seg[-2:0:-1]            # U-turn point -> last corner, then corner to corner
    for t, d in zip(reversed(ROUTE_TURNS), back):
        out.append(f"{flip[t]}@1:{d:.1f}")
    out.append(f"stop:{seg[0] + START_Y:.1f}")
    return ";".join(out)

# Other covered walkways (not on the route)
BRANCHES_PX = {
    "to north building": [(620.5, 478), (620.5, 225), (548, 225)],
    "pathology connector": [(545, 478), (620.5, 478)],
    "south branch": [(1155, 699), (1155, 772)],
}

# --- Buildings (px rectangles x0, x1, y0, y1) and rough heights -------------
BUILDINGS_PX = [
    ("North building", 422, 546, 175, 395, 9.0),
    ("Pathology building", 398, 547, 437, 610, 10.0),
    ("Pathology annex", 337, 400, 484, 583, 7.0),
    ("Pathology store", 395, 450, 621, 660, 5.0),
    ("Middle building", 960, 1133, 510, 665, 10.0),
    ("Shop (7-Eleven)", 1172, 1292, 280, 378, 5.0),
    ("Medical Excellence (main)", 1300, 1565, 0, 248, 25.0),
    ("Medical Excellence (west wing)", 1228, 1300, 0, 120, 20.0),
    ("Small building", 1247, 1283, 198, 247, 5.0),
]

# --- Ground areas (visual only) ---------------------------------------------
ROADS_PX = [
    ("west road", 648, 690, 0, 735),
    ("south road", 0, 1836, 732, 772),
    ("east road", 1615, 1660, 0, 829),
]
ROAD_CROSSING_PX = (648, 690, 535, 553)   # walkway crosses the west road here
PARKING_PX = [
    ("parking west", 548, 612, 230, 610),
    ("parking middle", 745, 955, 515, 690),
    ("parking east", 1172, 1575, 420, 728),
    ("parking north", 1340, 1610, 255, 400),
]


# --- Geometry helpers ---------------------------------------------------------
def to_m(poly_px):
    return np.array([m(*p) for p in poly_px], float)


def fillet(poly, r, step=0.25):
    """Polyline with every corner replaced by an arc of radius r (sampled)."""
    p = [np.asarray(q, float) for q in poly]
    out = [p[0]]
    for i in range(1, len(p) - 1):
        a, b, c = p[i - 1], p[i], p[i + 1]
        d1 = (b - a) / np.linalg.norm(b - a)
        d2 = (c - b) / np.linalg.norm(c - b)
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        th = np.arccos(np.clip(d1 @ d2, -1.0, 1.0))
        if th < 1e-3:
            out.append(b)
            continue
        t = min(r * np.tan(th / 2), 0.45 * np.linalg.norm(b - a), 0.45 * np.linalg.norm(c - b))
        rr = t / np.tan(th / 2)
        s, e = b - d1 * t, b + d2 * t
        n = np.array([-d1[1], d1[0]]) * np.sign(cross)
        ctr = s + n * rr
        a0 = np.arctan2(*(s - ctr)[::-1])
        a1 = np.arctan2(*(e - ctr)[::-1])
        da = np.arctan2(np.sin(a1 - a0), np.cos(a1 - a0))
        k = max(2, int(abs(da) * rr / step))
        out += [ctr + rr * np.array([np.cos(a0 + da * j / k), np.sin(a0 + da * j / k)]) for j in range(k + 1)]
    out.append(p[-1])
    return resample(np.array(out), step)


def resample(poly, step):
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.arange(0.0, s[-1], step)
    t = np.append(t, s[-1])
    return np.column_stack([np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])])


def offset(poly, d):
    """Offset to the left of the travel direction by d metres (negative = right)."""
    tang = np.gradient(poly, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    return poly + d * np.column_stack([-tang[:, 1], tang[:, 0]])


def length(poly):
    return float(np.sum(np.linalg.norm(np.diff(poly, axis=0), axis=1)))


def rect_m(x0, x1, y0, y1):
    (ax, ay), (bx, by) = m(x0, y1), m(x1, y0)
    return ax, bx, ay, by       # x0, x1, y0, y1 in metres (y0 < y1)


def route_centerline():
    return fillet(to_m(ROUTE_PX), BEND_R)


def branch_centerlines():
    return {k: fillet(to_m(v), BEND_R) for k, v in BRANCHES_PX.items()}
