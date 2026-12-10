#!/usr/bin/env python3
"""Build the hospital covered-walkway world from hospital_site.py.

    hospital_world.py --out world.sdf [--json boxes.json] [--record DIR]

Writes the Gazebo SDF (with --record: a chase camera on the robot saving frames) and (optionally) a JSON list of the solid boxes, which the
Rust simulator (hdm_core example `site_sim`) loads for fast route checks.

What is modelled (ASSUMED parts as in hospital_site.py):
  * walkway floor, lane paint (visual only, so the LiDAR sees flat ground)
  * 0.12 m edge curbs on both outer edges, open where walkways join
  * roof pillars every 4 m on both edges, roof slab at 2.9-3.0 m
  * buildings, roads and parking (flat), three people
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hospital_site as H  # noqa: E402
import robots  # noqa: E402

CURB_H, CURB_W = 0.12, 0.15
PILLAR, PILLAR_H, PILLAR_STEP = 0.2, 2.8, 4.0
ROOF_Z0, ROOF_Z1 = 2.9, 3.0

# People (x, y, label): standing still. Positions follow the route lanes.
PEOPLE = [
    (90.0, -60.55 + 0.75, "in the left cart lane (robot must pass)"),
    (146.44 - 2.0, -20.0, "on the left pedestrian lane (no reaction expected)"),
    (172.0, 20.82 - 0.75, "in the oncoming cart lane"),
]

START = (0.75, -1.0, -math.pi / 2)   # left cart lane, heading south, just past the connector
# axis each person stands along (the walkway's direction there), for --seed
PEOPLE_ALONG = ["x", "y", "x"]


def randomize(seed, start_x):
    """Repeated runs (--seed): people moved up to 3 m along their walkway and 0.15 m across it, the
    robot's start 0.2 m across its lane and 3° in heading. Seed 0 = the fixed layout."""
    global PEOPLE, START
    import random
    rng = random.Random(seed)
    ppl = []
    for (x, y, lab), ax in zip(PEOPLE, PEOPLE_ALONG):
        da, dc = rng.uniform(-3.0, 3.0), rng.uniform(-0.15, 0.15)
        ppl.append((x + da, y + dc, lab) if ax == "x" else (x + dc, y + da, lab))
    PEOPLE = ppl
    START = (start_x + rng.uniform(-0.2, 0.2), START[1], START[2] + math.radians(rng.uniform(-3.0, 3.0)))


def walkways():
    w = {"route": H.route_centerline()}
    w.update(H.branch_centerlines())
    return w


def inside_other(pt, own, ws, margin=0.05):
    for name, c in ws.items():
        if name == own:
            continue
        d = np.min(np.linalg.norm(c - pt, axis=1))
        if d < H.WALK_W / 2 - margin:
            return True
    return False


def dp(points, eps):
    """Douglas-Peucker polyline simplification."""
    if len(points) < 3:
        return points
    a, b = points[0], points[-1]
    ab = b - a
    n = np.linalg.norm(ab)
    if n < 1e-9:
        d = np.linalg.norm(points - a, axis=1)
    else:
        d = np.abs(ab[0] * (points[:, 1] - a[1]) - ab[1] * (points[:, 0] - a[0])) / n
    i = int(np.argmax(d))
    if d[i] > eps:
        return np.vstack([dp(points[: i + 1], eps)[:-1], dp(points[i:], eps)])
    return np.vstack([a, b])


def runs_outside(poly, own, ws):
    """Split a polyline into pieces that are not inside another walkway."""
    keep = np.array([not inside_other(p, own, ws) for p in poly])
    out, cur = [], []
    for p, k in zip(poly, keep):
        if k:
            cur.append(p)
        elif len(cur) > 1:
            out.append(np.array(cur))
            cur = []
        else:
            cur = []
    if len(cur) > 1:
        out.append(np.array(cur))
    return out


def strip_boxes(poly, width, z0, z1, eps=0.03):
    """Boxes following a polyline (one box per simplified segment)."""
    pts = dp(poly, eps)
    segs = [(a, b) for a, b in zip(pts[:-1], pts[1:]) if float(np.linalg.norm(b - a)) >= 0.05]
    yaws = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in segs]

    def ext(i, j):
        # At a joint the outer corners of two rectangles leave a wedge gap: lengthen each box by
        # (w/2) tan(turn/2) so the outer edges meet (the inner side just overlaps).
        if i < 0 or j >= len(segs):
            return 0.0
        d = abs((yaws[j] - yaws[i] + math.pi) % (2 * math.pi) - math.pi)
        return width / 2 * math.tan(min(d, 1.2) / 2)

    boxes = []
    for k, (a, b) in enumerate(segs):
        u = (b - a) / float(np.linalg.norm(b - a))
        e0, e1 = ext(k - 1, k), ext(k, k + 1)
        a2, b2 = a - u * e0, b + u * e1
        c = (a2 + b2) / 2
        boxes.append(dict(cx=float(c[0]), cy=float(c[1]), yaw=float(yaws[k]),
                          sx=float(np.linalg.norm(b2 - a2)) + 0.02, sy=width, z0=z0, z1=z1))
    return boxes


YELLOW = "0.92 0.74 0.12 1"      # painted centre line as on the real walkways (camera tests)


# Hospital lane layout (user, 2026-12-08), across the walkway looking along the route:
# edge | pedestrian 1 m | solid yellow | going lane 2 m | yellow dashes | return lane 2 m | edge.
# Painted lines as offsets left of the walkway centre line (m) and the robot's going lane.
HOSPITAL_LINES = [(H.WALK_W / 2 - 1.0, "solid"), (H.WALK_W / 2 - 3.0, "dashed")]
HOSPITAL_KEPT = (H.WALK_W / 2 - 3.0, H.WALK_W / 2 - 1.0)
DASH_M, GAP_M = 1.0, 2.0


def elements(yellow=False, hospital=False):
    """All objects as dicts: geometry + 'kind' (solid / visual / roof) + colour.
    yellow: also a solid yellow painted centre line on every walkway (0.10 m wide).
    hospital: the hospital lane lines instead (HOSPITAL_LINES; the route walkway is drawn in its
    travel direction, so its lanes are as the robot sees them)."""
    ws = walkways()
    els = []

    def add(boxes, kind, rgba, name):
        for b in boxes:
            els.append(dict(b, kind=kind, rgba=rgba, name=name))

    for name, c in ws.items():
        add(strip_boxes(c, H.WALK_W, 0.0, 0.004), "visual", "0.78 0.78 0.75 1", f"floor_{name}")
        add(strip_boxes(c, H.WALK_W + 0.6, ROOF_Z0, ROOF_Z1, eps=0.1), "roof", "0.72 0.42 0.36 0.45", f"roof_{name}")
        for side in (1, -1):
            for piece in runs_outside(H.offset(c, side * (H.WALK_W / 2 + CURB_W / 2)), name, ws):
                add(strip_boxes(piece, CURB_W, 0.0, CURB_H), "solid", "0.85 0.85 0.82 1", f"curb_{name}")
            for piece in runs_outside(H.offset(c, side * 1.5), name, ws):
                add(strip_boxes(piece, 0.1, 0.004, 0.006), "visual", "0.97 0.97 0.97 1", f"line_{name}")
            pil = H.offset(c, side * (H.WALK_W / 2 + 0.1))
            step = int(PILLAR_STEP / 0.25)
            for i in range(0, len(pil), step):
                if not inside_other(pil[i], name, ws, margin=-0.3):
                    els.append(dict(cx=float(pil[i][0]), cy=float(pil[i][1]), yaw=0.0, sx=PILLAR, sy=PILLAR, z0=0.0, z1=PILLAR_H,
                                    kind="solid", rgba="0.45 0.49 0.52 1", name=f"pillar_{name}"))
        cl = H.resample(c, 0.25)
        if hospital:
            for d, style in HOSPITAL_LINES:
                for piece in runs_outside(H.offset(cl, d), name, ws):
                    if style == "solid":
                        add(strip_boxes(piece, 0.10, 0.004, 0.0065), "visual", YELLOW, f"yellow_{name}")
                        continue
                    n_dash, period = int(DASH_M / 0.25), int((DASH_M + GAP_M) / 0.25)
                    for i in range(0, len(piece) - n_dash, period):
                        add(strip_boxes(piece[i:i + n_dash + 1], 0.10, 0.004, 0.0065), "visual", YELLOW, f"ydash_{name}")
        if yellow and not hospital:
            for piece in runs_outside(cl, name, ws):
                add(strip_boxes(piece, 0.10, 0.004, 0.0065), "visual", YELLOW, f"yellow_{name}")
        for piece in runs_outside(cl, name, ws):
            # dashed centre line: 2 m dash, 2 m gap
            for i in range(0, len(piece) - 8, 16):
                add(strip_boxes(piece[i:i + 9], 0.1, 0.004, 0.006), "visual", "0.97 0.97 0.97 1", f"centre_{name}")

    for name, x0, x1, y0, y1, h in H.BUILDINGS_PX:
        a, b, c0, d = H.rect_m(x0, x1, y0, y1)
        els.append(dict(cx=(a + b) / 2, cy=(c0 + d) / 2, yaw=0.0, sx=b - a, sy=d - c0, z0=0.0, z1=h,
                        kind="solid", rgba="0.78 0.80 0.84 1", name=name))
    for name, x0, x1, y0, y1 in H.ROADS_PX:
        a, b, c0, d = H.rect_m(x0, x1, y0, y1)
        els.append(dict(cx=(a + b) / 2, cy=(c0 + d) / 2, yaw=0.0, sx=b - a, sy=d - c0, z0=0.0, z1=0.003,
                        kind="visual", rgba="0.45 0.46 0.48 1", name=name))
    for name, x0, x1, y0, y1 in H.PARKING_PX:
        a, b, c0, d = H.rect_m(x0, x1, y0, y1)
        els.append(dict(cx=(a + b) / 2, cy=(c0 + d) / 2, yaw=0.0, sx=b - a, sy=d - c0, z0=0.0, z1=0.002,
                        kind="visual", rgba="0.70 0.64 0.55 1", name=name))
    for i, (x, y, _) in enumerate(PEOPLE):
        els.append(dict(cx=x, cy=y, yaw=0.0, sx=0.5, sy=0.5, z0=0.0, z1=1.7, kind="person", rgba="0.90 0.30 0.30 1",
                        name=f"person_{i}"))
    return els


def sdf_box(i, e):
    sx, sy, h = e["sx"], e["sy"], e["z1"] - e["z0"]
    pose = f'{e["cx"]:.3f} {e["cy"]:.3f} {(e["z0"] + e["z1"]) / 2:.4f} 0 0 {e["yaw"]:.5f}'
    mat = f'<material><ambient>{e["rgba"]}</ambient><diffuse>{e["rgba"]}</diffuse></material>'
    if e["kind"] == "person":
        geo = f"<cylinder><radius>{sx / 2}</radius><length>{h}</length></cylinder>"
    else:
        geo = f"<box><size>{sx:.3f} {sy:.3f} {h:.4f}</size></box>"
    col = f'<collision name="c{i}"><pose>{pose}</pose><geometry>{geo}</geometry></collision>' if e["kind"] in ("solid", "person") else ""
    extra = "<transparency>0.55</transparency><visibility_flags>2</visibility_flags>" if e["kind"] == "roof" else ""
    return f'{col}<visual name="v{i}"><pose>{pose}</pose><geometry>{geo}</geometry>{mat}{extra}</visual>'


# Front stereo (RGB-D) camera on the LiDAR mount, as in the simulator's camera model
# (hdm_core/examples/common/camera.rs): 90 x 60 deg, pitched down 15 deg, depth 0.3-10 m.
FRONT_CAM = """
        <sensor name="front_cam" type="rgbd_camera"><pose>0.03 0 -0.04 0 0.2618 0</pose>
          <update_rate>10</update_rate><always_on>true</always_on><topic>/front_cam</topic>
          <gz_frame_id>lidar_link</gz_frame_id>
          <camera><horizontal_fov>1.5708</horizontal_fov><visibility_mask>1</visibility_mask>
            <image><width>640</width><height>370</height></image>
            <clip><near>0.1</near><far>60</far></clip>
            <depth_camera><clip><near>0.3</near><far>10</far></clip></depth_camera>
            <noise><type>gaussian</type><mean>0</mean><stddev>0.007</stddev></noise></camera>
        </sensor>"""


# Wide CSI camera of the camera-only system (Raspberry Pi 5): RGB only, 102 x 67 deg (Camera Module 3
# Wide class), 640 x 360 at 10 Hz, on a mast 0.8 m above the floor, 0.3 m ahead of the base, pitched
# down 15 deg. Its own link so the mast height does not depend on the LiDAR mount.
CSI_X, CSI_Z, CSI_PITCH_DEG, CSI_HFOV_DEG, CSI_W, CSI_H = 0.3, 0.8, 15.0, 102.0, 640, 360
def csi_cam(pitch_deg=CSI_PITCH_DEG):
    return CSI_CAM_T.replace("{PITCH}", f"{math.radians(pitch_deg):.5f}")


CSI_CAM_T = f"""
      <link name="csi_link"><pose>{CSI_X} 0 {CSI_Z} 0 {{PITCH}} 0</pose>
        <inertial><mass>0.05</mass><inertia><ixx>1e-5</ixx><iyy>1e-5</iyy><izz>1e-5</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
        <visual name="v"><geometry><box><size>0.03 0.08 0.03</size></box></geometry></visual>
        <sensor name="csi" type="camera"><update_rate>10</update_rate><always_on>true</always_on><topic>/csi/image</topic>
          <gz_frame_id>csi_link</gz_frame_id>
          <camera><horizontal_fov>{math.radians(CSI_HFOV_DEG):.5f}</horizontal_fov><visibility_mask>1</visibility_mask>
            <image><width>{CSI_W}</width><height>{CSI_H}</height><format>R8G8B8</format></image>
            <clip><near>0.05</near><far>60</far></clip>
            <noise><type>gaussian</type><mean>0</mean><stddev>0.01</stddev></noise></camera>
        </sensor>
      </link>
      <joint name="csi_joint" type="fixed"><parent>base_link</parent><child>csi_link</child></joint>"""


def world(els, record_dir=None, robot="medium", camera=False, csi=False, csi_pitch=CSI_PITCH_DEG):
    sx, sy, syaw = START
    body = "\n".join(sdf_box(i, e) for i, e in enumerate(els))
    preset = robots.PRESETS[robot]
    robot = robots.sdf(robot).format(sx=sx, sy=sy, syaw=syaw)
    if csi:
        i = robot.index('<joint name="lidar_joint"')
        j = robot.index("</joint>", i) + len("</joint>")
        robot = robot[:j] + csi_cam(csi_pitch) + robot[j:]
    if camera:
        i = robot.index('<joint name="lidar_joint"')
        j = robot.rindex("</link>", 0, i)            # end of lidar_link
        robot = robot[:j] + FRONT_CAM.strip("\n") + "\n      " + robot[j:]
    back, up = -(preset["length"] / 2 + 4.1), max(3.4, preset["body_z"][1] + 2.4)
    cam = ""
    if record_dir:
        # Chase camera riding on the robot: behind and above, looking forward and down.
        # visibility_mask 1 hides the roof (visibility_flags 2) so the walkway stays visible.
        chase = f"""
        <sensor name="chase" type="camera"><pose>{back:.2f} 0 {up:.2f} 0 0.42 0</pose>
          <update_rate>3</update_rate><always_on>true</always_on><topic>/chase</topic>
          <camera><horizontal_fov>1.2</horizontal_fov><visibility_mask>1</visibility_mask>
            <image><width>960</width><height>540</height><format>R8G8B8</format></image>
            <clip><near>0.3</near><far>120</far></clip>
            <save enabled="true"><path>{os.path.abspath(record_dir)}</path></save></camera>
        </sensor>
      </link>"""
        robot = robot.replace("\n      </link>", chase, 1)   # first link = base_link
    return f"""<?xml version="1.0"?>
<!-- Generated by hdm_sim/scripts/hospital_world.py from hospital_site.py (real scale, metres). -->
<sdf version="1.9">
  <world name="hospital_walkway">
    <physics name="4ms" type="ignored"><max_step_size>0.004</max_step_size><real_time_factor>1.0</real_time_factor></physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
    <scene><ambient>0.65 0.65 0.65 1</ambient><background>0.75 0.85 0.95 1</background><shadows>false</shadows></scene>
    <light type="directional" name="sun"><cast_shadows>false</cast_shadows><pose>0 0 50 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse><specular>0.2 0.2 0.2 1</specular><direction>-0.4 0.3 -0.9</direction></light>
    <model name="ground"><static>true</static><link name="link">
      <collision name="c"><geometry><plane><normal>0 0 1</normal><size>600 600</size></plane></geometry>
        <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface></collision>
      <visual name="v"><geometry><plane><normal>0 0 1</normal><size>600 600</size></plane></geometry>
        <material><ambient>0.48 0.62 0.40 1</ambient><diffuse>0.48 0.62 0.40 1</diffuse></material></visual>
    </link></model>
    <model name="site"><static>true</static><link name="link">
{body}
    </link></model>{robot}{cam}
  </world>
</sdf>
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--json")
    ap.add_argument("--record")
    ap.add_argument("--camera", action="store_true", help="add the front RGB-D camera")
    ap.add_argument("--csi", action="store_true", help="add the wide CSI camera of the camera-only system")
    ap.add_argument("--no-lines", action="store_true", help="leave out the painted lane and centre lines")
    ap.add_argument("--csi-pitch", type=float, default=CSI_PITCH_DEG, help="CSI camera downward tilt (deg)")
    ap.add_argument("--yellow-line", action="store_true", help="add a solid yellow painted centre line (camera tests)")
    ap.add_argument("--hospital-lanes", action="store_true",
                    help="hospital lane lines: solid yellow 1 m from the left edge, yellow dashes 3 m from it")
    ap.add_argument("--seed", type=int, default=0, help="randomize people and start (repeated runs); 0 = fixed")
    ap.add_argument("--robot", default="medium", choices=list(robots.PRESETS), help="robot preset (robots.py)")
    a = ap.parse_args()
    # the robot starts in its lane: hospital lanes put the going lane's centre at +0.5 m
    start_x = 0.5 * (HOSPITAL_KEPT[0] + HOSPITAL_KEPT[1]) if a.hospital_lanes else START[0]
    if a.seed or a.hospital_lanes:
        randomize(a.seed, start_x) if a.seed else globals().update(START=(start_x, START[1], START[2]))
    els = elements(a.yellow_line, a.hospital_lanes)
    if a.no_lines:
        els = [e for e in els if not e['name'].startswith(('line_', 'centre_'))]
    if a.record:
        os.makedirs(a.record, exist_ok=True)
    with open(a.out, "w") as f:
        f.write(world(els, a.record, a.robot, a.camera, a.csi, a.csi_pitch))
    if a.json:
        def kind(e):
            n = e["name"]
            return next((k for k in ("curb", "pillar", "person") if n.startswith(k)), "building")
        solid = [dict(cx=e["cx"], cy=e["cy"], yaw=e["yaw"], sx=e["sx"], sy=e["sy"], z0=e["z0"], z1=e["z1"], k=kind(e))
                 for e in els if e["kind"] in ("solid", "person")]
        # centre line of the route walkway (for walking people in randomized runs) and the goal
        cl = H.resample(H.route_centerline(), 0.5)
        json.dump(dict(start=START, route=H.ROUTE_STRING, boxes=solid, walk_w=H.WALK_W, lane_offset=H.ROBOT_LANE_OFFSET,
                       centerline=[[round(float(x), 3), round(float(y), 3)] for x, y in cl],
                       goal=[float(v) for v in H.to_m(H.ROUTE_PX)[-1]],
                       # painted lines left of the centre line and the robot's kept lane (eval_lane_monitor.py)
                       lines=[[d, st] for d, st in HOSPITAL_LINES] if a.hospital_lanes else ([[0.0, "solid"]] if a.yellow_line else []),
                       kept=list(HOSPITAL_KEPT) if a.hospital_lanes else [0.0, H.WALK_W / 2]), open(a.json, "w"))
    kinds = {}
    for e in els:
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    print(f"wrote {a.out}: {len(els)} elements {kinds}")
