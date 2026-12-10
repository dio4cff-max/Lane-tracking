#!/usr/bin/env python3
"""Robot presets for simulation: one place for body size, drive, LiDAR and limits.

Every preset gives
  * the Gazebo SDF of the robot (diff drive + 3D LiDAR), and
  * the matching hdm_core parameters (robot.* and mount.*), so the node always
    knows the real footprint and sensor position of the robot it drives.

    robots.py list
    robots.py params NAME [BASE.yaml] OUT.yaml   # BASE (e.g. hospital.yaml) + this robot
    robots.py lidar NAME                         # "beams,vmin_deg,vmax_deg,x,z" for the Rust sim
    robots.py sdf NAME > robot.sdf               # SDF snippet (pose placeholders {sx} {sy} {syaw})
    robots.py airsim NAME BASE.json OUT.json     # AirSim settings: this robot's LiDAR (+ CSI camera)
    robots.py body NAME                          # "length width z0 z1 lidar_z" (AirSim body box)

Sizes other than "medium" are ASSUMED, typical of the class, not measured from a
specific product. Add the real robot as a new preset (all values in metres, kg,
m/s, m/s^2, rad/s).
"""
import math
import os
import sys

import yaml

PRESETS = {
    "compact": dict(
        desc="หุ่นส่งของขนาดเล็ก (ตู้ส่งยา/เอกสาร)", length=0.55, width=0.45, body_z=(0.08, 0.38), mass=15,
        wheel_r=0.08, track=0.48,
        lidar=dict(x=0.10, z=0.45, beams=16, vmin=-15, vmax=15, range=30),
        limits=dict(max_speed=0.8, max_accel=0.4, max_decel=0.8, max_yaw_rate=1.0, max_lat_accel=0.5)),
    "medium": dict(
        desc="หุ่นที่ใช้ทดสอบมาตลอด (ค่าเริ่มต้น)", length=0.8, width=0.6, body_z=(0.10, 0.40), mass=25,
        wheel_r=0.10, track=0.65,
        lidar=dict(x=0.20, z=0.45, beams=16, vmin=-15, vmax=15, range=30),
        limits=dict(max_speed=1.0, max_accel=0.4, max_decel=0.8, max_yaw_rate=1.0, max_lat_accel=0.5)),
    "cart": dict(
        desc="AMR แบบตู้ขนยา/ผ้า ตัวสูง LiDAR บนหลังคาตู้", length=1.2, width=0.7, body_z=(0.12, 1.00), mass=80,
        wheel_r=0.10, track=0.62,
        lidar=dict(x=0.30, z=1.10, beams=32, vmin=-25, vmax=15, range=40),
        limits=dict(max_speed=0.8, max_accel=0.3, max_decel=0.6, max_yaw_rate=0.8, max_lat_accel=0.4)),
    "tug": dict(
        desc="หุ่นลากรถเข็น (ตัวยาว) LiDAR หน้ารถ", length=1.6, width=0.8, body_z=(0.12, 0.50), mass=120,
        wheel_r=0.125, track=0.70,
        lidar=dict(x=0.55, z=0.60, beams=16, vmin=-15, vmax=15, range=30),
        limits=dict(max_speed=0.8, max_accel=0.3, max_decel=0.6, max_yaw_rate=0.7, max_lat_accel=0.35)),
}


def _box_inertia(m, sx, sy, sz):
    return m * (sy * sy + sz * sz) / 12, m * (sx * sx + sz * sz) / 12, m * (sx * sx + sy * sy) / 12


def sdf(name):
    """Robot model SDF. Keeps {sx} {sy} {syaw} as str.format placeholders for the pose.
    The first `</link>` closes base_link (hospital_world.py inserts a chase camera there)."""
    r = PRESETS[name]
    L, W = r["length"], r["width"]
    z0, z1 = r["body_z"]
    H = z1 - z0
    zc = (z0 + z1) / 2
    ixx, iyy, izz = _box_inertia(r["mass"], L, W, H)
    wr, tr = r["wheel_r"], r["track"]
    cr = wr / 2                     # caster radius, base_link level with the wheel axles
    cx = L / 2 - 0.1
    li = r["lidar"]
    # mounting error test (run_sim.sh: LIDAR_DY m to the left, LIDAR_DYAW deg): only the simulated
    # sensor moves; the node's mount.* parameters stay as they are, as with a mis-installed LiDAR
    mount_dy = float(os.environ.get("LIDAR_DY", "0") or 0)
    mount_dyaw = math.radians(float(os.environ.get("LIDAR_DYAW", "0") or 0))
    vmin, vmax = math.radians(li["vmin"]), math.radians(li["vmax"])
    mat = lambda c: f"<material><ambient>{c}</ambient><diffuse>{c}</diffuse></material>"  # noqa: E731
    wheel = lambda side, y: f"""
      <link name="{side}_wheel"><pose>0 {y:.3f} {wr} -1.5708 0 0</pose>
        <inertial><mass>{max(1.0, r["mass"] / 25):.2f}</mass><inertia><ixx>0.003</ixx><iyy>0.003</iyy><izz>0.005</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
        <collision name="c"><geometry><cylinder><radius>{wr}</radius><length>0.05</length></cylinder></geometry>
          <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface></collision>
        <visual name="v"><geometry><cylinder><radius>{wr}</radius><length>0.05</length></cylinder></geometry>{mat("0.1 0.1 0.1 1")}</visual>
      </link>"""  # noqa: E731
    out = f"""
    <model name="amr">
      <pose>{{sx}} {{sy}} 0 0 0 {{syaw}}</pose>
      <link name="base_link">
        <inertial><pose>0 0 {zc:.3f} 0 0 0</pose><mass>{r["mass"]}</mass>
          <inertia><ixx>{ixx:.3f}</ixx><iyy>{iyy:.3f}</iyy><izz>{izz:.3f}</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
        <collision name="chassis"><pose>0 0 {zc:.3f} 0 0 0</pose><geometry><box><size>{L} {W} {H:.3f}</size></box></geometry></collision>
        <visual name="chassis_visual"><pose>0 0 {zc:.3f} 0 0 0</pose><geometry><box><size>{L} {W} {H:.3f}</size></box></geometry>{mat("1 0.5 0.05 1")}</visual>
        <visual name="heading"><pose>{L / 2 - 0.12:.3f} 0 {z1 + 0.005:.3f} 0 0 0</pose><geometry><box><size>0.18 {W * 0.66:.3f} 0.01</size></box></geometry>{mat("1 1 1 1")}</visual>
        <collision name="caster_front"><pose>{cx:.3f} 0 {cr} 0 0 0</pose><geometry><sphere><radius>{cr}</radius></sphere></geometry>
          <surface><friction><ode><mu>0</mu><mu2>0</mu2></ode></friction></surface></collision>
        <collision name="caster_back"><pose>{-cx:.3f} 0 {cr} 0 0 0</pose><geometry><sphere><radius>{cr}</radius></sphere></geometry>
          <surface><friction><ode><mu>0</mu><mu2>0</mu2></ode></friction></surface></collision>
      </link>{wheel("left", tr / 2)}{wheel("right", -tr / 2)}
      <joint name="left_wheel_joint" type="revolute"><parent>base_link</parent><child>left_wheel</child>
        <axis><xyz expressed_in="__model__">0 1 0</xyz><limit><lower>-1e16</lower><upper>1e16</upper></limit></axis></joint>
      <joint name="right_wheel_joint" type="revolute"><parent>base_link</parent><child>right_wheel</child>
        <axis><xyz expressed_in="__model__">0 1 0</xyz><limit><lower>-1e16</lower><upper>1e16</upper></limit></axis></joint>
      <link name="lidar_link"><pose>{li["x"]} {mount_dy:.3f} {li["z"]} 0 0 {mount_dyaw:.5f}</pose>
        <inertial><mass>0.5</mass><inertia><ixx>0.001</ixx><iyy>0.001</iyy><izz>0.001</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
        <visual name="v"><geometry><cylinder><radius>0.05</radius><length>0.06</length></cylinder></geometry>{mat("0.15 0.35 0.75 1")}</visual>
        <sensor name="lidar" type="gpu_lidar">
          <topic>/lidar</topic>
          <gz_frame_id>lidar_link</gz_frame_id>
          <update_rate>10</update_rate>
          <always_on>true</always_on>
          <visualize>true</visualize>
          <lidar>
            <scan>
              <horizontal><samples>900</samples><resolution>1</resolution><min_angle>-3.14159</min_angle><max_angle>3.14159</max_angle></horizontal>
              <vertical><samples>{li["beams"]}</samples><resolution>1</resolution><min_angle>{vmin:.6f}</min_angle><max_angle>{vmax:.6f}</max_angle></vertical>
            </scan>
            <range><min>0.3</min><max>{li["range"]}</max><resolution>0.01</resolution></range>
            <noise><type>gaussian</type><mean>0</mean><stddev>0.01</stddev></noise>
          </lidar>
        </sensor>
      </link>
      <joint name="lidar_joint" type="fixed"><parent>base_link</parent><child>lidar_link</child></joint>
      <plugin filename="gz-sim-diff-drive-system" name="gz::sim::systems::DiffDrive">
        <left_joint>left_wheel_joint</left_joint>
        <right_joint>right_wheel_joint</right_joint>
        <wheel_separation>{tr}</wheel_separation>
        <wheel_radius>{wr}</wheel_radius>
        <odom_publish_frequency>50</odom_publish_frequency>
        <topic>/cmd_vel</topic>
        <odom_topic>/odom</odom_topic>
        <frame_id>odom</frame_id>
        <child_frame_id>base_link</child_frame_id>
        <max_linear_acceleration>1.5</max_linear_acceleration>
        <max_angular_acceleration>4</max_angular_acceleration>
      </plugin>
      <!-- Ground truth (world frame) for evaluation only; the node never sees it. -->
      <plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
        <odom_frame>world</odom_frame><robot_base_frame>base_link</robot_base_frame>
        <odom_topic>/ground_truth</odom_topic><odom_publish_frequency>20</odom_publish_frequency><dimensions>2</dimensions>
      </plugin>
    </model>"""
    return out


def params(name):
    """hdm_core overrides for this robot (robot.* and mount.*)."""
    r = PRESETS[name]
    li = r["lidar"]
    robot = dict(width=r["width"], length=r["length"], height=round(r["body_z"][1] + 0.1, 3), **r["limits"])
    n = li["beams"]
    beams = [round(li["vmin"] + (li["vmax"] - li["vmin"]) * i / (n - 1), 3) for i in range(n)]
    # the ground module must know the real beam angles to know where the rings meet the floor
    # beams that hit the robot's own roof in front of the sensor never reach the floor
    top, front = r["body_z"][1], r["length"] / 2 - li["x"]
    min_beam = -math.degrees(math.atan2(li["z"] - top, front)) + 0.5 if li["z"] > top and front > 0 else -90.0
    mount = dict(x=li["x"], y=0.0, z=li["z"])
    if os.environ.get("LIDAR_CALIBRATED"):  # the node is told the true (shifted / turned) mount
        mount.update(y=float(os.environ.get("LIDAR_DY", "0") or 0),
                     yaw=math.radians(float(os.environ.get("LIDAR_DYAW", "0") or 0)))
    return dict(robot=robot, mount=mount,
                ground=dict(beam_angles_deg=beams, min_beam_deg=round(min_beam, 2)))


def merged(name, base=None):
    cfg = yaml.safe_load(open(base)) if base else {}
    cfg = cfg or {}
    for sec, vals in params(name).items():
        cfg.setdefault(sec, {}).update(vals)
    return cfg


# AirSim multirotor: sensors sit this far below the vehicle pose (NED), so settings Z = -dz - this
AIRSIM_SENSOR_DZ = 0.146
CSI_X, CSI_Z, CSI_PITCH_DEG = 0.3, 0.8, 15.0   # as hospital_world.py (camera height above ground)


def airsim_settings(name, base):
    """AirSim settings (settings_hospital.json as BASE) with this robot's LiDAR, as in the Gazebo SDF.
    The vehicle pose is put at the LiDAR height (build_world.py --sensor-height), so the LiDAR sits at
    x = lidar.x, z = 0 relative to it and the camera CSI_Z - lidar.z above it."""
    import json
    s = json.load(open(base))
    li = PRESETS[name]["lidar"]
    v = next(iter(s["Vehicles"].values()))
    ld = v["Sensors"]["lidar"]
    ld.update(NumberOfChannels=li["beams"], RotationsPerSecond=10, PointsPerSecond=900 * li["beams"] * 10,
              X=li["x"], Y=0.0, Z=-AIRSIM_SENSOR_DZ, VerticalFOVUpper=li["vmax"], VerticalFOVLower=li["vmin"],
              Range=li["range"])
    for c in v.get("Cameras", {}).values():
        c.update(X=CSI_X, Z=round(-(CSI_Z - li["z"]) - AIRSIM_SENSOR_DZ, 4), Pitch=-CSI_PITCH_DEG)
    return s


def lidar_spec(name):
    li = PRESETS[name]["lidar"]
    return f'{li["beams"]},{li["vmin"]},{li["vmax"]},{li["x"]},{li["z"]}'


def ground_blind_zone(name):
    """Distance at which the lowest beam first reaches flat ground."""
    li = PRESETS[name]["lidar"]
    return li["z"] / math.tan(math.radians(-li["vmin"])) - li["x"]


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "list":
        for n, r in PRESETS.items():
            li = r["lidar"]
            print(f'{n:8s} {r["length"]:.2f} x {r["width"]:.2f} m, top {r["body_z"][1]:.2f} m, {r["mass"]:3d} kg, '
                  f'LiDAR {li["beams"]}ch {li["vmin"]}..{li["vmax"]} deg at z={li["z"]} m '
                  f'(ground seen from {ground_blind_zone(n):.1f} m ahead)  - {r["desc"]}')
    elif cmd == "params":
        name, rest = sys.argv[2], sys.argv[3:]
        base, out = (rest[0], rest[1]) if len(rest) == 2 else (None, rest[0])
        with open(out, "w") as f:
            f.write(f"# hdm_core parameters: {base or 'defaults'} + robot preset '{name}' (generated by robots.py)\n")
            yaml.safe_dump(merged(name, base), f, sort_keys=False, allow_unicode=True)
    elif cmd == "lidar":
        print(lidar_spec(sys.argv[2]))
    elif cmd == "sdf":
        print(sdf(sys.argv[2]))
    elif cmd == "airsim":
        import json
        json.dump(airsim_settings(sys.argv[2], sys.argv[3]), open(sys.argv[4], "w"), indent=2)
    elif cmd == "body":
        r = PRESETS[sys.argv[2]]
        print(r["length"], r["width"], *r["body_z"], r["lidar"]["z"])
    else:
        sys.exit(__doc__)
