#!/usr/bin/env python3
"""Safety gate between hdm_node and the motor base of a real robot.

    hdm_node --(/hdm/cmd_vel)--> safety_gate --(/cmd_vel)--> base

The robot moves only while ALL of these hold; otherwise the gate commands a stop (ramped at
--stop-decel, so a stale sensor does not throw a person off a cart):
  * the operator's enable heartbeat (/safety/enable, std_msgs/Bool true, from safety_console.py or a
    joystick dead-man button) is younger than --enable-timeout,
  * /safety/estop has not latched (a true latches until the gate is restarted or
    /safety/reset is sent while the robot stands still),
  * hdm_node's command, the LiDAR cloud and the odometry are each younger than their timeout,
  * --mode drive (in --mode shadow the gate never moves the robot: hdm_node runs and its
    commands are logged on /safety/state, while the operator pushes or teleoperates the robot).

The command passed on is limited to --max-speed / --max-yaw-rate / --max-accel / --max-yaw-accel
(set lower than hdm.yaml for first tests). --min-turn-radius R (Ackermann base, e.g. Rhino 1.2 m)
limits |w| <= |v| / R and turns no in-place rotation into motion: hdm_core does not know the radius,
so a turn it plans tighter than R is driven wider (the LiDAR then sees the robot drift and corrects).

/safety/state (std_msgs/String, JSON, 10 Hz): mode, why stopped, ages, raw and gated command.
The gate is a software layer only: the robot must also have a hardware emergency stop.
"""
import argparse
import json
import math
import time
from dataclasses import dataclass, field


@dataclass
class Limits:
    max_speed: float = 0.4
    max_reverse: float = 0.0
    max_yaw_rate: float = 0.6
    max_accel: float = 0.3
    max_yaw_accel: float = 1.0
    stop_decel: float = 0.8
    min_turn_radius: float = 0.0
    cmd_timeout: float = 0.3
    sensor_timeout: float = 0.5
    odom_timeout: float = 0.3
    enable_timeout: float = 0.5


@dataclass
class Inputs:
    """Ages in seconds (math.inf = never received) and the latest hdm command."""
    v: float = 0.0
    w: float = 0.0
    cmd_age: float = math.inf
    cloud_age: float = math.inf
    odom_age: float = math.inf
    enable_age: float = math.inf
    enabled: bool = False
    estop: bool = False
    drive: bool = True


@dataclass
class Gate:
    lim: Limits = field(default_factory=Limits)
    v: float = 0.0           # gated command last sent
    w: float = 0.0

    def reasons(self, i: Inputs):
        r = []
        if i.estop:
            r.append("estop")
        if not i.drive:
            r.append("shadow")
        if not i.enabled or i.enable_age > self.lim.enable_timeout:
            r.append("no_enable")
        if i.cmd_age > self.lim.cmd_timeout:
            r.append("no_cmd")
        if i.cloud_age > self.lim.sensor_timeout:
            r.append("no_lidar")
        if i.odom_age > self.lim.odom_timeout:
            r.append("no_odom")
        return r

    def step(self, i: Inputs, dt: float):
        """One control period: returns (v, w, reasons). Pure: no ROS, no clock."""
        L = self.lim
        why = self.reasons(i)
        if why:
            tv, tw = 0.0, 0.0
            av, aw = L.stop_decel, max(L.max_yaw_accel, L.stop_decel)
        else:
            tv = min(max(i.v, -L.max_reverse), L.max_speed)
            tw = min(max(i.w, -L.max_yaw_rate), L.max_yaw_rate)
            av, aw = L.max_accel if abs(tv) > abs(self.v) else max(L.max_accel, L.stop_decel), L.max_yaw_accel
        self.v += min(max(tv - self.v, -av * dt), av * dt)
        self.w += min(max(tw - self.w, -aw * dt), aw * dt)
        if L.min_turn_radius > 0.0:   # Ackermann: no turn without motion, |w| <= |v| / R
            lim = abs(self.v) / L.min_turn_radius
            self.w = min(max(self.w, -lim), lim)
        if why and abs(self.v) < 1e-3:
            self.v = 0.0
        return self.v, self.w, why


def main():
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import Bool, String

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["shadow", "drive"], default="shadow")
    ap.add_argument("--in-topic", default="/hdm/cmd_vel")
    ap.add_argument("--out-topic", default="/cmd_vel")
    ap.add_argument("--points-topic", default="/lidar/points")
    ap.add_argument("--odom-topic", default="/odom")
    ap.add_argument("--rate", type=float, default=50.0)
    for k, v in vars(Limits()).items():
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=v)
    a, _ = ap.parse_known_args()   # ignore --ros-args ...
    lim = Limits(**{k: getattr(a, k) for k in vars(Limits())})

    class GateNode(Node):
        def __init__(self):
            super().__init__("safety_gate")
            self.g, self.i = Gate(lim), Inputs(drive=a.mode == "drive")
            self.t = {"cmd": None, "cloud": None, "odom": None, "enable": None}
            self.raw = (0.0, 0.0)
            self.create_subscription(Twist, a.in_topic, self.on_cmd, 10)
            self.create_subscription(PointCloud2, a.points_topic, lambda m: self.seen("cloud"), qos_profile_sensor_data)
            self.create_subscription(Odometry, a.odom_topic, lambda m: self.seen("odom"), 20)
            self.create_subscription(Bool, "/safety/enable", self.on_enable, 10)
            self.create_subscription(Bool, "/safety/estop", self.on_estop, 10)
            self.create_subscription(Bool, "/safety/reset", self.on_reset, 10)
            self.pub = self.create_publisher(Twist, a.out_topic, 10)
            self.pub_state = self.create_publisher(String, "/safety/state", 10)
            self.prev, self.n = time.monotonic(), 0
            self.create_timer(1.0 / a.rate, self.tick)
            self.get_logger().info(f"safety gate: mode {a.mode}, {a.in_topic} -> {a.out_topic}, limits {vars(lim)}")

        def seen(self, k):
            self.t[k] = time.monotonic()

        def on_cmd(self, m):
            self.raw = (m.linear.x, m.angular.z)
            self.seen("cmd")

        def on_enable(self, m):
            self.i.enabled = bool(m.data)
            self.seen("enable")

        def on_estop(self, m):
            if m.data and not self.i.estop:
                self.get_logger().warn("E-STOP latched")
            self.i.estop = self.i.estop or bool(m.data)

        def on_reset(self, m):
            if m.data and self.i.estop and abs(self.g.v) < 1e-3:
                self.i.estop = False
                self.get_logger().info("e-stop reset")

        def tick(self):
            now = time.monotonic()
            dt, self.prev = min(now - self.prev, 0.2), now
            age = lambda k: math.inf if self.t[k] is None else now - self.t[k]  # noqa: E731
            self.i.v, self.i.w = self.raw
            self.i.cmd_age, self.i.cloud_age, self.i.odom_age, self.i.enable_age = age("cmd"), age("cloud"), age("odom"), age("enable")
            v, w, why = self.g.step(self.i, dt)
            out = Twist()
            out.linear.x, out.angular.z = v, w
            self.pub.publish(out)
            self.n += 1
            if self.n % max(1, int(a.rate / 10)) == 0:
                s = dict(mode=a.mode, stop=why, v=round(v, 3), w=round(w, 3), raw_v=round(self.raw[0], 3), raw_w=round(self.raw[1], 3),
                         age={k: (None if math.isinf(age(k)) else round(age(k), 3)) for k in self.t})
                self.pub_state.publish(String(data=json.dumps(s)))

    rclpy.init()
    n = GateNode()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:   # last word: stop
            n.pub.publish(Twist())
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
