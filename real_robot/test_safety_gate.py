#!/usr/bin/env python3
"""Unit tests of the gate logic (no ROS):  python3 test_safety_gate.py"""
import math

from safety_gate import Gate, Inputs, Limits


def ok(**kw):
    d = dict(v=1.0, w=0.0, cmd_age=0.0, cloud_age=0.0, odom_age=0.0, enable_age=0.0, enabled=True)
    d.update(kw)
    return Inputs(**d)


def run(g, i, secs, dt=0.02):
    for _ in range(int(round(secs / dt))):
        out = g.step(i, dt)
    return out


def test_limits_speed_and_accel():
    g = Gate(Limits(max_speed=0.4, max_accel=0.3))
    v, _, why = g.step(ok(), 0.02)
    assert why == [] and abs(v - 0.006) < 1e-9, v          # 0.3 m/s^2 * 20 ms
    v, _, _ = run(g, ok(), 5.0)
    assert abs(v - 0.4) < 1e-9                              # capped at max_speed


def test_every_missing_input_stops():
    for kw, reason in [(dict(cmd_age=1.0), "no_cmd"), (dict(cloud_age=1.0), "no_lidar"), (dict(odom_age=1.0), "no_odom"),
                       (dict(enable_age=1.0), "no_enable"), (dict(enabled=False), "no_enable"), (dict(estop=True), "estop"),
                       (dict(drive=False), "shadow"), (dict(cloud_age=math.inf), "no_lidar")]:
        g = Gate(Limits(max_speed=0.4))
        run(g, ok(), 3.0)
        v, w, why = run(g, ok(**kw), 2.0)
        assert reason in why and v == 0.0 and w == 0.0, (kw, v, why)


def test_stop_is_ramped_not_instant():
    g = Gate(Limits(max_speed=0.4, stop_decel=0.8))
    run(g, ok(), 3.0)
    v, _, _ = g.step(ok(cloud_age=1.0), 0.02)
    assert abs(v - (0.4 - 0.016)) < 1e-9, v


def test_shadow_never_moves():
    g = Gate()
    v, w, why = run(g, ok(drive=False, w=0.5), 5.0)
    assert v == 0.0 and w == 0.0 and why == ["shadow"]


def test_ackermann_no_turn_in_place():
    g = Gate(Limits(min_turn_radius=1.2, max_yaw_rate=1.0, max_yaw_accel=10.0))
    _, w, _ = run(g, ok(v=0.0, w=0.8), 2.0)
    assert w == 0.0
    v, w, _ = run(g, ok(v=0.3, w=0.8), 5.0)
    assert abs(v - 0.3) < 1e-9 and abs(w - 0.3 / 1.2) < 1e-9, (v, w)


def test_no_reverse_by_default():
    g = Gate()
    v, _, _ = run(g, ok(v=-0.5), 3.0)
    assert v == 0.0


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
