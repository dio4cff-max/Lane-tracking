#!/usr/bin/env python3
"""Operator console for real-robot tests: the enable heartbeat for safety_gate.py.

    python3 safety_console.py           (in a terminal the operator watches; keys need no Enter)

  space  run / hold (hold = the gate stops the robot)      e  E-STOP (latched in the gate)
  r      reset the e-stop (only while the robot stands)    q  quit (the heartbeat stops -> robot stops)

The heartbeat (/safety/enable, 10 Hz) stops when this program stops, crashes or loses the ROS
link, so the gate stops the robot within its --enable-timeout. Starts in HOLD.
Shows the gate's state (/safety/state) on one line.
"""
import json
import select
import sys
import termios
import tty

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String


class Operator(Node):
    def __init__(self):
        super().__init__("safety_operator")
        self.run = False
        self.pub = self.create_publisher(Bool, "/safety/enable", 10)
        self.pub_estop = self.create_publisher(Bool, "/safety/estop", 10)
        self.pub_reset = self.create_publisher(Bool, "/safety/reset", 10)
        self.state = "(no /safety/state yet)"
        self.create_subscription(String, "/safety/state", self.on_state, 10)
        self.create_timer(0.1, lambda: self.pub.publish(Bool(data=self.run)))

    def on_state(self, m):
        try:
            s = json.loads(m.data)
            self.state = f"gate {s['mode']} v {s['v']:+.2f} w {s['w']:+.2f} (hdm {s['raw_v']:+.2f} {s['raw_w']:+.2f}) stop {','.join(s['stop']) or '-'}"
        except (ValueError, KeyError):
            self.state = m.data[:100]


def main():
    rclpy.init()
    n = Operator()
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    try:
        while rclpy.ok():
            rclpy.spin_once(n, timeout_sec=0.05)
            if select.select([sys.stdin], [], [], 0)[0]:
                k = sys.stdin.read(1)
                if k == " ":
                    n.run = not n.run
                elif k == "e":
                    n.run = False
                    n.pub_estop.publish(Bool(data=True))
                elif k == "r":
                    n.pub_reset.publish(Bool(data=True))
                elif k == "q":
                    break
            sys.stdout.write(f"\r[{'RUN ' if n.run else 'HOLD'}] {n.state:<90}")
            sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    finally:
        n.run = False
        n.pub.publish(Bool(data=False))
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        print()


if __name__ == "__main__":
    main()
