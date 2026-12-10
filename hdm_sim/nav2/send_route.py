#!/usr/bin/env python3
"""Send the lane waypoints to Nav2 (NavigateThroughPoses) and wait for the result."""
import json, math, sys, time
import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult

route = json.load(open(sys.argv[1])); timeout = float(sys.argv[2]) if len(sys.argv) > 2 else 1500
rclpy.init()
nav = BasicNavigator(); nav.set_parameters([rclpy.parameter.Parameter("use_sim_time", value=True)])
import os, threading
watchdog = threading.Timer(180.0, lambda: (print("NAV2 RESULT not active after 180 s", flush=True), os._exit(2)))
watchdog.start()
nav.waitUntilNav2Active(localizer="map_server")
watchdog.cancel()
poses = []
for x, y, th in route["waypoints"]:
    p = PoseStamped(); p.header.frame_id = "map"; p.header.stamp = nav.get_clock().now().to_msg()
    p.pose.position.x, p.pose.position.y = x, y
    p.pose.orientation.z, p.pose.orientation.w = math.sin(th / 2), math.cos(th / 2)
    poses.append(p)
t0 = time.time()
nav.goThroughPoses(poses)
while not nav.isTaskComplete():
    time.sleep(1.0)
    if time.time() - t0 > timeout:
        nav.cancelTask(); break
r = nav.getResult()
print("NAV2 RESULT", {TaskResult.SUCCEEDED: "succeeded", TaskResult.CANCELED: "canceled", TaskResult.FAILED: "failed"}.get(r, str(r)),
      f"wall {time.time() - t0:.0f} s", flush=True)
rclpy.shutdown()
