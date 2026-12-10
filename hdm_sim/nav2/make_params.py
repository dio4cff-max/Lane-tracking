#!/usr/bin/env python3
"""Nav2 parameters for the baseline: the stock nav2_bringup params with
- Regulated Pure Pursuit (the controller the paper cites) at about our cruise speed,
- the medium robot's footprint,
- costmap obstacles from the 3D LiDAR cloud (/lidar/points; 5 cm to 1.8 m above the floor),
- collision monitor fed by the same cloud. Writes nav2_params.yaml next to this file or argv[1]."""
import sys, yaml
src = "/opt/ros/jazzy/share/nav2_bringup/params/nav2_params.yaml"
d = yaml.safe_load(open(src))
FP = "[[0.4, 0.3], [0.4, -0.3], [-0.4, -0.3], [-0.4, 0.3]]"   # medium robot 0.8 x 0.6 m
cloud = {"topic": "/lidar/points", "data_type": "PointCloud2", "marking": True, "clearing": True,
         "min_obstacle_height": 0.05, "max_obstacle_height": 1.8, "obstacle_max_range": 8.0,
         "raytrace_max_range": 10.0, "obstacle_min_range": 0.7}   # beyond the robot's own body seen by the sensor
for node in d.values():
    p = node.get("ros__parameters") if isinstance(node, dict) else None
    if p is not None:
        p["use_sim_time"] = True
c = d["controller_server"]["ros__parameters"]
c["controller_frequency"] = 20.0
c["FollowPath"] = {
    "plugin": "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController",
    "desired_linear_vel": 0.6, "lookahead_dist": 0.9, "min_lookahead_dist": 0.5, "max_lookahead_dist": 1.5,
    "lookahead_time": 1.5, "rotate_to_heading_angular_vel": 0.8, "transform_tolerance": 0.2,
    "use_velocity_scaled_lookahead_dist": True, "min_approach_linear_velocity": 0.05, "approach_velocity_scaling_dist": 0.8,
    "use_collision_detection": True, "max_allowed_time_to_collision_up_to_carrot": 1.0,
    "use_regulated_linear_velocity_scaling": True, "use_cost_regulated_linear_velocity_scaling": False,
    "regulated_linear_scaling_min_radius": 0.9, "regulated_linear_scaling_min_speed": 0.25,
    "use_fixed_curvature_lookahead": False, "allow_reversing": False, "use_rotate_to_heading": True,
    "rotate_to_heading_min_angle": 0.785, "max_angular_accel": 3.2, "max_robot_pose_search_dist": 10.0,
    "interpolate_curvature_after_goal": False, "cost_scaling_dist": 0.3, "cost_scaling_gain": 1.0,
    "inflation_cost_scaling_factor": 3.0}
for key in ("local_costmap", "global_costmap"):
    p = d[key][key]["ros__parameters"]
    p.pop("robot_radius", None); p["footprint"] = FP
    p["inflation_layer"] = {"plugin": "nav2_costmap_2d::InflationLayer", "cost_scaling_factor": 3.0, "inflation_radius": 0.55}
    p["obstacle_layer"] = {"plugin": "nav2_costmap_2d::ObstacleLayer", "enabled": True, "observation_sources": "cloud", "cloud": dict(cloud)}
p = d["local_costmap"]["local_costmap"]["ros__parameters"]
p["plugins"] = ["obstacle_layer", "inflation_layer"]; p.pop("voxel_layer", None); p["width"] = 8; p["height"] = 8
p = d["global_costmap"]["global_costmap"]["ros__parameters"]
p["plugins"] = ["static_layer", "obstacle_layer", "inflation_layer"]
pl = d["planner_server"]["ros__parameters"]
pl["GridBased"] = {"plugin": "nav2_navfn_planner::NavfnPlanner", "tolerance": 0.5, "use_astar": True, "allow_unknown": True}
import os
bt = d["bt_navigator"]["ros__parameters"]   # waypoints are 4 m apart: see through_poses_radius.xml
bt["default_nav_through_poses_bt_xml"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "through_poses_radius.xml")
v = d["velocity_smoother"]["ros__parameters"]
v["max_velocity"] = [1.0, 0.0, 1.5]; v["min_velocity"] = [-0.3, 0.0, -1.5]
cm = d["collision_monitor"]["ros__parameters"]
cm["observation_sources"] = ["cloud"]
cm["cloud"] = {"type": "pointcloud", "topic": "/lidar/points", "min_height": 0.05, "max_height": 1.8, "enabled": True}
cm.setdefault("FootprintApproach", {})
def rename(x):   # this robot's base frame is base_link (no base_footprint)
    if isinstance(x, dict): return {k: rename(v) for k, v in x.items()}
    if isinstance(x, list): return [rename(v) for v in x]
    return "base_link" if x == "base_footprint" else x
d = rename(d)
out = sys.argv[1] if len(sys.argv) > 1 else "nav2_params.yaml"
yaml.safe_dump(d, open(out, "w"), sort_keys=False)
print("wrote", out)
