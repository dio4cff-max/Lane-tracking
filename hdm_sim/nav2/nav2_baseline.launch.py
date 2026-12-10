"""Nav2 baseline: map server + planner (NavFn) + Regulated Pure Pursuit + behaviours + BT navigator,
without AMCL (map->odom comes from ground truth, tf_bridge.py) and without route/docking servers."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    params, mp = LaunchConfiguration("params"), LaunchConfiguration("map")
    common = [params, {"use_sim_time": True}]
    remap = [("/tf", "tf"), ("/tf_static", "tf_static")]
    nodes = [
        Node(package="nav2_map_server", executable="map_server", name="map_server", output="screen",
             parameters=common + [{"yaml_filename": mp}], remappings=remap),
        Node(package="nav2_controller", executable="controller_server", output="screen", parameters=common,
             remappings=remap + [("cmd_vel", "cmd_vel_nav")]),
        Node(package="nav2_smoother", executable="smoother_server", name="smoother_server", output="screen", parameters=common, remappings=remap),
        Node(package="nav2_planner", executable="planner_server", name="planner_server", output="screen", parameters=common, remappings=remap),
        Node(package="nav2_behaviors", executable="behavior_server", name="behavior_server", output="screen", parameters=common,
             remappings=remap + [("cmd_vel", "cmd_vel_nav")]),
        Node(package="nav2_bt_navigator", executable="bt_navigator", name="bt_navigator", output="screen", parameters=common, remappings=remap),
        Node(package="nav2_waypoint_follower", executable="waypoint_follower", name="waypoint_follower", output="screen", parameters=common, remappings=remap),
        # No collision monitor: the gpu_lidar also sees the robot's own body, which the monitor takes for an
        # obstacle; Regulated Pure Pursuit's own collision check on the costmap stays on.
        Node(package="nav2_velocity_smoother", executable="velocity_smoother", name="velocity_smoother", output="screen", parameters=common,
             remappings=remap + [("cmd_vel", "cmd_vel_nav"), ("cmd_vel_smoothed", "cmd_vel")]),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_navigation", output="screen",
             parameters=[{"use_sim_time": True, "autostart": True, "bond_timeout": 0.0, "node_names": [
                 "map_server", "controller_server", "smoother_server", "planner_server", "behavior_server",
                 "velocity_smoother", "bt_navigator", "waypoint_follower"]}]),
    ]
    return LaunchDescription([DeclareLaunchArgument("params"), DeclareLaunchArgument("map")] + nodes)
