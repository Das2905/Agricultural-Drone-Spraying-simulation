"""ROS 2 side of the PX4 spraying mission: Micro XRCE-DDS Agent + ros_gz_bridge + YOLO detector + companion node
(+ gazebo/animals.py, which moves the farm's cows and dogs).

Start Gazebo (gazebo/worlds/agri_field.sdf) and PX4 SITL (gazebo/px4_sitl.sh) first, then:
    ros2/run.sh ros2 launch ros2/launch/agri_px4.launch.py [follow:=false] [record:=true]
"""
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, RegisterEventHandler, EmitEvent, OpaqueFunction
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ROS2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(ROS2)


def companion_and_shutdown(context):
    """The companion node; when it exits (mission complete), shut the agent and the bridge down too."""
    extra = [] if LaunchConfiguration("follow").perform(context).lower() == "true" else ["--no-follow"]
    if LaunchConfiguration("record").perform(context).lower() == "true":
        extra.append("--record")
    companion = ExecuteProcess(name="agri_companion", output="screen", cwd=ROOT,
                               cmd=["python", "-u", os.path.join(ROOT, "gazebo/mission.py")] + extra)
    return [companion, RegisterEventHandler(OnProcessExit(target_action=companion,
                                                          on_exit=[EmitEvent(event=Shutdown(reason="mission complete"))]))]


def generate_launch_description():
    agent = ExecuteProcess(name="xrce_agent", output="screen",
                           cmd=[os.path.join(ROS2, "ws/install/microxrcedds_agent/bin/MicroXRCEAgent"), "udp4", "-p", "8888"])
    bridge = Node(package="ros_gz_bridge", executable="parameter_bridge", name="agri_gz_bridge", output="screen",
                  parameters=[{"config_file": os.path.join(ROS2, "config/bridge.yaml")}])
    yolo = ExecuteProcess(name="agri_yolo", output="screen", cwd=ROOT,
                          cmd=["python", "-u", os.path.join(ROOT, "gazebo/yolo/detector_node.py")])
    animals = ExecuteProcess(name="agri_animals", output="screen", cwd=ROOT,     # cows and dogs walking around the farm
                             cmd=["python", "-u", os.path.join(ROOT, "gazebo/animals.py")])
    return LaunchDescription([
        DeclareLaunchArgument("follow", default_value="true", description="GUI camera follows the drone"),
        DeclareLaunchArgument("record", default_value="false", description="record chase + onboard camera for the video"),
        agent, bridge, yolo, animals, OpaqueFunction(function=companion_and_shutdown),
    ])
