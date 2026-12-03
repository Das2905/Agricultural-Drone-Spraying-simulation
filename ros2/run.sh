#!/bin/bash
# Run a command in the project's ROS 2 Jazzy environment (ros2/pixi.toml) with the colcon workspace (px4_msgs,
# Micro XRCE-DDS Agent) sourced and Gazebo's resource path set.   Example:  ros2/run.sh ros2 topic list
HERE="$(cd "$(dirname "$0")" && pwd)"
export GZ_IP="${GZ_IP:-127.0.0.1}"
export GZ_SIM_RESOURCE_PATH="$(dirname "$HERE")/gazebo/models${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"
CMD=$(printf '%q ' "$@")
exec /opt/homebrew/bin/pixi run --manifest-path "$HERE/pixi.toml" bash -c "source '$HERE/ws/install/setup.bash' && $CMD"
