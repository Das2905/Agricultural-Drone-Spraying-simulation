#!/bin/bash
# Build the ROS 2 workspace: px4_msgs (generated from your PX4 checkout's msg/ files, so the definitions match the
# PX4 you run) and the Micro XRCE-DDS Agent v2.4.3. Run after installing the environment:
#   /opt/homebrew/bin/pixi install --manifest-path ros2/pixi.toml && ros2/build_ws.sh
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
mkdir -p "$HERE/ws/src" && cd "$HERE/ws/src"
[ -d Micro-XRCE-DDS-Agent ] || git clone -q -b v2.4.3 --depth 1 https://github.com/eProsima/Micro-XRCE-DDS-Agent.git
[ -d px4_msgs ] || git clone -q --depth 1 https://github.com/PX4/px4_msgs.git
rm -f px4_msgs/msg/*.msg px4_msgs/srv/*.srv
cp "$PX4_DIR"/msg/*.msg "$PX4_DIR"/msg/versioned/*.msg px4_msgs/msg/
cp "$PX4_DIR"/srv/*.srv px4_msgs/srv/ 2>/dev/null || true
cd "$HERE/ws"
# The agent: no spdlog logger (it clashes with the environment's newer fmt) and no SocketCAN transport (Linux only).
/opt/homebrew/bin/pixi run --manifest-path "$HERE/pixi.toml" bash -c '
  colcon build --packages-select px4_msgs --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DPython3_EXECUTABLE=$CONDA_PREFIX/bin/python &&
  colcon build --packages-select microxrcedds_agent --cmake-args -DCMAKE_BUILD_TYPE=Release -DUAGENT_LOGGER_PROFILE=OFF -DUAGENT_SOCKETCAN_PROFILE=OFF -DUAGENT_BUILD_TESTS=OFF'
echo "workspace ready: $HERE/ws/install"
