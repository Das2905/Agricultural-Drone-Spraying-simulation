#!/bin/bash
# Run a command inside the PX4 pixi environment (Gazebo Harmonic) with this project's models on the resource path.
#   gazebo/gzenv.sh gz sim -s -r gazebo/worlds/agri_field.sdf
HERE="$(cd "$(dirname "$0")" && pwd)"
# All Gazebo processes run on this machine: keep gz-transport discovery on loopback so it survives
# Wi-Fi/VPN changes and sleep (otherwise: "Exception sending a multicast message: No route to host").
export GZ_IP="${GZ_IP:-127.0.0.1}"
export GZ_SIM_RESOURCE_PATH="$HERE/models${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"
exec /opt/homebrew/bin/pixi run --manifest-path "$HOME/PX4-Autopilot/Tools/setup/macos/pixi.toml" "$@"
