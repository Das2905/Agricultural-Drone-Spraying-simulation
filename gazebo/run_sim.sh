#!/bin/bash
# The whole spraying simulation with one command, each part started only when the one before it is ready:
#
#   gazebo/run_sim.sh [--headless] [--no-follow] [--record]
#
#   1. Gazebo server (gazebo/worlds/agri_field.sdf)   -> waits until the world clock is running
#   2. Gazebo GUI (unless --headless)
#   3. PX4 SITL (gazebo/px4_sitl.sh -d)                -> waits for "Ready for takeoff"
#   4. ROS 2: XRCE agent, ros_gz_bridge, YOLO, animals, companion (ros2/launch/agri_px4.launch.py); the mission runs
#   5. after landing: the results are printed; with the GUI the world stays up (animals keep moving) until Ctrl-C
#
# Leftover processes of an earlier run are stopped first (they would share the Gazebo partition and the PX4 ports),
# and everything started here is stopped on exit. Logs: $AGRI_LOG (default /tmp/agri_sim).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
LOG="${AGRI_LOG:-/tmp/agri_sim}"; mkdir -p "$LOG"
HEADLESS=0; LAUNCH_ARGS=()
for a in "$@"; do
	case "$a" in
		--headless) HEADLESS=1; LAUNCH_ARGS+=("follow:=false") ;;
		--no-follow) LAUNCH_ARGS+=("follow:=false") ;;
		--record) LAUNCH_ARGS+=("record:=true") ;;
		*) echo "unknown option $a"; exit 2 ;;
	esac
done
unset GZ_PARTITION

PATTERNS=("agri_field.sdf" "gz sim -g" "px4_sitl_default/bin/px4" "MicroXRCEAgent udp4" "parameter_bridge.*agri_gz_bridge"
          "gazebo/yolo/detector_node.py" "gazebo/animals.py" "gazebo/mission.py" "gazebo/hud.py" "gazebo/gui_link.py"
          "agri_px4.launch.py")
stop_all() {
	for p in "${PATTERNS[@]}"; do pkill -INT -f "$p" 2>/dev/null; done
	sleep 2
	for p in "${PATTERNS[@]}"; do pkill -KILL -f "$p" 2>/dev/null; done
}
cleanup() { trap - EXIT INT TERM; echo; echo "stopping the simulation..."; stop_all; }

wait_for() {   # wait_for <seconds> <description> <command...>: poll the command until it succeeds
	local t=$1 what=$2; shift 2
	for ((k = 0; k < t * 2; k++)); do
		if "$@" >/dev/null 2>&1; then echo "  ok: $what"; return 0; fi
		sleep 0.5
	done
	echo "  FAILED: $what (no sign after $t s; see $LOG)"; return 1
}
with_timeout() { perl -e 'alarm shift; exec @ARGV' "$@"; }      # macOS has no timeout(1)
clock_running() { with_timeout 4 gazebo/gzenv.sh gz topic -e -n 1 -t /world/agri_field/clock | grep -q sim; }

echo "stopping leftovers of an earlier run..."
stop_all
trap cleanup EXIT INT TERM

echo "[1/4] Gazebo server"
gazebo/gzenv.sh gz sim -s -r -v 2 gazebo/worlds/agri_field.sdf > "$LOG/gazebo.log" 2>&1 &
wait_for 180 "world loaded, clock running" clock_running || exit 1

if [ $HEADLESS -eq 0 ]; then
	echo "[2/4] Gazebo GUI"
	gazebo/gzenv.sh gz sim -g -v 2 > "$LOG/gui.log" 2>&1 &
	sleep 3
else
	echo "[2/4] no GUI (--headless)"
fi

echo "[3/4] PX4 SITL"
gazebo/px4_sitl.sh -d > "$LOG/px4.log" 2>&1 &
if ! wait_for 120 "PX4 ready for takeoff" grep -q "Ready for takeoff" "$LOG/px4.log"; then
	echo "  PX4 did not get ready (it can stall while the world is first loaded): restarting it once"
	pkill -INT -f "px4_sitl_default/bin/px4"; sleep 3; pkill -KILL -f "px4_sitl_default/bin/px4"; sleep 1
	mv "$LOG/px4.log" "$LOG/px4_first_try.log"
	gazebo/px4_sitl.sh -d > "$LOG/px4.log" 2>&1 &
	wait_for 120 "PX4 ready for takeoff" grep -q "Ready for takeoff" "$LOG/px4.log" || exit 1
fi

echo "[4/4] ROS 2 side + mission   (log: $LOG/ros2.log)"
RESULT=out/gazebo_px4_ros2/result.json; rm -f "$RESULT"
# ${A[@]+"${A[@]}"}: an empty array is "unbound" for bash 3.2 (macOS) under set -u
ros2/run.sh ros2 launch ros2/launch/agri_px4.launch.py ${LAUNCH_ARGS[@]+"${LAUNCH_ARGS[@]}"} 2>&1 | tee "$LOG/ros2.log" \
	| grep --line-buffered -E "agri_companion|ERROR|Traceback" | sed -u 's/^\[agri_companion-[0-9]*\] //'

echo
if grep -qE '"completed": *true' "$RESULT" 2>/dev/null; then
	echo "mission finished: results in $RESULT"
else
	echo "the mission did NOT finish (stopped early, see $RESULT if any, and $LOG/ros2.log)"
fi
if [ $HEADLESS -eq 0 ] && pgrep -f "gz sim -g" >/dev/null; then
	ros2/run.sh python -u gazebo/animals.py --after-mission > "$LOG/animals.log" 2>&1 &    # the farm keeps living
	echo "the GUI stays open; press Ctrl-C here to stop everything"
	while pgrep -f "gz sim -g" >/dev/null; do sleep 1; done
fi
