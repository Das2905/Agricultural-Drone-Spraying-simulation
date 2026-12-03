#!/bin/bash
# Python-only pipeline (no Gazebo/PX4): CAD -> field -> closed-loop mission -> video
# The CAD export runs only when AGRI_STEP points to the drone's STEP file; otherwise the committed cad/ data is used.
set -e
cd "$(dirname "$0")"
if [ -n "${AGRI_STEP:-}" ]; then
	~/portfolio_mech/.venv/bin/python cad/export_drone.py "$AGRI_STEP"
fi
cd sim
../.venv/bin/python field.py
../.venv/bin/python run.py
../.venv/bin/python render.py
