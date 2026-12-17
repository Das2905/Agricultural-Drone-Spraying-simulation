# HexaDrop · Autonomous crop spraying with PX4

**In a 6.4-minute Gazebo mission, 99.8% of 7,530 plants received at least 80% of the target dose.** The hexacopter tracked 13 lanes at 4 m/s with 3.5 cm RMS cross-track error.

I designed the six-arm airframe in SolidWorks from April to July 2023 for a 15 L payload. At 27 kg the estimated thrust-to-weight ratio was 1.91. ANSYS predicted 46 MPa stress in the carbon-fibre arm and a 47.3 Hz first mode. In 2026 I used the CAD mass, centre of gravity and inertia to build the PX4 simulation model. The airframe remains unbuilt.

A 50 Hz ROS 2 controller sends flight commands to PX4. A downward camera helps the controller distinguish bare ground from missed detections, while a separate check stops the aircraft for people or animals in its path.

[Results of the full mission](#results-of-the-full-mission) · [How it works](#how-it-works) · [Run it](#run-it) · [Mechanical design](https://das2905.github.io/projects/hexadrop.html) · [Robotics](https://das2905.github.io/projects/spraying-drone-autonomy.html) · [All projects](https://github.com/Das2905)

![ROS 2 Jazzy](https://img.shields.io/badge/ROS_2-Jazzy-22314E?logo=ros)
![PX4 SITL](https://img.shields.io/badge/PX4-SITL-0D47A1)
![Gazebo Harmonic](https://img.shields.io/badge/Gazebo-Harmonic-F58113)
![YOLO11n](https://img.shields.io/badge/YOLO11n-ONNX-00A67E)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

<p align="center">
  <img src="docs/media/demo.gif" width="100%" alt="The drone spraying lane 1: chase view, onboard camera with YOLO crop boxes, coverage map and telemetry">
</p>

<p align="center">
  <b><a href="https://github.com/Das2905/Agricultural-Drone-Spraying-simulation/releases/tag/v1.0">▶ Watch the full mission video (2 min 24 s, 1080p)</a></b>
</p>

---

## Results of the full mission

[View the coverage map and flight path for this run](docs/media/coverage.png). Each completed simulation writes its metrics to `out/gazebo_px4_ros2/result.json`.

| | |
|---|---|
| **Field** | 70 × 42 m (0.29 ha), 7,530 crop plants, a fallow strip, two bare patches, tramlines |
| **Mission** | 6.4 min fully autonomous: take-off → 13 lanes → return → landing; 1.22 km flown |
| **Crop coverage** | **99.8 %** of plants got ≥ 80 % of the target dose; **0 plants** under 50 % |
| **Dose** | median 20.1 L/ha (target 20 L/ha); 5.53 L used vs 5.88 L blanket spray (**6 % saved**) |
| **Lane tracking** | **3.5 cm** RMS cross-track error at 4 m/s and 2.6 m altitude |
| **Landing** | **5.3 cm** from the pad centre |
| **Safety** | stopped once for a farm worker (13.3 m away) and once for a dog (7.8 m away) crossing its path, then resumed with no gap in the spray |
| **YOLO (crop class)** | precision 0.94, recall 0.95, mAP50 0.97 |

<table>
  <tr>
    <td width="50%"><img src="docs/media/spraying.jpg" alt="Spraying lane 1 with the onboard YOLO view"><br><sub><b>Spraying.</b> The onboard camera (top right) shows YOLO's crop boxes; the six valves are open (bottom left).</sub></td>
    <td width="50%"><img src="docs/media/sprayer_off.jpg" alt="Valves closed over the bare fallow strip"><br><sub><b>Spot spraying.</b> Over the bare fallow strip no crop is detected and the valves close; they reopen at the next crop row.</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/media/coverage.png" alt="Applied dose over the field with the flown track"><br><sub><b>Coverage map.</b> Dose on the ground and the flown track: the fallow strip and bare patches stay dry. The two red spots are where the drone stopped and resumed.</sub></td>
    <td width="50%"><img src="docs/media/landing.jpg" alt="Precision landing on the home pad"><br><sub><b>Return and landing.</b> The drone holds over the pad until it is within 3 cm, then PX4 lands it.</sub></td>
  </tr>
</table>

---

## How it works

```
 CAD (STEP) ──► drone model + PX4 airframe ─┐
 field generator ──► 3D crop field ─────────┼──► Gazebo world ──► cameras, IMU, GNSS, baro, mag
 farm, people, animals ─────────────────────┘          │                         │
                                                       ▼                         ▼
                                  ROS 2: YOLO detector node          PX4 SITL (EKF2 + controllers)
                                                       │                         ▲
                                                       ▼                         │ 50 Hz trajectory setpoints
                                  ROS 2: mission node ──── crop map ──► 6 nozzle valves
                                                       └── safety stop for people / animals
```

1. **Drone from CAD.** `cad/export_drone.py` reads the STEP assembly (264 solids), assigns material densities and
   computes mass (12.0 kg dry, 27.0 kg with 15 L), centre of gravity, inertia and the rotor, nozzle and camera
   positions. `gazebo/build_world.py` turns that into the Gazebo model and a matching PX4 airframe.
2. **Field.** `sim/field.py` generates the 70 × 42 m field: crop rows 0.75 m apart, a plant every 0.40 m, weeds,
   a fallow strip, bare patches and tramlines. The plant list is used to build the world and to score the run; the
   drone never reads it.
3. **Localisation.** The drone knows only the home pad and the field boundary. PX4's **EKF2** fuses IMU, GNSS,
   barometer and magnetometer; every decision of the mission node uses this estimate, not the simulator's ground
   truth. The node also corrects the estimate's 0.09 s latency (36 cm at 4 m/s).
4. **Coverage path.** `sim/planner.py` picks the widest lane spacing whose overlapping spray pattern stays even
   (coefficient of variation ≤ 10 %): **3.35 m, 13 lanes**, flown back and forth (boustrophedon) with half-circle
   headland turns. A forward–backward pass gives the fastest speed profile within the acceleration (2 m/s²),
   cornering (2.5 m/s²) and yaw-rate (60°/s) limits.
5. **Flight.** The mission node (`gazebo/mission.py`) arms PX4, switches it to Offboard mode and streams position,
   velocity and acceleration setpoints at 50 Hz. After the last lane it flies home, holds 1 m over the pad until it is
   centred and hands over to PX4's Land mode.
6. **Crop detection.** A camera looking 52° down sees the ground ahead of the nozzles. **YOLO11n**, fine-tuned on
   3,971 images rendered and **auto-labelled** in the Gazebo world, runs as a ROS 2 node (ONNX through OpenCV DNN).
   Each crop box is projected onto the ground with the EKF2 pose at the frame's timestamp into a 10 cm crop map.
7. **Nozzle control.** For each of the 6 nozzles, `gazebo/sprayer.py` predicts where the drops will land (valve
   delay, fall time, ground speed, wind drift) and opens the valve if the crop map shows crop there, **or** if the
   camera has not seen that spot yet (fail-safe). Flow follows ground speed, so the dose stays at 20 L/ha.
8. **Safety.** A forward camera, a depth camera and two YOLO models (ours for people, COCO for animals) watch the
   path. A person or animal confirmed in two frames inside the spray path (3 m either side of the next 14 m) makes
   the drone brake smoothly, wait until clear, and resume from behind the stop point. Objects and people beside the
   path do not stop it; if the forward camera goes silent for 2 s, it holds.

The full step-by-step explanation is in **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)**.

### ROS 2 graph

```
 Gazebo ─ ros_gz_bridge ─► /agri/camera, /agri/safety_camera ─► agri_yolo ─► /agri/detections
                           /agri/safety_depth, /clock              (ONNX)      /agri/safety/detections
                                        │                                               │
                                        ▼                                               ▼
                                  agri_animals ◄── /agri/phase ◄── agri_companion (gazebo/mission.py) ──► /agri/valves
                                                                         │  ▲
                                   /fmu/in/trajectory_setpoint ◄─────────┘  │ /fmu/out/vehicle_local_position,
                                   /fmu/in/offboard_control_mode            │  vehicle_attitude, vehicle_status,
                                   /fmu/in/vehicle_command                  │  vehicle_land_detected
 PX4 SITL ◄──────────── Micro XRCE-DDS agent (UDP 8888) ────────────────────┘
```

---

## Run it

Tested on macOS (Apple Silicon). Everything starts with one command once the environments below are set up:

```bash
gazebo/run_sim.sh              # Gazebo server + 3D GUI, PX4 SITL, ROS 2 nodes, the mission
gazebo/run_sim.sh --headless   # no GUI (faster)
gazebo/run_sim.sh --record     # also record frames for the mission video
```

The launcher stops leftovers of earlier runs, starts each part only when the one before is ready (world clock
running → PX4 "Ready for takeoff" → ROS 2 launch), and prints whether the mission completed. Results go to
`out/gazebo_px4_ros2/result.json` (metrics), `coverage.png` and `log.npz` (50 Hz telemetry); logs go to
`$AGRI_LOG` (default `/tmp/agri_sim`).

After a `--record` run, build the video with `.venv/bin/python gazebo/render_video.py`.

### Setup

| Component | How |
|---|---|
| **PX4 + Gazebo Harmonic** | Clone [PX4-Autopilot](https://github.com/PX4/PX4-Autopilot) to `~/PX4-Autopilot` (or set `PX4_DIR`), run `Tools/setup/macos.sh --sim-tools` (installs Gazebo Harmonic in a [pixi](https://pixi.sh) environment), then `make px4_sitl` |
| **ROS 2 Jazzy** | `pixi install --manifest-path ros2/pixi.toml && ros2/build_ws.sh` (RoboStack ROS 2, `ros_gz_bridge`; builds `px4_msgs` from your PX4 checkout and the Micro XRCE-DDS Agent) |
| **Python (field, planner, video)** | `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt` |
| **Gazebo Python (world builder)** | `~/PX4-Autopilot/Tools/setup/macos/.pixi/envs/default/bin/python -m venv --system-site-packages .venv-gz && .venv-gz/bin/pip install opencv-python-headless scipy` |
| **YOLO training (optional)** | `uv venv --python 3.12 .venv-yolo && uv pip install --python .venv-yolo ultralytics onnx onnxslim` |

Then generate the field and the Gazebo models (they are built from the project data, so they are not in the
repository):

```bash
cd sim && ../.venv/bin/python field.py && cd ..      # out/field_tex.npy, out/field_plants.npz
.venv-gz/bin/python gazebo/build_world.py            # gazebo/models/, gazebo/worlds/, PX4 airframe
```

### Retrain the detector (optional)

```bash
GZ_PARTITION=agri_data gazebo/gzenv.sh gz sim -s -r gazebo/worlds/agri_field.sdf &            # headless world
GZ_PARTITION=agri_data gazebo/gzenv.sh .venv-gz/bin/python gazebo/yolo/capture_dataset.py out/yolo_dataset 1400
GZ_PARTITION=agri_data gazebo/gzenv.sh .venv-gz/bin/python gazebo/yolo/capture_dataset.py out/yolo_dataset 1000 --forward
.venv-yolo/bin/python gazebo/yolo/train.py           # fine-tunes YOLO11n, exports gazebo/yolo/agri_yolo.onnx
```

Labels come from the scene itself: every plant, weed and person is projected into each rendered image as a 3D
cylinder (`--people` adds frames aimed at people). The committed model was trained on 3,971 such images (3,570 train,
401 validation) for 23 epochs on the Apple GPU (MPS), with flips, scale, mosaic and colour augmentation.

---

## Repository layout

```
cad/            STEP → drone.json (mass, inertia, geometry) + drone_mesh.npz (visual mesh)
sim/            field generator, coverage planner, camera geometry; also a standalone Python simulation
gazebo/         world builder, mission node, sprayer, animals, launcher, dashboard and video tools
gazebo/yolo/    dataset capture, training, ROS 2 detector node, trained ONNX models and metrics
ros2/           pixi environment, workspace build, ros_gz_bridge config, launch file
docs/           HOW_IT_WORKS.md (full explanation) and the images used here
```

| Key file | Role |
|---|---|
| `gazebo/mission.py` | ROS 2 node `agri_companion`: mission phases, PX4 Offboard setpoints, crop map, nozzle control, safety stops, evaluation |
| `gazebo/sprayer.py` | Per-nozzle impact prediction and valve logic; spray deposition for scoring |
| `gazebo/yolo/detector_node.py` | ROS 2 node `agri_yolo`: both cameras → `vision_msgs/Detection2DArray` |
| `sim/planner.py` | Lane spacing (CV ≤ 10 %), boustrophedon path, time-parameterised trajectory |
| `gazebo/build_world.py` | Drone, field, farm and world SDF, PX4 airframe |
| `gazebo/animals.py` | Moving cows and dogs, including the dog that crosses the field once |
| `gazebo/run_sim.sh` | One-command launcher |

### Standalone Python simulation

`sim/` also contains the project's first stage: a self-contained Python simulation of the same mission (6-DOF
dynamics at 400 Hz, own controller and Kalman filter, Excess-Green crop segmentation) that runs without Gazebo, PX4
or ROS 2: `./run_all.sh`. The Gazebo version replaced its dynamics, control, estimation and vision with Gazebo
physics, PX4 and YOLO.

---

## Limitations and next steps

- The field boundary is given, not mapped; a survey flight could derive it.
- The drone waits for people and animals on its lane; it does not plan around them.
- The ground is flat, and spray deposition is a calibrated Gaussian footprint, not a downwash CFD model.
- Only simulated so far; the PX4 / ROS 2 interfaces are the ones a real drone uses, so hardware-in-the-loop and
  field tests are the next step.

## License

[MIT](LICENSE)
