# How the spraying drone works, from start to end

This document explains the whole project in plain words: where the drone comes from, how the field is made, how the
drone finds its way, how it sees the crop, how it decides to open each nozzle, how the AI model was trained and
plugged in, and how the drone keeps people and animals safe. Numbers are from the last full run
(`out/gazebo_px4_ros2/result.json`).

---

## 0. The idea in one paragraph

A six-rotor (hexacopter) spraying drone takes off from a landing pad next to a crop field. It flies to the field and
then flies back and forth across it in straight lanes, like mowing a lawn. While it flies, a downward camera looks at the
ground ahead. An AI model (YOLO) finds the crop plants in each picture. Those detections are turned into a map of where
the crop is. Just before each of the 6 nozzles passes over a crop plant, its valve opens; over bare soil it closes. A
second, forward-looking camera watches for people and animals. If one walks into the drone's path, the drone brakes
smoothly, waits until the path is clear, and then carries on. When the whole field is sprayed, the drone flies home and
lands on the pad.

Everything runs in the **Gazebo** simulator. The real flight software **PX4** flies the drone, and our own program talks
to PX4 through **ROS 2**, exactly as it would on a real drone.

```
 CAD file (STEP) ──► drone model ─┐
 field generator ──► field model ─┼─► Gazebo world ──► cameras, GPS, IMU, ... ──► PX4 autopilot ──► motors
 farm, people, animals ───────────┘                          │                        ▲
                                                             ▼                        │ where to fly next
                                         ROS 2: YOLO detector ──► mission program ────┘
                                                                      │
                                                                      └──► nozzle valves (spray on/off)
```

---

## 1. The tools used

| Part | Tool | What it does here |
|---|---|---|
| Simulator | **Gazebo Harmonic** (gz-sim 8) | 3D world, physics, wind, motors, cameras and sensors |
| Autopilot | **PX4 SITL** (the real PX4 code running on the computer) | Estimates where the drone is (EKF2) and controls the motors |
| Robot middleware | **ROS 2 Jazzy** | Carries messages between the programs (images, detections, setpoints) |
| PX4 ↔ ROS 2 link | **Micro XRCE-DDS agent** | Makes PX4's internal topics appear as ROS 2 topics |
| Gazebo ↔ ROS 2 link | **ros_gz_bridge** | Makes the Gazebo cameras appear as ROS 2 image topics |
| AI model | **YOLO11n** (Ultralytics), run with **OpenCV DNN** | Finds crop, weed and person in images |
| CAD | **CadQuery / OpenCascade** | Reads the drone's STEP file |

The original Python simulator in `sim/` is kept unchanged. Its maths (field, path planner, crop map) is reused by
the Gazebo version.

---

## 2. Step 1: getting the drone from CAD into the simulator ("import")

**File:** `cad/export_drone.py`

1. The drone was designed in CAD and saved as a STEP file (an agricultural hexacopter sprayer, 264 solid parts).
2. The script opens the STEP file with CadQuery/OpenCascade and goes through every part.
3. Each part gets a material density (carbon fibre 1.55 g/cm³, aluminium 2.70, steel 7.85, plastic 1.15).
   From the part volumes the script calculates:
   - total mass: **11.99 kg empty**, **about 27 kg with a full 15 L tank**;
   - centre of gravity and inertia (how hard the drone is to rotate);
   - where the 6 rotors, 6 nozzles, camera, skids and tank are.
4. It saves two files:
   - `cad/drone.json`: masses, inertia and the positions of the rotors, nozzles and camera;
   - `cad/drone_mesh.npz`: the 3D shape as triangles, grouped by colour, used for the visuals.

**File:** `gazebo/build_world.py` then turns these into Gazebo files:

- `gazebo/models/agri_hexacopter/`: the drone model (CAD meshes, 6 spinning rotors with motor models, crop camera,
  safety camera, depth camera, IMU, barometer, magnetometer, GNSS receiver and 6 spray nozzles);
- `gazebo/px4/4101_gz_agri_hexacopter`: the PX4 airframe file (rotor geometry, thrust and control gains), built from
  the same CAD numbers so PX4 "knows" the drone it flies;
- `gazebo/worlds/agri_field.sdf`: the world (sun, sky, wind, physics, GPS origin, the GUI layout).

So the drone flying in Gazebo has the real CAD shape, mass and rotor layout.

---

## 3. Step 2: making the field

**File:** `sim/field.py` (settings in `sim/params.py`)

- The crop area is **70 m × 42 m (0.29 ha)** with a 5 m grass margin (headland) around it.
- Crop rows run east–west, **0.75 m apart**, with a plant every **0.40 m**: **7,530 crop plants**.
- To make the field realistic, and to give the "spray only on crop" logic something to save, it has:
  - a **bare (fallow) strip** across the middle, from x = 31 to 39 m;
  - **2 bare patches** (poor germination / waterlogging);
  - **2 tramlines** (tractor wheel tracks with no plants);
  - **weeds** scattered between the rows.
- It writes a **1 cm per pixel** ground picture (`out/field_tex.npy`) and the list of every plant
  (`out/field_plants.npz`: position, size, crop or weed).
- `gazebo/build_world.py` turns these into a textured ground and 3D plants in Gazebo.
  `gazebo/farm.py` adds the farmyard, pond, tree lines, pasture, cows and dogs around it.

> The plant list is used only to **build** the world, to **label training images**, and to **score** the result at the
> end. The drone itself never reads it: it has to find the crop with its camera.

---

## 4. Step 3: how the drone knows where it is (the "unknown space" question)

To be clear about what the drone knows and what it does not:

| Known before take-off (like a farmer drawing the field in a planning app) | Not known: found during the flight |
|---|---|
| Position of the landing pad (home) | Where each crop plant is |
| The 4 corners of the field (the field boundary) | Where the bare strip, bare patches and tramlines are |
| Flying height, speed, spray rate | Where people, dogs, cows... are, and whether they walk into the path |
| | The exact wind |

So the drone does **not** build a map of an unknown area by itself (no SLAM). It flies a pre-planned path inside a
known boundary. What is unknown, the crop and the living things, it **discovers with its cameras** while flying and
reacts to it.

**Finding its own position.** PX4 runs an estimator called **EKF2** (Extended Kalman Filter). It combines:

- **IMU** (accelerometer + gyro): fast, but it drifts over time;
- **GNSS/GPS**: absolute position, slower and a bit noisy;
- **barometer**: height from air pressure;
- **magnetometer**: compass heading.

The filter blends them into one best guess of position, velocity and attitude, many times per second. In the last run
the estimate was about **15 cm** from the true position on average. Every decision the drone makes (where to fly,
where the camera is looking, when to open a nozzle) uses this **estimate**. The simulator's "true" position is only used
to show where the liquid really lands and to score the run.

---

## 5. Step 4: planning the path

**File:** `sim/planner.py` (the same planner as the Python simulator)

### 5.1 How far apart the lanes are (the algorithm)

Each nozzle sprays a fan. Its pattern on the ground is shaped like a bell curve (a Gaussian): strongest in the middle,
weaker at the sides. When the lanes are close, the edges of neighbouring passes overlap and the dose evens out. When
they are too far apart, stripes appear with too little liquid.

The planner tries different lane spacings. For each one it adds up the overlapping patterns and measures how uneven the
dose is, using the **coefficient of variation (CV = standard deviation ÷ mean)**. It picks the **widest spacing that
still gives CV ≤ 10%**, rounded so that a whole number of lanes fits the field:

- **spacing = 3.35 m, 13 lanes**;
- the two outer lanes are pulled in a little (0.25 × spacing), so no liquid goes over the field edge.

### 5.2 The shape of the path: "boustrophedon" (back and forth)

```
   lane 13  ◄────────────────────────────────╮
   lane 12  ╭───────────────────────────────►╯   (turn)
      ...
   lane 2   ╰────────────────────────────────╮
   lane 1   ────────────────────────────────►╯
   ▲
   home pad (-9, -7), outside the field corner
```

- Lane k runs at y = 0.9 + 3.354 × (k − 1) metres. Odd lanes fly east, even lanes fly west.
- At the end of each lane the drone flies a **half-circle headland turn** over the grass margin, with the
  sprayer off, into the next lane.
- The full mission is: take-off at the pad → climb to 5 m → fly to the start of lane 1 → descend to the spray height →
  13 lanes with 12 turns → climb → fly home → descend → land.

### 5.3 Speeds and heights

| Part | Speed | Height |
|---|---|---|
| Spraying lanes | **4 m/s** | **2.6 m** (nozzles about 2.1 m above the plants) |
| Headland turns | 2.2 m/s (or less if needed) | 2.6 m |
| Transit to the field and return home | up to 6 m/s | 5 m |
| Climb / descent / final landing | 1.5 / 1.2 / 0.45 m/s | |

### 5.4 Turning the path into a smooth timetable (speed profile)

The path is a chain of points every 5 cm. The planner then works out how fast the drone may go at each point:

1. **Speed limit per point:** the cruise speed of that part, lower in curves so the sideways acceleration stays
   ≤ 2.5 m/s² and the turn rate ≤ 60°/s.
2. **Forward pass:** the speed can only grow as fast as the acceleration limit (2 m/s²) allows.
3. **Backward pass:** the drone must also be able to brake in time before every slow spot.
4. From the speeds it gets the **time** at each point, then resamples everything at 100 Hz with a smooth heading
   (yaw). The result is a reference trajectory: "at time t, be here, at this speed, with this acceleration,
   facing this way".

Planned path: **1,197 m**. Flown: **1,224 m**. Whole mission: **382 s (about 6.4 min)**.

---

## 6. Step 5: flying the path with PX4

**File:** `gazebo/mission.py` (the "companion" program, a ROS 2 node)

1. **Pre-flight check:** waits until PX4 reports it is ready (GPS lock, estimator healthy).
2. **Arming:** the program starts sending setpoints, switches PX4 to **Offboard mode** (PX4 follows commands from an
   outside computer) and arms the motors.
3. **Flying:** **50 times per second** it sends PX4 a `TrajectorySetpoint`: the position, velocity and acceleration
   the drone should have right now, read from the reference trajectory. PX4's own controllers (position → attitude
   → rate → motors) do the actual flying. Sending the velocity and acceleration as well (feed-forward) is why the
   drone tracks the lines so tightly: **3.5 cm** average sideways error along the lanes.
4. **Timing fix:** PX4's estimate is a little older than "now" (about 0.09 s). At 4 m/s that is 36 cm, so the program
   corrects for this delay.
5. **Phases:** the program publishes what it is doing on `/agri/phase`:
   `PRE-FLIGHT CHECK → ARMING → TAKE-OFF → TRANSIT TO FIELD → DESCEND TO SPRAY ALT → SPRAYING LANE n ↔ HEADLAND TURN →
   FIELD COMPLETE - SPRAYER OFF → RETURN TO HOME → DESCENT → LANDING → LANDED - DISARMED`.
6. **Landing:** the drone holds 1 m above the pad until it is within 3 cm of the centre, then hands over to PX4's own
   **Land** mode, which touches down and disarms. Landing error last run: **5.3 cm**.

The program also slows the path if the computer falls behind (it never lets the target "jump ahead"), and it uses the
sim clock, so the flight is the same whether the simulator runs fast or slow.

---

## 7. Step 6: the cameras

| Camera | Where it looks | Size / rate | Used for |
|---|---|---|---|
| **Crop camera** | forward and down, **52° below the horizon**, 82° wide | 640 × 360, 10 Hz | finding crop plants on the ground ahead of the nozzles |
| **Safety camera** | forward, 15° down, 90° wide | 640 × 360, 10 Hz | people and animals ahead |
| **Depth camera** | same view as the safety camera | 160 × 90 | anything tall standing in the path |

Gazebo renders the images. `ros_gz_bridge` publishes them on ROS 2 as `/agri/camera`, `/agri/safety_camera` and
`/agri/safety_depth`.

Because the crop camera looks ahead, it sees a plant **before** the nozzles reach it. That gives the program time to
detect it, map it and open the valve.

---

## 8. Step 7: how the AI model was trained

### 8.1 Making the training pictures (with automatic labels)

**File:** `gazebo/yolo/capture_dataset.py`

Labelling thousands of images by hand would take days, but in a simulator we already know where every object is. So:

1. Start the Gazebo world on its own (in a separate "partition" so it does not mix with a running mission).
2. Spawn a camera **identical** to the drone's crop camera (same size, lens, noise) and move it to thousands of random
   poses like those in a real flight: 2.2–5 m above the ground, pitched about 52° down, mostly along the lanes.
3. Add extra standing people around the field, so the model sees people on every kind of background (crop, soil,
   grass). The walking actors are included too, at their scripted positions for that moment.
4. For each picture, take every crop plant and weed from `out/field_plants.npz` and every person from the scene, and
   **project them into the picture as small 3D cylinders**. The rectangle around each projected cylinder becomes the
   label box: `class x_center y_center width height`, the standard YOLO label format.
5. Do the same with the forward safety camera (`--forward`), and with extra frames aimed at people (`--people`).
6. `--check` draws the boxes on some images (`out/yolo_dataset/check/`) to verify by eye that the labels fit.

Result: **3,971 labelled images** (3,570 for training, 401 kept aside for validation), with 3 classes:
**0 = crop, 1 = weed, 2 = person**. `out/yolo_dataset/data.yaml` tells YOLO where they are.

### 8.2 Training

**File:** `gazebo/yolo/train.py`, run in its own Python environment `.venv-yolo` (it has PyTorch and Ultralytics)

```
.venv-yolo/bin/python gazebo/yolo/train.py
```

- **Starting point:** `yolo11n.pt`, the smallest YOLO11 model, already trained on the COCO dataset (80 everyday
  classes). Starting from it ("transfer learning" / fine-tuning) needs far fewer images than starting from zero,
  because the model already knows edges, shapes and textures.
- **Hardware:** the Mac's GPU through Apple **MPS** (about 3 hours).
- **Settings:** image size 640, batch 8, 25 epochs planned, early stop if no improvement for 20 epochs.
- **Augmentation** (random changes so the model does not memorise the pictures):
  - left–right flips, small zoom (±30%), small shifts, and mosaic (4 images stitched into one);
  - colour and brightness jitter, so it works in different light;
  - **no** upside-down flips and **no** rotation, because the camera is always level at a known tilt.
- At the end, the best weights (`out/yolo_runs/agri/weights/best.pt`) are tested on the 401 validation images.

**Results** (`gazebo/yolo/agri_yolo_metrics.json`):

| Class | Precision (of what it found, how much was right) | Recall (of what was there, how much it found) | mAP50 |
|---|---|---|---|
| **crop** | 0.94 | 0.95 | **0.97** |
| weed | 0.90 | 0.54 | 0.57 |
| person | 0.86 | 0.78 | 0.81 |

Crop detection, the part that drives the nozzles, is very good. Weeds are small and harder, but the spraying here
targets the crop, so weed recall does not decide where liquid goes.

### 8.3 Exporting

The same script exports the trained model to **ONNX**, a standard file format any AI runtime can read, at a fixed
input size of 384 × 640: `gazebo/yolo/agri_yolo.onnx`.

A second model, `gazebo/yolo/coco_yolo.onnx`, is the plain COCO YOLO11n, also exported to ONNX. It is used only on the
safety camera, to recognise animals (dog, cat, horse, sheep, cow, bear) and other objects that our 3-class model was
never trained on.

---

## 9. Step 8: how the model is used inside ROS 2 ("import")

**File:** `gazebo/yolo/detector_node.py` (ROS 2 node `agri_yolo`)

1. The node loads both ONNX files with **OpenCV's DNN module**. The ROS 2 environment therefore needs **no PyTorch**;
   it runs on the CPU.
2. It subscribes to `/agri/camera` and `/agri/safety_camera`.
3. For each new image: resize to 384 × 640 → run the network → keep the boxes above a confidence threshold → remove
   duplicate boxes (non-maximum suppression).
   - Thresholds: **crop 0.20** (deliberately low: a doubtful crop is sprayed, never skipped), weed 0.30, person 0.35,
     COCO animals 0.40.
4. It publishes the boxes as `vision_msgs/Detection2DArray`:
   - `/agri/detections`: crop / weed / person in the crop camera;
   - `/agri/safety/detections`: people and animals in the forward camera.
5. Each message keeps the **time stamp of the image**. The mission program can then use where the drone was at the
   moment the picture was taken, not where it is now.
6. If the detector falls behind, old images are dropped, never queued, so it always works on the newest picture.

In the last run it processed **2,960 crop-camera frames**.

---

## 10. Step 9: from boxes in a picture to a crop map on the ground

**File:** `gazebo/mission.py` (functions `crop_mask`, `CropMapYolo`), using `sim/vision.py`

A box in an image says "crop here in the picture". The nozzles need "crop here on the ground". The conversion:

1. **Box → mask:** each crop box becomes a filled ellipse (slightly enlarged) in a black-and-white picture the size of
   the camera image. White = crop.
2. **Where was the camera?** From the EKF2 estimate at the image's time stamp: drone position + attitude + the
   camera's fixed mount (52° down) gives the camera's position and direction.
3. **Picture → ground:** the ground is flat, so each image pixel maps to one ground point. This mapping is a
   **homography** (a 3 × 3 matrix). With it, the mask is "unrolled" onto the ground.
4. **Into the map:** the field is covered by a grid of **10 cm × 10 cm cells**. Each cell keeps two marks:
   - **seen**: the camera has looked at this cell;
   - **crop**: a crop was found here. Once a cell is marked crop it stays crop, even if the next frame misses it
     (missing a crop costs yield; spraying a bit of soil costs only a little liquid).
5. The bottom corners of every frame show the drone's own landing skids, so those pixels are ignored.

The result is a crop map that fills in just ahead of the drone as it flies.

---

## 11. Step 10: how each nozzle decides to open (the spray algorithm)

**File:** `gazebo/sprayer.py`, run 50 times per second for each of the **6 nozzles**

The problem: the liquid does not land straight below the nozzle at the moment the valve opens. The valve needs time to
open, the drops need time to fall, the drone keeps moving, and the wind pushes the drops. So for each nozzle the
program asks: **"If I open now, where will these drops land, and is there crop there?"**

1. **Predict the landing point.**
   - Nozzle position = drone position estimate + nozzle offset (from CAD), rotated by the drone's attitude.
   - Fall time = nozzle height ÷ 4 m/s (the rotor downwash pushes the drops down fast).
   - Landing point = nozzle position
     \+ drone velocity × (valve opening delay 0.15 s + part of the fall time)
     \+ wind × 0.6 × fall time (drift).
2. **Look around that point.** A rectangle in the crop map around the landing point:
   - across the track: the width where this nozzle's fan gives at least half of its peak dose, plus a little extra
     so the plants between two lanes also get the overlap;
   - along the track: **±0.8 m**, so the valve is already open when the first plant of a row arrives and stays open
     over the last one.
3. **Decide:** open the nozzle if
   - more than **1%** of the cells in the rectangle are crop, **or**
   - less than half of the rectangle has been **seen** yet. This is the **fail-safe**: if the camera has not looked
     at a place, spray it anyway. A crop is never skipped just because it was not seen.
4. **Extra conditions:** it only sprays during a spraying lane, when the drone is moving faster than 0.25 m/s (so it
   never sprays while hovering or stopped for safety), when the tank is not empty, and inside the field boundary
   (+0.6 m margin at the ends).
5. **Valve delays:** a valve opens 0.15 s after the command and closes 0.10 s after it, like a real solenoid valve.
6. **Flow follows speed:** each nozzle puts out a fixed amount **per metre flown**, so the dose on the ground stays at
   **20 L/ha** even when the drone slows down or speeds up.

You can see this in the simulator: the spray fans switch off over the bare strip and the bare patches, and back on over
the crop. The valve states are published on `/agri/valves`.

**How well it worked (last run):**

| Measure | Result |
|---|---|
| Crop plants that got at least 80% of the target dose | **99.8%** |
| Crop plants that got less than 50% | **0** |
| Median dose on the crop | 20.1 L/ha (target 20) |
| Liquid used | 5.53 L, against 5.88 L for spraying everything: **6% saved** |
| Liquid on the bare strip / bare patches | 2.7% / 3.1% (the edges of the fans) |

(The dose for each plant is measured in a separate "deposition" grid. The simulator stamps each drop's true landing
footprint there, using the true pose. This is only for scoring; the drone never sees it.)

---

## 12. Step 11: safety, stopping for people and animals

**File:** `gazebo/mission.py` (the hazard loop)

### 12.1 What it looks for

- **People:** from our YOLO model, in both cameras.
- **Animals:** dog, cat, horse, sheep, cow, bear, from the COCO model on the safety camera.
- **Tall things in the path:** from the depth camera.

### 12.2 Where is it on the ground?

Each box's bottom edge (the feet) is projected onto the ground with the same camera maths as the crop map, which gives
a ground position.

### 12.3 Checks that remove false alarms

1. **Size check:** a "person" closer than 12 m whose box is wider than 2 m on the ground cannot be a person (it was the
   "H" on the landing pad). Such boxes are thrown away. Dogs up to 2 m, cows and horses up to 4 m.
2. **Two-frame confirmation:** a living thing must be seen in **two different frames within 1 second, less than 1.5 m
   apart**. One flicker of a false detection does not stop the drone.
3. **Only living things stop the drone.** Objects (a bench, a post, a "fire hydrant" the model imagines) never stop
   it. The depth camera stops it only for something living, or for something tall enough to hit (within 0.8 m of the
   drone's height).

### 12.4 Is it in the way? (the rule chosen for this project)

The drone stops **only if the person or animal is inside the spray path ahead**: within **3 m** sideways of the next
**14 m** of the planned path. Someone walking along the field edge or standing behind the drone does **not** stop it.
The same 3 m corridor is used during transit and the return home.

### 12.5 How it stops and starts again

1. **Smooth braking:** the drone slows along the path with an S-shaped speed curve (limited jerk, at most about
   3 m/s² of braking), and the sprayer closes automatically below 0.25 m/s. No liquid falls near the person.
2. **Wait:** it hovers until the path has been clear for a while. If the same thing comes back, it waits twice as long.
3. **Resume:** it backs up a little and starts again **from before the stop point**, so the strip under the stop also
   gets sprayed and no crop is missed.
4. **Camera watchdog:** if the safety camera stops sending images for 2 s, the drone stops too. It never flies blind.

### 12.6 What happened in the last run

- The **farm worker** walks across the field once, along the bare strip. When the drone came along lane 5 with the
  worker in its path, it stopped at **13.3 m** distance.
- The **dog** crosses the field once (it starts when the drone begins lane 8). The drone stopped on lane 9 at **7.8 m**.
- 2 stops in total, 16 s of waiting. The closest anyone came while the drone was spraying was **9.4 m**.

---

## 13. Step 12: the farm, people and animals in the scene

- **Farm worker:** a Gazebo "actor" (animated person). The worker walks across the field **once** along the fallow
  strip, then stays at the far side. A second worker walks along the farm track outside the field.
- **Animals:** `gazebo/animals.py` (ROS 2 node `agri_animals`) moves cows and dogs around the farm. They graze, wander
  and avoid fences. The **field dog** waits until the drone announces `SPRAYING LANE 8` on `/agri/phase`, then trots
  across the field **once** and stays on the other side. The animals follow the **simulation clock** (`/clock`), so
  their timing matches the drone even when the computer runs slower than real time.
- **Light:** bright sunny day: strong sun, blue sky, and brighter ambient light in the GUI.

---

## 14. Step 13: running it, the dashboard and the video

### One command

```
gazebo/run_sim.sh            # with the 3D window
gazebo/run_sim.sh --headless # no window (faster)
gazebo/run_sim.sh --record   # also save frames for the video
```

What it does, in order, each step waiting until the one before is ready:

1. stops any leftovers of an earlier run;
2. starts the **Gazebo server** and waits until the world clock runs;
3. opens the **Gazebo window** (unless `--headless`);
4. starts **PX4 SITL** and waits for "Ready for takeoff" (restarts PX4 once if it stalls);
5. starts the **ROS 2 side** (`ros2/launch/agri_px4.launch.py`): XRCE agent, ros_gz_bridge, YOLO detector, animals and
   the mission program. **The mission runs.**
6. After landing it prints whether the mission completed (`out/gazebo_px4_ros2/result.json`). With the window open, the
   farm keeps living until you press Ctrl-C.

### Dashboard

In the Gazebo window the drone is followed by the camera. A dashboard panel shows the phase, speed, height, tank level,
which nozzles are open, the detections and a live map of the deposited spray.

### Video

With `--record`, `gazebo/chase_cam.py` saves frames from a chase camera. Afterwards
`.venv/bin/python gazebo/render_video.py` puts them together with the dashboard panels into one MP4:
`out/gazebo_px4_ros2/agri_drone_mission_gazebo_px4_ros2.mp4` (1920 × 1080).

---

## 15. All the ROS 2 topics in one picture

```
 Gazebo ──ros_gz_bridge──► /agri/camera ───────────┐
                           /agri/safety_camera ────┼──► agri_yolo ──► /agri/detections ────────┐
                           /agri/safety_depth ─┐   │    (ONNX,        /agri/safety/detections ─┤
                           /clock ─────────┐   │   │    OpenCV DNN)                            │
                                           │   │   └──────────────────────────────────────────►│
                                           │   └──────────────────────────────────────────────►│
                                           ▼                                                   ▼
                                       agri_animals ◄── /agri/phase ◄──────────────── agri_companion (mission.py)
                                                                                      │   ▲     │
                                                         /fmu/in/trajectory_setpoint ◄┘   │     └──► /agri/valves
                                                         /fmu/in/offboard_control_mode    │
                                                         /fmu/in/vehicle_command          │
                                                                                          │
 PX4 SITL ◄──XRCE-DDS agent──► /fmu/out/vehicle_local_position, vehicle_attitude, vehicle_status, land_detected
```

---

## 16. File map

| File | What it is |
|---|---|
| `cad/export_drone.py` | STEP CAD → `cad/drone.json` (mass, inertia, geometry) + `cad/drone_mesh.npz` (3D shape) |
| `sim/params.py` | All the numbers: field size, speeds, heights, spray rate, camera, wind |
| `sim/field.py` | Builds the field: plants, bare strip, patches, tramlines, ground texture |
| `sim/planner.py` | Lane spacing (CV ≤ 10%), back-and-forth path, speed profile |
| `sim/vision.py` | Camera maths: picture ↔ ground homography, crop map grid |
| `gazebo/build_world.py` | Writes the Gazebo drone, field, world and PX4 airframe |
| `gazebo/farm.py` | Farmyard, pond, pasture, trees around the field |
| `gazebo/run_sim.sh` | Starts everything with one command |
| `gazebo/px4_sitl.sh` | Starts PX4 SITL with our airframe |
| `ros2/launch/agri_px4.launch.py` | Starts the ROS 2 nodes |
| `gazebo/mission.py` | The brain: flight phases, setpoints to PX4, crop map, sprayer, safety stops, results |
| `gazebo/sprayer.py` | Per-nozzle valve decisions and where the liquid lands |
| `gazebo/yolo/capture_dataset.py` | Renders and auto-labels the training images |
| `gazebo/yolo/train.py` | Trains YOLO and exports it to ONNX |
| `gazebo/yolo/detector_node.py` | ROS 2 node that runs the ONNX models on the camera images |
| `gazebo/yolo/agri_yolo.onnx`, `coco_yolo.onnx` | The trained crop/weed/person model and the COCO model for animals |
| `gazebo/animals.py` | Cows and dogs, including the dog's one-time crossing |
| `gazebo/chase_cam.py`, `gazebo/render_video.py` | Recording and making the video |
| `out/gazebo_px4_ros2/result.json` | Scores of the last run |

---

## 17. The whole story in 15 lines

1. The CAD drone is converted into a Gazebo model and a PX4 airframe with its real mass and rotor layout.
2. A 70 × 42 m field with 7,530 plants, a bare strip, bare patches and tramlines is generated.
3. The drone knows only the field boundary and home; it locates itself with PX4's EKF2 (GPS + IMU + baro + compass).
4. The planner picks the widest lane spacing that keeps the dose even (CV ≤ 10%): 13 lanes, 3.35 m apart.
5. It builds a back-and-forth path with half-circle turns and a smooth speed timetable.
6. The mission program arms PX4 in Offboard mode and sends position/velocity/acceleration targets 50× per second.
7. The crop camera looks 52° down and ahead; YOLO (trained on 3,971 auto-labelled Gazebo images) finds the crops.
8. The crop boxes are projected onto the ground with the drone's pose into a 10 cm crop map.
9. For each nozzle, the program predicts where the drops will land (valve delay, fall time, speed, wind).
10. If there is crop there, or the camera has not seen that spot yet, the valve opens; otherwise it stays shut.
11. Flow follows speed, so the crop gets 20 L/ha: 99.8% of plants got at least 80% of the dose, none under 50%.
12. A forward camera, a depth camera and two YOLO models watch for people and animals.
13. Only a confirmed living thing inside the path ahead makes the drone brake smoothly, wait, and resume from behind
    the stop.
14. After the last lane the sprayer switches off, the drone flies home and lands within about 5 cm of the pad centre.
15. Everything is logged, scored in `result.json`, and can be recorded as a video.
