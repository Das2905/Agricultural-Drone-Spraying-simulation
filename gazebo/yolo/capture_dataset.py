"""Render a YOLO training set (crop / weed / person) in the agri_field world, with labels from the known 3D scene.

A camera identical to the drone's crop camera (640x360, 82 deg HFOV, same noise) is spawned into a running world and
moved to random poses like those of the mission (2.2-5 m above ground, pitched ~52 deg down, mostly along the lanes).
Extra static people are scattered over the field so the detector sees people on every background. Each saved frame
gets a YOLO label file: every crop plant, weed (out/field_plants.npz) and person (static models + the walking actors,
whose scripted paths are evaluated at the frame's sim time) is projected into the image as a 3D cylinder.

    GZ_PARTITION=agri_data gazebo/gzenv.sh gz sim -s -r gazebo/worlds/agri_field.sdf      # headless server
    GZ_PARTITION=agri_data gazebo/gzenv.sh .venv-gz/bin/python gazebo/yolo/capture_dataset.py OUT_DIR N [--check K]

--check K also writes K images with the labels drawn, for a visual check.
--forward renders from the forward safety camera (90 deg HFOV, 15 deg down) instead, with more people in view.
--people aims 60 % of the crop-camera frames at people (from 1.5-4.5 m).
"""
import os, sys, json, time, threading, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "sim"))
from params import *                       # noqa: E402,F403

WORLD, CAM = "agri_field", "dataset_cam"
FORWARD = "--forward" in sys.argv
PEOPLE_FOCUS = "--people" in sys.argv               # more frames aimed at people (crop camera)
W, H = 640, 360
HFOV, CAM_PITCH_ = (np.radians(90.0), np.radians(15.0)) if FORWARD else (1.43117, 0.90757)
FX = (W / 2) / np.tan(HFOV / 2)
CLASSES = ["crop", "weed", "person"]
# static Fuel people ("Male visitor" is an actor walking on the spot with its hip at ground level: not usable here)
PERSON_MODELS = ["Standing person", "Walking person", "Casual female"]
FUEL = "https://fuel.gazebosim.org/1.0/OpenRobotics/models/"
PEOPLE = json.load(open(os.path.join(ROOT, "gazebo/worlds/agri_field_people.json")))

if len(sys.argv) > 1 and sys.argv[1] == "--helper":
    # request() must run in a process without subscriptions: spawn the camera + extra people, then move the camera
    from gz.transport13 import Node
    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.entity_factory_pb2 import EntityFactory
    from gz.msgs10.pose_pb2 import Pose
    node = Node()
    extra = json.loads(sys.argv[2])
    HFOV = float(sys.argv[3])
    sdf = f"""<sdf version='1.9'><model name='{CAM}'><static>true</static><pose>0 0 3 0 0.9 0</pose><link name='link'>
<sensor name='cam' type='camera'><topic>dataset/camera</topic><update_rate>20</update_rate><always_on>true</always_on>
<camera><horizontal_fov>{HFOV}</horizontal_fov><image><width>{W}</width><height>{H}</height><format>R8G8B8</format></image>
<clip><near>0.05</near><far>200</far></clip><noise><type>gaussian</type><mean>0</mean><stddev>0.008</stddev></noise></camera>
</sensor></link></model></sdf>"""
    for s_ in [sdf] + [f"""<sdf version='1.9'><include><name>{e['name']}</name><uri>{FUEL}{e['model']}</uri>
<pose>{e['x']} {e['y']} 0 0 0 {e['yaw']}</pose></include></sdf>""" for e in extra]:
        req = EntityFactory(); req.sdf = s_
        node.request(f"/world/{WORLD}/create", req, EntityFactory, Boolean, 20000)
    print("helper: spawned", flush=True)
    for line in sys.stdin:
        v = [float(x) for x in line.split()]
        p = Pose(); p.name = CAM
        p.position.x, p.position.y, p.position.z = v[:3]
        p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z = v[3:7]
        node.request(f"/world/{WORLD}/set_pose", p, Pose, Boolean, 1000)
        print("ok", flush=True)
    sys.exit(0)

import cv2                                            # noqa: E402
from gz.transport13 import Node                       # noqa: E402
from gz.msgs10.image_pb2 import Image                 # noqa: E402
from gz.msgs10.clock_pb2 import Clock                 # noqa: E402

OUT, N = sys.argv[1], int(sys.argv[2])
CHECK = int(sys.argv[sys.argv.index("--check") + 1]) if "--check" in sys.argv else 0
rng = np.random.default_rng(int(time.time()) % 100000)
for sub in ("images/train", "images/val", "labels/train", "labels/val", "check"):
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)

plants = np.load(os.path.join(ROOT, "out", "field_plants.npz"))["plants"]

# extra static people for this session (different every run): in the crop area, on the headland and on the track
extra = []
for k in range(18):
    x, y = (rng.uniform(1, FIELD_W - 1), rng.uniform(1, FIELD_H - 1)) if k < 12 else \
        (rng.uniform(-8, FIELD_W + 8), rng.choice([rng.uniform(-8, -1), rng.uniform(FIELD_H + 1, FIELD_H + 8)]))
    extra.append(dict(name=f"ds_person_{k}", model=PERSON_MODELS[k % 3], x=round(float(x), 2), y=round(float(y), 2),
                      yaw=round(float(rng.uniform(-3.1, 3.1)), 2)))
helper = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--helper", json.dumps(extra), str(HFOV)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
assert "spawned" in helper.stdout.readline()

lock = threading.Lock()
state = {"clock": 0.0, "img": None}


def on_clock(m):
    with lock:
        state["clock"] = m.sim.sec + m.sim.nsec * 1e-9


def on_img(m):
    with lock:
        state["img"] = (m.header.stamp.sec + m.header.stamp.nsec * 1e-9, bytes(m.data))


node = Node()
node.subscribe(Clock, f"/world/{WORLD}/clock", on_clock)
node.subscribe(Image, "/dataset/camera", on_img)


def walker_xy(w, t):
    """Position of a scripted actor at sim time t (same waypoints as build_world.actor_xml)."""
    a, b = np.array(w["a"]), np.array(w["b"]); T = np.linalg.norm(b - a) / w["speed"]
    if not w.get("loop", True):              # once across, then stands at the far end
        return a + (b - a) * float(np.clip((t - w["delay"]) / T, 0.0, 1.0))
    per = 2 * T + 2.4; tt = (t - w["delay"]) % per if t >= w["delay"] else 0.0
    if tt < T:
        return a + (b - a) * tt / T
    if tt < T + 1.2:
        return b
    if tt < 2 * T + 1.2:
        return b + (a - b) * (tt - T - 1.2) / T
    return a


def euler_q(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = np.cos(roll / 2), np.sin(roll / 2), np.cos(pitch / 2), np.sin(pitch / 2), np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def rotm(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def sample_pose(people_now):
    """Camera pose like the drone's: body at 2.4-2.9 m (some transit/descent views higher), pitch ~52 deg down."""
    u = rng.random()
    if u < (0.55 if FORWARD else 0.6 if PEOPLE_FOCUS else 0.22) and people_now:   # look at a person from a few metres away
        px, py = people_now[rng.integers(len(people_now))]
        d = rng.uniform(3.0, 20.0) if FORWARD else rng.uniform(1.5, 4.5); yaw = rng.uniform(-np.pi, np.pi)
        x, y = px - d * np.cos(yaw) + rng.normal(0, 0.5), py - d * np.sin(yaw) + rng.normal(0, 0.5)
    elif u < 0.92:                                  # over the field, mostly flying along the lanes
        x, y = rng.uniform(-3, FIELD_W + 3), rng.uniform(-2, FIELD_H + 2)
        yaw = rng.choice([0.0, np.pi]) + rng.normal(0, 0.15) if rng.random() < 0.75 else rng.uniform(-np.pi, np.pi)
    else:                                           # home pad, track, headland
        x, y = rng.uniform(-14, FIELD_W + 6), rng.uniform(-11, FIELD_H + 6)
        yaw = rng.uniform(-np.pi, np.pi)
    alt = rng.uniform(2.35, 2.9) if rng.random() < 0.85 else rng.uniform(2.9, 5.0)
    roll, bp = rng.normal(0, 0.05), rng.normal(0, 0.06)
    Rb = rotm(roll, bp, yaw)
    c = np.array([x, y, alt]) + Rb @ np.array([0.25, 0.0, -0.16])
    Rc = Rb @ rotm(0, CAM_PITCH_ + rng.normal(0, 0.03), 0)
    return c, Rc


def project(Rc, c, P):
    q = (P - c) @ Rc                                # camera frame: x forward, y left, z up
    ok = q[:, 0] > 0.1
    u = W / 2 - FX * q[:, 1] / np.maximum(q[:, 0], 1e-6); v = H / 2 - FX * q[:, 2] / np.maximum(q[:, 0], 1e-6)
    return u, v, ok


ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)


def cyl_box(Rc, c, x, y, rad, z0, z1):
    P = np.array([[x + rad * np.cos(a), y + rad * np.sin(a), z] for a in ang for z in (z0, z1)])
    u, v, ok = project(Rc, c, P)
    if not ok.all():
        return None
    x0, x1, y0, y1 = u.min(), u.max(), v.min(), v.max()
    cx0, cx1, cy0, cy1 = max(x0, 0), min(x1, W - 1), max(y0, 0), min(y1, H - 1)
    if cx1 - cx0 < 3 or cy1 - cy0 < 3 or (FORWARD and min(cx1 - cx0, cy1 - cy0) < 5):
        return None
    if (cx1 - cx0) * (cy1 - cy0) < 0.45 * (x1 - x0) * (y1 - y0):
        return None
    return cx0, cy0, cx1, cy1


def labels_for(Rc, c, t):
    fwd = Rc[:, 0]; out = []
    near = np.hypot(plants[:, 0] - c[0], plants[:, 1] - c[1]) < (35 if FORWARD else 14)
    for x, y, r, _, _, cls in plants[near]:
        if (np.array([x, y, 0]) - c) @ fwd < 0.1:
            continue
        b = cyl_box(Rc, c, x, y, r * 1.08, 0.01, 0.03 + r * 0.6) if cls == 0 else cyl_box(Rc, c, x, y, r * 1.3, 0.0, r * 2.5)
        if b:
            out.append((int(cls), b))
    pers = []
    for px, py in people_xy(t):
        b = cyl_box(Rc, c, px, py, 0.32, 0.0, 1.8)
        if b:
            pers.append((np.hypot(px - c[0], py - c[1]), b))
    keep = []
    for cls, b in out:                                # plants hidden behind a person are not labelled
        cx_, cy_ = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        hidden = any(pb[0] < cx_ < pb[2] and pb[1] < cy_ < pb[3] for _, pb in pers)
        if not hidden:
            keep.append((cls, b))
    return keep + [(2, b) for _, b in pers]


def people_xy(t):
    pts = [(e["x"], e["y"]) for e in extra] + [(s_["x"], s_["y"]) for s_ in PEOPLE["standing"]]
    return pts + [tuple(walker_xy(w, t)) for w in PEOPLE["walkers"]]


t_start = time.time(); saved = 0; ncls = np.zeros(3, int)
while saved < N:
    with lock:
        t_now = state["clock"]
    c, Rc = sample_pose([p for p in people_xy(t_now)])
    yaw = np.arctan2(Rc[1, 0], Rc[0, 0]); pitch = -np.arcsin(np.clip(Rc[2, 0], -1, 1)); roll = np.arctan2(Rc[2, 1], Rc[2, 2])
    q = euler_q(roll, pitch, yaw)
    helper.stdin.write(" ".join(f"{v:.5f}" for v in (*c, *q)) + "\n"); helper.stdout.readline()
    with lock:
        t_cmd = state["clock"]
    img = None; t0 = time.time()
    while time.time() - t0 < 3:
        with lock:
            if state["img"] and state["img"][0] >= t_cmd + 0.12:
                img = state["img"]; break
        time.sleep(0.005)
    if img is None:
        continue
    t_img, data = img
    lab = labels_for(Rc, c, t_img)
    split = "val" if saved % 10 == 0 else "train"
    name = ("w" if FORWARD else "p" if PEOPLE_FOCUS else "f") + f"{saved:05d}"
    frame = cv2.cvtColor(np.frombuffer(data, np.uint8).reshape(H, W, 3), cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(OUT, "images", split, name + ".jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(os.path.join(OUT, "labels", split, name + ".txt"), "w") as f:
        for cls, (x0, y0, x1, y1) in lab:
            f.write(f"{cls} {(x0 + x1) / 2 / W:.5f} {(y0 + y1) / 2 / H:.5f} {(x1 - x0) / W:.5f} {(y1 - y0) / H:.5f}\n")
            ncls[cls] += 1
    if saved < CHECK:
        vis = frame.copy()
        for cls, (x0, y0, x1, y1) in lab:
            cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)), [(0, 230, 255), (255, 0, 255), (0, 0, 255)][cls], 1)
        cv2.imwrite(os.path.join(OUT, "check", name + ".jpg"), vis)
    saved += 1
    if saved % 100 == 0:
        print(f"{saved}/{N}  {saved / (time.time() - t_start):.1f} img/s  objects crop/weed/person {ncls.tolist()}", flush=True)

open(os.path.join(OUT, "data.yaml"), "w").write(
    f"path: {os.path.abspath(OUT)}\ntrain: images/train\nval: images/val\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
helper.stdin.close()
print(f"done: {saved} images, objects crop/weed/person {ncls.tolist()}")
