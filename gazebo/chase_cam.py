"""Chase-camera recorder for the mission video (started by mission.py --record).

Spawns a 1280x720 camera into the running world and flies it behind the drone: an orbit around the parked drone
before take-off, a chase view, and a high overview while the middle lanes play back fast-forward. The frames Gazebo
renders are saved as JPEGs, already decimated to the playback speed (one saved frame = one video frame at 30 fps),
with an index of sim time, playback rate and camera pose. gazebo/render_video.py turns them into the video.

    chase_cam.py OUT_DIR            recorder (subscribes odometry, mission state and the camera image)
    chase_cam.py --setter           helper: reads poses on stdin and calls /world/<w>/set_pose

gz-transport's Python request() keeps the interpreter locked until the reply arrives, and the reply cannot arrive
while a subscription callback of the same process waits for that lock: set_pose therefore runs in its own process
that subscribes to nothing.
"""
import os, sys, time, threading, queue, signal, subprocess
import numpy as np

from gz.transport13 import Node
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.pose_pb2 import Pose

MODEL, WORLD, CAM = "agri_hexacopter", "agri_field", "chase_cam"
W, H, HFOV, FPS = 1280, 720, 1.384, 30.0          # 50 deg vertical field of view
FAST = 8.0                                        # fast-forward over the middle lanes

if sys.argv[1:] == ["--setter"]:
    node = Node()
    for line in sys.stdin:
        v = [float(x) for x in line.split()]
        p = Pose(); p.name = CAM
        p.position.x, p.position.y, p.position.z = v[:3]
        p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z = v[3:7]
        node.request(f"/world/{WORLD}/set_pose", p, Pose, Boolean, 500)
    sys.exit(0)

import cv2                                        # noqa: E402
from gz.msgs10.entity_factory_pb2 import EntityFactory   # noqa: E402
from gz.msgs10.image_pb2 import Image             # noqa: E402
from gz.msgs10.odometry_pb2 import Odometry       # noqa: E402
from gz.msgs10.stringmsg_pb2 import StringMsg     # noqa: E402

OUT = sys.argv[1]
os.makedirs(os.path.join(OUT, "chase"), exist_ok=True)
node = Node()

# ---------------------------------------------------------------- spawn the camera (before any subscription, see above)
CAM_SDF = f"""<sdf version='1.9'><model name='{CAM}'><static>true</static><pose>-20 -15 6 0 0.3 0.6</pose>
<link name='link'><sensor name='chase' type='camera'><topic>agri/chase</topic><update_rate>{FPS:g}</update_rate>
<always_on>true</always_on><camera><horizontal_fov>{HFOV}</horizontal_fov>
<image><width>{W}</width><height>{H}</height><format>R8G8B8</format></image>
<clip><near>0.3</near><far>600</far></clip><anti_aliasing>4</anti_aliasing></camera></sensor></link></model></sdf>"""
req = EntityFactory(); req.sdf = CAM_SDF
node.request(f"/world/{WORLD}/create", req, EntityFactory, Boolean, 5000)   # fails harmlessly if it already exists

setter = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--setter"], stdin=subprocess.PIPE, text=True, bufsize=1)

# ---------------------------------------------------------------- inputs
lock = threading.Lock()
odom = {"t": None}
state = {"phase": 0, "lane": -1, "n": 13}
frames = queue.Queue(maxsize=240)


def on_odom(m):
    o = m.pose.orientation
    with lock:
        odom.update(t=m.header.stamp.sec + m.header.stamp.nsec * 1e-9,
                    p=np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z]),
                    yaw=np.arctan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y * o.y + o.z * o.z)))


def on_state(m):
    ph, lane, n = (int(x) for x in m.data.split())
    with lock:
        state.update(phase=ph, lane=lane, n=n)


def on_image(m):
    try:
        frames.put_nowait((m.header.stamp.sec + m.header.stamp.nsec * 1e-9, bytes(m.data), m.width, m.height))
    except queue.Full:
        pass


node.subscribe(Odometry, f"/model/{MODEL}/odometry", on_odom)
node.subscribe(StringMsg, "/agri/state", on_state)
node.subscribe(Image, "/agri/chase", on_image)

# ---------------------------------------------------------------- camera path
hist = []                                         # (t, cam pos, focal point, playback rate)
index = []                                        # saved frames: (t, rate, cam pos, focal point)
running = {"on": True}


def look_at(cp, fp):
    d = fp - cp
    yaw = np.arctan2(d[1], d[0]); pitch = np.arctan2(-d[2], np.hypot(d[0], d[1]))
    cy, sy, cpi, spi = np.cos(yaw / 2), np.sin(yaw / 2), np.cos(pitch / 2), np.sin(pitch / 2)
    return (cy * cpi, -sy * spi, cy * spi, sy * cpi)


def smooth(u):
    return u * u * (3 - 2 * u)


def path_loop():
    t_last = None; cam_yaw = None; p_last = None; v_f = np.zeros(2)
    u_ov = 0.0; u_orb = 1.0; lr = np.log(2.0); t_orb0 = None
    cp_f = fp_f = None
    while running["on"]:
        with lock:
            t = odom["t"]
            if t is None:
                pass
            else:
                p, yaw = odom["p"].copy(), odom["yaw"]
            ph, lane, n = state["phase"], state["lane"], state["n"]
        if t is None or (t_last is not None and t - t_last < 1 / FPS - 1e-4):
            time.sleep(0.002); continue
        if t_last is not None and t < t_last - 1e-3:  # world reset
            t_last = None
        dt = 0.0 if t_last is None else t - t_last
        t_last = t
        if p_last is not None and dt > 0:
            v_f += ((p[:2] - p_last[:2]) / dt - v_f) * (1 - np.exp(-dt / 0.3))
        p_last = p
        hd = np.arctan2(v_f[1], v_f[0]) if np.hypot(*v_f) > 1.0 else yaw
        cam_yaw = hd if cam_yaw is None else cam_yaw + np.angle(np.exp(1j * (hd - cam_yaw))) * (1 - np.exp(-dt / (2.2 + 3.8 * u_ov)))
        # phases (sim/planner.py): 0 pre-flight, 1 arming, 5 spraying, 6 headland turn
        over = ph in (5, 6) and 1 <= lane <= n - 2
        u_ov = float(np.clip(u_ov + (dt / 8.0 if over else -dt / 8.0), 0, 1))
        u_orb = float(np.clip(u_orb + (dt / 3.0 if ph <= 1 else -dt / 3.0), 0, 1))
        r_t = np.log(FAST) if over else (np.log(2.0) if ph <= 1 else 0.0)
        lr += (r_t - lr) * (1 - np.exp(-dt / 2.0))
        f, o = smooth(u_ov), smooth(u_orb)
        fw = np.array([np.cos(cam_yaw), np.sin(cam_yaw), 0]); lf = np.array([-fw[1], fw[0], 0])
        cp = p - 7.0 * fw + 2.2 * lf + [0, 0, 3.2]; fp = p + 2.5 * fw + [0, 0, -0.2]
        cp_o = p + np.array([-5.0, -11.0, 8.5]); fp_o = p + np.array([1.5, 2.0, -1.2])
        cp = (1 - f) * cp + f * cp_o; fp = (1 - f) * fp + f * fp_o
        if o > 0:                                 # slow orbit around the parked drone
            t_orb0 = t if t_orb0 is None else t_orb0
            a = cam_yaw + np.pi * 0.85 - (t - t_orb0) * 0.12
            cp_b = p + np.array([np.cos(a) * 6.0, np.sin(a) * 6.0, 2.4 + min(t - t_orb0, 10) * 0.1]); fp_b = p + [0, 0, 0.4]
            cp = (1 - o) * cp + o * cp_b; fp = (1 - o) * fp + o * fp_b
        if cp_f is None or dt > 1.0:
            cp_f, fp_f = cp, fp
        k = 1 - np.exp(-dt / 0.25)
        cp_f = cp_f + (cp - cp_f) * k; fp_f = fp_f + (fp - fp_f) * k
        q = look_at(cp_f, fp_f)
        try:
            setter.stdin.write(" ".join(f"{x:.4f}" for x in (*cp_f, *q)) + "\n")
        except (BrokenPipeError, OSError):
            break
        with lock:
            hist.append((t, cp_f.copy(), fp_f.copy(), float(np.exp(lr))))
            del hist[:-300]


def save_loop():
    vt = 0.0; t_prev = None
    while running["on"] or not frames.empty():
        try:
            t, data, w, h = frames.get(timeout=0.2)
        except queue.Empty:
            continue
        with lock:
            if not hist:
                continue
            # the image shows the camera pose that was set one frame before it was rendered
            k = max(0, min(range(len(hist)), key=lambda j: abs(hist[j][0] - (t - 1 / FPS))))
            _, cp, fp, r = hist[k]
        if t_prev is None or t < t_prev:
            vt = 1 / FPS
        else:
            vt += (t - t_prev) / r
        t_prev = t
        if vt < 1 / FPS - 1e-4:
            continue
        vt -= 1 / FPS
        img = np.frombuffer(data, np.uint8).reshape(h, w, 3)
        cv2.imwrite(os.path.join(OUT, "chase", f"{int(round(t * 1000)):010d}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        index.append((t, r, *cp, *fp))


def stop(*_):
    running["on"] = False


signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
threading.Thread(target=path_loop, daemon=True).start()
saver = threading.Thread(target=save_loop); saver.start()
threading.Thread(target=lambda: (sys.stdin.read(), stop()), daemon=True).start()   # parent closed the pipe
while running["on"]:
    time.sleep(0.2)
saver.join(timeout=30)
np.save(os.path.join(OUT, "chase_index.npy"), np.array(index))
try:
    setter.stdin.close()
except OSError:
    pass
print(f"chase camera: {len(index)} frames saved in {os.path.join(OUT, 'chase')}", flush=True)
