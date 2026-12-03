"""Render a recorded ROS 2 / PX4 Gazebo mission (launch with record:=true) to a 1920x1080 MP4, in the layout of the
Python-simulation video (sim/render.py): 3D chase view | onboard camera with crop detection | coverage map, and a telemetry strip.

The 3D view and the onboard camera are the frames Gazebo rendered during the flight (gazebo/chase_cam.py and the
drone's camera sensor). The flown track and the camera footprint are drawn over the chase view; the panels come from
the mission log.

    .venv/bin/python gazebo/render_video.py [run folder, default out/gazebo_px4_ros2] [--preview]
"""
import json, os, sys, time
import numpy as np
import cv2
from PIL import Image, ImageDraw
import imageio_ffmpeg

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dashboard import *                    # noqa: E402,F403  (also brings sim/params, PHASES, PH)
import dashboard as DB                     # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
FAST = "--preview" in sys.argv
RUN = os.path.abspath(args[0]) if args else os.path.join(OUT, "gazebo_px4_ros2")
REC = os.path.join(RUN, "video")
LOG = np.load(os.path.join(RUN, "log.npz"))
RES = json.load(open(os.path.join(RUN, "result.json")))
STAMPS = np.load(os.path.join(RUN, "stamps.npy"))
CIDX = np.load(os.path.join(REC, "chase_index.npy"))          # t_sim, rate, cam pos (3), focal point (3)
FPS = 30
W, H = 1920, 1080
lt = LOG["t"]; N = len(lt)
T0 = float(LOG["t_start"])
lanes_y = LOG["lanes_y"]
cam_files = sorted(os.listdir(os.path.join(REC, "cam")))
cam_t = np.array([int(f[:-4]) / 1000 for f in cam_files])
chase_dir = os.path.join(REC, "chase")
frames = [(t - T0, r, c[0:3], c[3:6], os.path.join(chase_dir, f"{int(round(t * 1000)):010d}.jpg"))
          for t, r, *c in CIDX if 0 <= t - T0 <= lt[-1]]
frames = [f for f in frames if os.path.exists(f[4])]
if FAST:
    frames = [frames[int(k)] for k in np.linspace(0, len(frames) - 1, 12)]
INTRO, OUTRO = (2, 3) if FAST else (int(3.5 * FPS), int(6.5 * FPS))
print(f"{len(frames)} chase frames + {INTRO + OUTRO} cards = {(len(frames) + INTRO + OUTRO) / FPS:.1f} s of video")


def idx(t):
    return int(np.clip(np.searchsorted(lt, t, side="right") - 1, 0, N - 1))


# ------------------------------------------------------------------ 3D chase view: Gazebo frame + overlays
F_PIX = 640 / np.tan(1.384 / 2)


def project(P, cp, fp):
    d = fp - cp; d /= np.linalg.norm(d)
    lf = np.cross([0, 0, 1.0], d); lf /= np.linalg.norm(lf); up = np.cross(d, lf)
    Q = P - cp
    z = Q @ d
    ok = z > 0.5
    u = 640 - F_PIX * (Q @ lf) / np.maximum(z, 1e-3); v = 360 - F_PIX * (Q @ up) / np.maximum(z, 1e-3)
    return np.column_stack([u, v]), ok


def polyline(img, P, cp, fp, col, th):
    uv, ok = project(P, cp, fp)
    seg = []
    for k in range(len(uv)):
        if ok[k]:
            seg.append(uv[k])
        elif len(seg) > 1:
            cv2.polylines(img, [np.array(seg, np.int32)], False, col, th, cv2.LINE_AA); seg = []
        else:
            seg = []
    if len(seg) > 1:
        cv2.polylines(img, [np.array(seg, np.int32)], False, col, th, cv2.LINE_AA)


def chase_panel(ts, cp, fp, path):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    i = idx(ts)
    ov = img.copy()
    tr = LOG["pos"][0:i + 1:5]
    if len(tr) > 2 and ts > 3:
        polyline(ov, tr, cp, fp, (255, 140, 38), 3)
    if LOG["pos"][i][2] > 1.0:
        g_ = footprint(LOG["pos"][i], LOG["quat"][i])
        polyline(ov, np.column_stack([np.vstack([g_, g_[:1]]), np.full(5, 0.08)]), cp, fp, (255, 217, 50), 2)
    return cv2.addWeighted(ov, 0.9, img, 0.1, 0)


def camera_panel(ts):
    k = np.searchsorted(cam_t, ts, side="right") - 1
    img = None if k < 0 else cv2.cvtColor(cv2.imread(os.path.join(REC, "cam", cam_files[k])), cv2.COLOR_BGR2RGB)
    if img is None or LOG["pos"][idx(ts)][2] < 0.9:
        return standby(img)
    return img


CMAP = CoverageMap(LOG["path"])
st_ptr = 0


def map_panel(ts):
    global st_ptr
    while st_ptr < len(STAMPS) and STAMPS[st_ptr, 0] <= ts:
        CMAP.add(STAMPS[st_ptr]); st_ptr += 1
    i = idx(ts)
    return CMAP.draw(LOG["pos"][i], LOG["quat"][i], LOG["pos"][:i + 1:8])


ALT = LOG["pos"][:, 2]; SPD = np.hypot(LOG["vel"][:, 0], LOG["vel"][:, 1])
SUB3D = "Gazebo Harmonic physics + ogre2 rendering, PX4 SITL over ROS 2"


def compose(ts, frame3d, cam, mapimg, cov, speed_label):
    i = idx(ts)
    canvas = Image.new("RGB", (W, H), BG)
    canvas.paste(Image.fromarray(frame3d), (0, 60))
    canvas.paste(Image.fromarray(cam), (1280, 60))
    mp = Image.new("RGB", (640, 360), PANEL); mp.paste(Image.fromarray(mapimg), ((640 - CMAP.MW) // 2, (360 - CMAP.MH) // 2))
    canvas.paste(mp, (1280, 420))
    d = ImageDraw.Draw(canvas, "RGBA")
    d.rectangle([0, 0, W, 60], fill=(12, 15, 20))
    d.text((24, 12), "Autonomous Agricultural Hexacopter  |  Pesticide Spraying Mission", font=F_TITLE, fill=TXT)
    phase_badge(d, 1050, 13, int(LOG["phase"][i]), int(LOG["lane"][i]), len(lanes_y))
    mm, ss = divmod(ts, 60)
    d.text((1620, 16), f"T+ {int(mm):02d}:{ss:04.1f}", font=F_NUM, fill=TXT)
    d.text((1790, 16), speed_label, font=F_NUM, fill=WARN if speed_label != "1x" else DIM)
    caption(d, 0, 60, "3D CHASE VIEW", SUB3D)
    caption(d, 1280, 60, "ONBOARD CAMERA", "Gazebo camera sensor, YOLO11n crop detection (ROS 2 node)")
    detection_bar(d, 1280, 394, 640, int(LOG["ncrop"][i]), int(LOG["nweed"][i]))
    caption(d, 1280, 420, "COVERAGE MAP", "deposition (blue) | planned path | flown track")
    d.line([1280, 60, 1280, 780], fill=EDGE, width=2); d.line([1280, 420, 1920, 420], fill=EDGE, width=2)
    d.line([0, 780, W, 780], fill=EDGE, width=2)
    y0 = 790
    spray_panel(d, 24, y0, LOG["valve"][i], LOG["flow"][i], LOG["liquid"][i])
    telemetry_panel(d, 520, y0, 640, lt, ALT, SPD, LOG["valve"], ts, 40.0 if speed_label == "1x" else 120.0, i)
    rows = flight_rows(LOG["pos"][i], LOG["vel"][i], LOG["quat"][i], LOG["xtrack"][i], LOG["power"][i], LOG["energy"][i],
                       LOG["wind"][i], LOG["liquid"][i])
    flight_panel(d, 1250, y0, rows, subtitle="flight controller: PX4 SITL via ROS 2")
    rpm_bars(d, 1250, y0 + 160, LOG["omega"][i])
    progress(d, 1250, y0 + 244, int(LOG["phase"][i]), int(LOG["lane"][i]), len(lanes_y), cov)
    return canvas


def title_card(base):
    im = Image.alpha_composite(Image.fromarray(base).convert("RGBA"), Image.new("RGBA", (W, H), (8, 12, 18, 205)))
    d = ImageDraw.Draw(im)
    d.text((120, 300), "Autonomous Agricultural Spraying Drone", font=F_BIG, fill=TXT)
    d.text((122, 380), "Gazebo Harmonic + PX4 SITL + ROS 2 Jazzy  |  hexacopter, 15 L tank, 6-nozzle boom",
           font=F_MID, fill=ACC)
    fc = "PX4 commanded over ROS 2 (uXRCE-DDS): companion node publishes /fmu/in/trajectory_setpoint; camera via ros_gz_bridge"
    lines = ["Gazebo rigid-body physics with six motor models; mass, CoG and inertia from the CAD assembly (27.0 kg take-off)",
             fc,
             "Onboard camera rendered by Gazebo; YOLO11n trained on auto-labelled renders detects the crops",
             f"Boustrophedon coverage: {len(lanes_y)} lanes at {float(LOG['spacing']):.2f} m spacing, flown in "
             + "PX4 Offboard mode",
             "Vision-gated nozzles with valve latency, droplet drift and ground-speed flow control; return-to-home and landing"]
    for j, s in enumerate(lines):
        d.text((124, 470 + j * 40), "•  " + s, font=F_H, fill=(200, 210, 222))
    return np.array(im.convert("RGB"))


def end_card(base):
    im = Image.alpha_composite(Image.fromarray(base).convert("RGBA"), Image.new("RGBA", (W, H), (8, 12, 18, 215)))
    d = ImageDraw.Draw(im)
    d.text((120, 120), "MISSION COMPLETE" if RES["completed"] else "MISSION INCOMPLETE", font=F_BIG, fill=OK if RES["completed"] else WARN)
    d.text((122, 200), "Field covered, sprayer off, returned home and landed autonomously", font=F_MID, fill=TXT)
    R_ = RES
    items = [("Field", f"{FIELD_W:.0f} x {FIELD_H:.0f} m  ({FIELD_W * FIELD_H / 1e4:.2f} ha), {R_['crop_plants']} crop plants"),
             ("Mission", f"{R_['mission_time_s'] / 60:.1f} min, {R_['flown_path_m'] / 1000:.2f} km flown, {R_['lanes']} lanes at {R_['lane_spacing_m']:.2f} m"),
             ("Lane tracking", f"cross-track error {R_['xtrack_rms_cm']:.1f} cm RMS (max {R_['xtrack_max_cm']:.0f} cm) at 4 m/s, 2.6 m altitude"),
             ("Dose on crops", f"median {R_['dose_median_L_ha']:.1f} L/ha (target {R_['target_rate_L_ha']:.0f}), {R_['plants_ge_80pct']:.1f} % of plants >= 80 % of target"),
             ("Spot spraying", f"{R_['liquid_used_L']:.2f} L used vs {R_['blanket_volume_L']:.2f} L blanket ({R_['saving_pct']:.1f} % saved); "
                               f"{R_['on_fallow_pct'] + R_['on_bare_patches_pct']:.1f} % landed on bare soil"),
             ("Landing", f"{R_['landing_error_cm']:.1f} cm from the pad centre" + (f"; energy used {R_['energy_Wh']:.0f} Wh" if "energy_Wh" in R_ else ""))]
    for j, (a, b) in enumerate(items):
        d.text((124, 300 + j * 62), a, font=F_H, fill=ACC); d.text((360, 298 + j * 62), b, font=F_MID, fill=TXT)
    d.text((124, 720), "Simulated in Gazebo Harmonic (gz-sim 8) with PX4 SITL as the flight controller, commanded through ROS 2 Jazzy"
           + ". Drone geometry and mass properties from the CAD assembly.", font=F_S, fill=DIM)
    return np.array(im.convert("RGB"))


# ------------------------------------------------------------------ main loop
out_path = os.path.join(RUN, "agri_drone_mission_gazebo_px4_ros2" + ("_preview" if FAST else "") + ".mp4")
writer = imageio_ffmpeg.write_frames(out_path, (W, H), fps=FPS, codec="libx264", quality=None, macro_block_size=1,
                                     output_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"])
writer.send(None)
t0 = time.time(); first = last = None
for k, (ts, r, cp, fp, path) in enumerate(frames):
    f3 = chase_panel(ts, np.array(cp), np.array(fp), path)
    mimg, cov = map_panel(ts)
    canvas = np.array(compose(ts, f3, camera_panel(ts), mimg, cov, "1x" if r < 1.15 else f"{r:.0f}x"))
    if first is None:
        first = canvas
        tc = title_card(canvas)
        for _ in range(INTRO):
            writer.send(np.ascontiguousarray(tc))
    writer.send(np.ascontiguousarray(canvas)); last = canvas
    if FAST:
        Image.fromarray(canvas).save(os.path.join(REC, f"_preview_{k}.png"))
    if k % 200 == 0:
        el = time.time() - t0
        print(f"frame {k}/{len(frames)}  t={ts:6.1f}s  {el:5.0f}s elapsed, eta {el / (k + 1) * (len(frames) - k):4.0f}s", flush=True)
ec = end_card(last)
for _ in range(OUTRO):
    writer.send(np.ascontiguousarray(ec))
writer.close()
Image.fromarray(ec).save(os.path.join(REC, "_endcard.png")); Image.fromarray(title_card(first)).save(os.path.join(REC, "_titlecard.png"))
print("wrote", out_path, f"({time.time() - t0:.0f} s)")
