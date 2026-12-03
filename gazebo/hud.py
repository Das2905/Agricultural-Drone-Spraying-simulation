"""Live mission dashboard for the Gazebo GUI (helper process of gazebo/mission.py).

Draws the panels of the mission video (gazebo/dashboard.py) at up to 5 Hz into a 960x1080 image and publishes it
on /agri/hud, which the GUI's "Mission dashboard" panel shows next to the 3D view. Drawing runs here, not in the
control loop. Input on stdin: length-prefixed pickles from mission.py (init, telemetry samples, deposition events,
camera frames with the detection overlay).

    hud.py OUT_PNG      (the last dashboard image is saved there at the end)
"""
import os, sys, time, struct, pickle, threading
import numpy as np
from PIL import Image as PImage, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dashboard import *                    # noqa: E402,F403
from gz.transport13 import Node            # noqa: E402
from gz.msgs10.image_pb2 import Image      # noqa: E402

OUT_PNG = sys.argv[1] if len(sys.argv) > 1 else None
W, H = 960, 1080
node = Node()
pub = node.advertise("/agri/hud", Image)

lock = threading.Lock()
S = {"init": None, "rows": {}, "n": 0, "cam": None, "safe": None, "new": False, "eof": False}
CAP = 20000                                       # telemetry samples kept (10 Hz -> 33 min)
cmap = None


def reader():
    global cmap
    f = sys.stdin.buffer
    while True:
        hdr = f.read(4)
        if len(hdr) < 4:
            break
        msg = pickle.loads(f.read(struct.unpack("<I", hdr)[0]))
        with lock:
            if "init" in msg:
                S["init"] = msg["init"]; cmap = CoverageMap(msg["init"]["path"]); S["rows"] = {}; S["n"] = 0
            if "row" in msg and S["n"] < CAP:
                for k, v in msg["row"].items():
                    if k not in S["rows"]:
                        S["rows"][k] = np.zeros((CAP,) + np.shape(v), np.asarray(v).dtype if np.ndim(v) else float)
                    S["rows"][k][S["n"]] = v
                S["n"] += 1
            for s_ in msg.get("stamps", ()):
                if cmap is not None:
                    cmap.add(s_)
            if msg.get("cam") is not None:
                S["cam"] = msg["cam"]
            if msg.get("safe") is not None:
                S["safe"] = msg["safe"]
            S["new"] = True
    with lock:
        S["eof"] = True


RED = (239, 68, 68)


def safety_view(sf, w, h, big):
    """Forward camera with the YOLO boxes (people, animals, objects) and the depth camera's obstacle box."""
    img = PImage.fromarray(sf["img"]).resize((w, h))
    d = ImageDraw.Draw(img, "RGBA"); k = w / 640.0
    for x, y, bw, bh, lab, sc, dist in sf["people"]:
        col = RED if lab in ("person", "dog", "cat", "horse", "sheep", "cow", "bear") else WARN
        d.rectangle([x * k, y * k, (x + bw) * k, (y + bh) * k], outline=col, width=3 if big else 2)
        if big:
            t_ = f"{lab.upper()} {dist:.0f} m  {sc:.2f}"
            d.rectangle([x * k, y * k - 20, x * k + d.textlength(t_, font=F_XS) + 8, y * k], fill=col + (210,))
            d.text((x * k + 4, y * k - 19), t_, font=F_XS, fill=(255, 255, 255))
    ob = sf.get("obst")
    if ob is not None:
        x, y, bw, bh = ob["box"]
        d.rectangle([x * k, y * k, (x + bw) * k, (y + bh) * k], outline=ORG, width=3 if big else 2)
        if big:
            t_ = f"IN PATH: {ob['label'].upper()} {ob['dist']:.1f} m, {ob['h']:.1f} m tall"
            d.rectangle([x * k, (y + bh) * k, x * k + d.textlength(t_, font=F_XS) + 8, (y + bh) * k + 20], fill=ORG + (210,))
            d.text((x * k + 4, (y + bh) * k + 1), t_, font=F_XS, fill=(0, 0, 0))
    return img


def draw():
    ini = S["init"]; n = S["n"]
    R = {k: v[:n] for k, v in S["rows"].items()}
    i = n - 1
    lt = R["t"]; ts = lt[i]
    p, q = R["pos"][i], R["quat"][i]
    phase, lane, nl = int(R["phase"][i]), int(R["lane"][i]), ini["n_lanes"]
    canvas = PImage.new("RGB", (W, H), BG)
    cam = S["cam"]
    sf = S["safe"]
    alert = sf is not None and sf["stopped"]
    if alert:                                       # safety stop: the forward camera fills the camera panel
        canvas.paste(safety_view(sf, 640, 360, True), (0, 56))
    else:
        canvas.paste(PImage.fromarray(cam if cam is not None and p[2] > 0.9 else standby(cam)), (0, 56))
        if sf is not None:                          # forward camera picture-in-picture
            canvas.paste(safety_view(sf, 224, 126, False), (640 - 230, 56 + 32))
    mimg, cov = cmap.draw(p, q, R["pos"][::5])
    mp = PImage.new("RGB", (640, 360), PANEL); mp.paste(PImage.fromarray(mimg), ((640 - cmap.MW) // 2, (360 - cmap.MH) // 2))
    canvas.paste(mp, (0, 416))
    d = ImageDraw.Draw(canvas, "RGBA")
    # top bar: title, phase, mission clock
    d.rectangle([0, 0, W, 56], fill=(12, 15, 20))
    d.text((18, 12), "Spraying Mission", font=F_TITLE, fill=TXT)
    phase_badge(d, 290, 11, phase, lane, nl)
    mm, ss = divmod(ts, 60)
    d.text((822, 17), f"T+ {int(mm):02d}:{ss:04.1f}", font=F_NUM, fill=TXT)
    if alert:
        caption(d, 0, 56, "FORWARD SAFETY CAMERA", "YOLO people / animals / objects + depth")
        d.rectangle([2, 58, 637, 414], outline=RED, width=4)
        flash = int(time.time() * 2) % 2 == 0
        why = sf["why"].upper()
        t1 = "SAFETY STOP - FORWARD CAMERA LOST" if sf["why"] == "camera lost" else f"SAFETY STOP - {why} {sf['d']:.0f} m AHEAD"
        t2 = ("boom off, backing off, sprays on when clear" if sf["spray"] else "braking, hovering until clear") + \
             f"   ({sf['hold']:.0f} s)"
        d.rectangle([0, 356, 640, 414], fill=(RED if flash else (150, 30, 30)) + (225,))
        d.text((14, 358), t1, font=F_H, fill=(255, 255, 255)); d.text((14, 386), t2, font=F_XS, fill=(255, 235, 235))
    else:
        caption(d, 0, 56, "ONBOARD CAMERA", "YOLO crop detection")
        detection_bar(d, 0, 390, 640, int(R["ncrop"][i]), int(R["nweed"][i]))
        if sf is not None:
            d.rectangle([640 - 230, 56 + 32, 640 - 6, 56 + 32 + 126], outline=EDGE, width=2)
            d.rectangle([640 - 230, 56 + 32 + 126, 640 - 6, 56 + 32 + 146], fill=(0, 0, 0, 170))
            d.text((640 - 224, 56 + 32 + 128), "FORWARD  safety camera", font=F_XS, fill=TXT)
    caption(d, 0, 416, "COVERAGE MAP", "dose (blue) | path | track")
    d.line([640, 56, 640, 776], fill=EDGE, width=2); d.line([0, 416, W, 416], fill=EDGE, width=2)
    d.line([0, 776, W, 776], fill=EDGE, width=2)
    # right column: flight data, rotor rpm, progress
    rows = flight_rows(p, R["vel"][i], q, R["xtrack"][i], R["power"][i], R["energy"][i], R["wind"][i], R["liquid"][i])
    flight_panel(d, 656, 60, rows, per_col=10)
    d.text((656, 336), ini["controller"], font=F_XS, fill=DIM)
    # safety status: what the forward camera sees and why the drone stopped
    d.text((656, 356), "SAFETY", font=F_H, fill=ACC)
    if sf is None:
        st_, col_ = "waiting for the forward camera", DIM
    elif alert:
        st_, col_ = ("STOPPED: camera lost" if sf["why"] == "camera lost" else f"STOPPED: {sf['why']} {sf['d']:.0f} m"), RED
    elif sf["people"] or sf.get("obst") is not None:
        seen = sorted({b_[4] for b_ in sf["people"]} | ({sf["obst"]["label"]} if sf.get("obst") else set()))
        st_, col_ = "seen, not in the way: " + ", ".join(seen), WARN
    else:
        st_, col_ = "path clear", OK
    d.ellipse([742, 362, 754, 374], fill=col_); d.text((760, 358), st_[:30], font=F_XS, fill=col_)
    if sf is not None:
        ns = sf.get("n_stop", {})
        d.text((660, 382), "stops: " + (", ".join(f"{k_} {v_}" for k_, v_ in sorted(ns.items())) if ns else "none"),
               font=F_XS, fill=DIM)
    d.text((656, 428), "ROTORS", font=F_H, fill=ACC)
    rpm = R["omega"][i] * 60 / (2 * np.pi)
    for k in range(6):
        bx = 660 + k * 48; h_ = min(rpm[k] / RPM_MAX, 1) * 80
        d.rectangle([bx, 462, bx + 36, 542], outline=EDGE, fill=(20, 24, 31))
        d.rectangle([bx, 542 - h_, bx + 36, 542], fill=(251, 146, 60) if k % 2 == 0 else (250, 204, 21))
        d.text((bx + 2, 546), f"{rpm[k]:4.0f}", font=F_NUMS, fill=DIM)
    d.text((660, 566), "rpm, motors 1-6", font=F_XS, fill=DIM)
    done = nl if phase >= PH["FIELD COMPLETE - SPRAYER OFF"] else (lane + (1 if phase == PH["HEADLAND TURN"] else 0) if lane >= 0 else 0)
    d.text((656, 606), "PROGRESS", font=F_H, fill=ACC)
    d.text((660, 640), "lanes", font=F_XS, fill=DIM); d.text((780, 638), f"{done:2d} / {nl}", font=F_NUMS, fill=TXT)
    d.rectangle([660, 662, 940, 674], outline=EDGE, fill=(20, 24, 31)); d.rectangle([662, 664, 662 + 276 * done / nl, 672], fill=ACC)
    d.text((660, 690), "crop plants sprayed", font=F_XS, fill=DIM); d.text((840, 688), f"{cov:5.1f} %", font=F_NUMS, fill=TXT)
    d.rectangle([660, 712, 940, 724], outline=EDGE, fill=(20, 24, 31)); d.rectangle([662, 714, 662 + 276 * cov / 100, 722], fill=OK)
    # bottom: spray system + telemetry
    spray_panel(d, 10, 784, R["valve"][i], R["flow"][i], R["liquid"][i])
    spd = np.hypot(R["vel"][:, 0], R["vel"][:, 1])
    telemetry_panel(d, 500, 784, 410, lt, R["pos"][:, 2], spd, R["valve"], ts, 40.0, i)
    return np.asarray(canvas)


threading.Thread(target=reader, daemon=True).start()
last = None; t_draw = 0.0
while True:
    with lock:
        eof = S["eof"]
        ready = S["new"] and S["init"] is not None and S["n"] > 0 and time.time() - t_draw > 0.2
        if ready:
            S["new"] = False
            try:
                img = draw()
            except Exception as e:                # never take the mission down because of the display
                print("hud:", e, flush=True); img = None
    if ready and img is not None:
        t_draw = time.time(); last = img
        msg = Image(); msg.width, msg.height = W, H; msg.step = W * 3
        msg.pixel_format_type = 3                 # RGB_INT8
        msg.data = img.tobytes()
        pub.publish(msg)
    if eof:
        break
    time.sleep(0.02)
if last is not None and OUT_PNG:
    PImage.fromarray(last).save(OUT_PNG)
