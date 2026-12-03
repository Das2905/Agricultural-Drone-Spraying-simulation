"""Replay a logged Gazebo flight through the spray-boom logic (gazebo/sprayer.py) with a crop map, offline.

    python gazebo/tools/replay_sprayer.py [RUN_DIR] [--map perfect|none] [--set ALONG_HALF=0.6 ...]

The crop map is built from the field's plant list ("perfect" = what an ideal detector would map, every crop disc;
"none" = the camera saw nothing, so the fail-safe sprays everywhere; "yolo" = the map the drone built in that flight). Prints the crop dose statistics, the liquid
saved and where the plants under 50 % / 80 % are. Used to tune the valve look-up windows so no crop is missed.
"""
import os, sys, argparse
import numpy as np
import cv2

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "sim")); sys.path.insert(0, HERE)
from params import FIELD_W, FIELD_H, HOME, FALLOW_X, BARE_PATCHES, RATE_LHA, TANK_L0   # noqa: E402
from planner import build_mission                                                   # noqa: E402
import vision as V                                                                      # noqa: E402
import sprayer as S                                                                     # noqa: E402


def quat2rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def perfect_map(plants, dilate=0.0):
    cm = V.CropMap(); cm.seen[:] = 255
    for x, y, r, *_rest, cls in plants:
        if cls == 0:
            j = int((x - V.MAP_X0) / V.MAP_RES); i = int((y - V.MAP_Y0) / V.MAP_RES)
            cv2.circle(cm.crop, (j, i), max(1, int(round((r + dilate) / V.MAP_RES))), 255, -1)
    return cm


def run(log, plants, cmap, quiet=False):
    ref, info = build_mission([HOME[0], HOME[1], log["pos"][0][2]])
    sp = S.Sprayer(info["spacing"], info["h_noz"])
    t = log["t"]; L = TANK_L0; used = 0.0
    # estimated velocity from the EKF track (as the companion has it)
    est = log["est"]; v_est = np.gradient(est, t, axis=0) if len(t) > 2 else np.zeros_like(est)
    for k in range(1, len(t)):
        dt = t[k] - t[k - 1]
        if dt <= 0:
            continue
        i_ref = min(int(log["tau"][k] / 0.01), len(ref["t"]) - 1)
        active = bool(ref["spray"][i_ref]) and t[k] > 3.5 and log["armed"][k]
        if "safety_stop" in log:                 # the boom is shut while a person is near (safety stop / back-off)
            active = active and not log["safety_stop"][k] and log["speed_scale"][k] > 0
        R = quat2rot(log["quat"][k])
        L0 = L
        L, _flow, _ch, _dp = sp.step(t[k], t[k], dt, (est[k], R, v_est[k]), (log["pos"][k], R, log["vel"][k]),
                                     active, cmap, L)
        used += L0 - L
    d, crop = S.crop_dose(sp.dep, plants)
    return d, crop, used, sp


def where(crop):
    x, y = crop[:, 0], crop[:, 1]
    lab = np.full(len(crop), "interior", object)
    lab[(x < 1.0) | (x > FIELD_W - 1.0)] = "field ends (x)"
    lab[(y < 1.0) | (y > FIELD_H - 1.0)] = "field sides (y)"
    lab[(x > FALLOW_X[0] - 1.0) & (x < FALLOW_X[1] + 1.0)] = "fallow border"
    for (cx, cy), rad in BARE_PATCHES:
        lab[np.hypot(x - cx, y - cy) < rad + 1.0] = "bare-patch border"
    return lab


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default=os.path.join(ROOT, "out", "gazebo_px4_ros2"))
    ap.add_argument("--map", default="perfect", choices=["perfect", "none", "yolo"],
                    help="yolo: the crop map the drone built in that flight (RUN/cropmap_yolo.npz)")
    ap.add_argument("--dilate", type=float, default=0.0, help="m, grow every mapped crop disc")
    ap.add_argument("--set", nargs="*", default=[], help="sprayer constants, e.g. ALONG_HALF=0.6")
    a = ap.parse_args()
    for kv in a.set:
        k, v = kv.split("="); setattr(S, k, float(v))
    log = dict(np.load(os.path.join(a.run, "log.npz")))
    plants = np.load(os.path.join(ROOT, "out", "field_plants.npz"))["plants"]
    if a.map == "perfect":
        cmap = perfect_map(plants, a.dilate)
    elif a.map == "yolo":
        cmap = V.CropMap(); z = np.load(os.path.join(a.run, "cropmap_yolo.npz"))
        cmap.crop[:], cmap.seen[:] = z["crop"], z["seen"]
    else:
        cmap = V.CropMap()
    d, crop, used, sp = run(log, plants, cmap)
    full = RATE_LHA * FIELD_W * FIELD_H / 1e4
    print(f"ALONG_HALF={S.ALONG_HALF} ACROSS_EXTRA={S.ACROSS_EXTRA} GATE_MARGIN={S.GATE_MARGIN} dilate={a.dilate}")
    print(f"crops {len(d)}  >=80%: {np.mean(d >= 0.8) * 100:.2f}%  <50%: {np.sum(d < 0.5)}  "
          f"min {d.min() * 100:.0f}%  median {np.median(d) * 100:.0f}%  liquid {used:.2f} L "
          f"(blanket {full:.2f} L, saving {100 * (1 - used / full):.1f}%)")
    lab = where(crop)
    for thr in (0.5, 0.8):
        bad = d < thr
        if bad.any():
            u, c = np.unique(lab[bad], return_counts=True)
            print(f"  under {int(thr * 100)}%: " + ", ".join(f"{x} {n}" for x, n in zip(u, c)))
