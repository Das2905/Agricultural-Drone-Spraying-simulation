"""Mission dashboard drawing, shared by the live Gazebo HUD (gazebo/hud.py) and the video (gazebo/render_video.py).

Same look as the Python-simulation video (sim/render.py): onboard camera with crop detection, coverage map with the
applied dose, spray boom and tank, telemetry strip charts, flight data and rotor rpm. Every panel takes its position,
so the two layouts (1920x1080 video, 960x1080 GUI panel) reuse the same code.
"""
import os, sys
import numpy as np
import cv2
from PIL import ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "sim"))
from params import *                       # noqa: E402,F403
from planner import PHASES, PH             # noqa: E402
import vision as V                         # noqa: E402

FD = "/System/Library/Fonts/"


def font(name, size, idx=0):
    try:
        return ImageFont.truetype(FD + name, size, index=idx)
    except OSError:
        return ImageFont.load_default(size)


F_TITLE = font("Avenir Next.ttc", 30, 2); F_H = font("Avenir Next.ttc", 19, 2); F_S = font("Avenir Next.ttc", 16, 0)
F_XS = font("Avenir Next.ttc", 14, 0); F_NUM = font("Menlo.ttc", 18); F_NUMB = font("Menlo.ttc", 30, 1); F_NUMS = font("Menlo.ttc", 14)
F_BIG = font("Avenir Next.ttc", 54, 2); F_MID = font("Avenir Next.ttc", 26, 0)
BG = (16, 20, 26); PANEL = (24, 29, 37); EDGE = (52, 60, 72); TXT = (226, 232, 240); DIM = (140, 152, 168)
ACC = (56, 189, 248); OK = (74, 222, 128); WARN = (251, 191, 36); ORG = (251, 146, 60)
PH_COL = {0: DIM, 1: WARN, 2: ACC, 3: ACC, 4: ACC, 5: OK, 6: WARN, 7: ORG, 8: ACC, 9: ACC, 10: WARN, 11: OK}


# ------------------------------------------------------------------ geometry
def q2R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def euler(q):
    w, x, y, z = q
    roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
    yaw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return roll, pitch, yaw


# onboard camera: Gazebo camera frame pitched 52 deg down -> OpenCV optical frame
_c, _s = np.cos(CAM_PITCH), np.sin(CAM_PITCH)
R_MOUNT = np.array([[_c, 0, _s], [0, 1, 0], [-_s, 0, _c]])
M_GZ2CV = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)


def footprint(p, q):
    """Ground footprint (4 x 2, world metres) of the onboard camera."""
    R = q2R(q)
    Hig = np.linalg.inv(V.H_ground_to_img(R @ R_MOUNT @ M_GZ2CV, p + R @ CAM_POS))
    cs = np.array([[0, 0, 1], [V.CAM_W, 0, 1], [V.CAM_W, V.CAM_H, 1], [0, V.CAM_H, 1]], float)
    g_ = (Hig @ cs.T).T
    return g_[:, :2] / g_[:, 2:]


def overlay_camera(img, mask, dets):
    """Crop pixels tinted green, crops boxed yellow, rejected weeds boxed magenta."""
    vis = img.copy()
    if mask is not None:
        m_ = mask > 0
        vis[m_] = (vis[m_] * 0.55 + np.array([20, 230, 60]) * 0.45).astype(np.uint8)
        for (x, y, w, h, c, _) in dets:
            if c == "crop":
                cv2.rectangle(vis, (x, y), (x + w, y + h), (250, 250, 60), 1, cv2.LINE_AA)
            elif c == "weed":
                cv2.rectangle(vis, (x - 2, y - 2), (x + w + 2, y + h + 2), (255, 70, 200), 1, cv2.LINE_AA)
    return vis


def standby(img=None):
    out = np.zeros((V.CAM_H, V.CAM_W, 3), np.uint8) if img is None else (img * 0.25).astype(np.uint8)
    cv2.putText(out, "CAMERA STANDBY", (210, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2, cv2.LINE_AA)
    return out


# ------------------------------------------------------------------ coverage map
class CoverageMap:
    """Field picture with the applied dose (blue), planned path, flown track, camera footprint and the drone."""
    X0, Y0, WM, HM = -HEADLAND, -HEADLAND, FIELD_W + 2 * HEADLAND, FIELD_H + 2 * HEADLAND
    PPM = 6.9
    DGR = 0.1

    def __init__(self, path):
        tex = np.load(f"{OUT}/field_tex.npy")
        plants = np.load(f"{OUT}/field_plants.npz")["plants"]
        crop = plants[plants[:, 5] == 0]
        self.MW, self.MH = int(self.WM * self.PPM), int(self.HM * self.PPM)
        u0 = int((self.X0 - TEX_X0) / TEX_RES); u1 = int((self.X0 + self.WM - TEX_X0) / TEX_RES)
        v0 = int((TEX_Y1 - (self.Y0 + self.HM)) / TEX_RES); v1 = int((TEX_Y1 - self.Y0) / TEX_RES)
        self.base = (cv2.resize(np.ascontiguousarray(tex[v0:v1, u0:u1]), (self.MW, self.MH), interpolation=cv2.INTER_AREA) * 0.8).astype(np.uint8)
        x0, y0 = self.w2m(0, FIELD_H); x1, y1 = self.w2m(FIELD_W, 0)
        cv2.rectangle(self.base, (int(x0), int(y0)), (int(x1), int(y1)), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.polylines(self.base, [np.array([self.w2m(*q[:2]) for q in path[::20]], np.int32)], False, (200, 200, 200), 1, cv2.LINE_AA)
        hx, hy = self.w2m(*HOME)
        cv2.putText(self.base, "H", (int(hx) - 6, int(hy) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 60), 2, cv2.LINE_AA)
        self.grid = np.zeros((int(self.HM / self.DGR), int(self.WM / self.DGR)))
        self.pc_i = np.clip(((crop[:, 1] - self.Y0) / self.DGR).astype(int), 0, self.grid.shape[0] - 1)
        self.pc_j = np.clip(((crop[:, 0] - self.X0) / self.DGR).astype(int), 0, self.grid.shape[1] - 1)

    def w2m(self, x, y):
        return (x - self.X0) * self.PPM, (self.Y0 + self.HM - y) * self.PPM

    def add(self, s_):
        """One deposition event (t, cx, cy, hx, hy, sigma_along, sigma_across, litres, nozzle)."""
        _, cx, cy, hx, hy, sa, sc, amount = s_[:8]
        r = 3.0 * max(sa, sc); g = self.grid; R_ = self.DGR
        i0 = max(0, int((cy - r - self.Y0) / R_)); i1 = min(g.shape[0], int((cy + r - self.Y0) / R_) + 1)
        j0 = max(0, int((cx - r - self.X0) / R_)); j1 = min(g.shape[1], int((cx + r - self.X0) / R_) + 1)
        if i1 <= i0 or j1 <= j0:
            return
        yy = (self.Y0 + (np.arange(i0, i1) + 0.5) * R_ - cy)[:, None]
        xx = (self.X0 + (np.arange(j0, j1) + 0.5) * R_ - cx)[None, :]
        a = xx * hx + yy * hy; c = -xx * hy + yy * hx
        g[i0:i1, j0:j1] += amount * R_ * R_ / (2 * np.pi * sa * sc) * np.exp(-a * a / (2 * sa * sa) - c * c / (2 * sc * sc))

    def draw(self, p, q, track):
        lha = self.grid / (self.DGR * self.DGR / 1e4)
        d = cv2.resize(np.flipud(lha).astype(np.float32), (self.MW, self.MH), interpolation=cv2.INTER_LINEAR)
        al = (np.clip(d / RATE_LHA, 0, 1.25) / 1.25 * 0.72)[..., None]
        img = (self.base * (1 - al) + np.array([40, 150, 255], np.float32) * al).astype(np.uint8)
        if len(track) > 1:
            cv2.polylines(img, [np.array([self.w2m(*t_[:2]) for t_ in track], np.int32)], False, (255, 140, 40), 2, cv2.LINE_AA)
        yaw = np.radians(euler(q)[2])
        if p[2] > 1.0:
            cv2.polylines(img, [np.array([self.w2m(*g_) for g_ in footprint(p, q)], np.int32)], True, (255, 215, 50), 1, cv2.LINE_AA)
        cx, cy = self.w2m(p[0], p[1]); c, s = np.cos(yaw), np.sin(yaw)
        tri = np.array([[cx + a * c - b * s, cy - (a * s + b * c)] for a, b in [[14, 0], [-9, 8], [-5, 0], [-9, -8]]], np.int32)
        cv2.fillPoly(img, [tri], (255, 255, 255), cv2.LINE_AA); cv2.polylines(img, [tri], True, (20, 20, 20), 1, cv2.LINE_AA)
        cov = float((lha[self.pc_i, self.pc_j] >= 0.5 * RATE_LHA).mean() * 100)
        return img, cov


# ------------------------------------------------------------------ panel pieces (PIL ImageDraw, RGBA)
def caption(d, x, y, t1, t2=""):
    tw_ = d.textlength(t1, font=F_S) + (d.textlength(t2, font=F_XS) + 12 if t2 else 0)
    d.rectangle([x, y, x + tw_ + 20, y + 26], fill=(0, 0, 0, 150)); d.text((x + 10, y + 3), t1, font=F_S, fill=TXT)
    if t2:
        d.text((x + 22 + d.textlength(t1, font=F_S), y + 5), t2, font=F_XS, fill=DIM)


def phase_badge(d, x, y, phase, lane, n_lanes):
    lab = PHASES[phase] + (f"  {lane + 1}/{n_lanes}" if phase == PH["SPRAYING LANE"] else "")
    tw = d.textlength(lab, font=F_H)
    d.rounded_rectangle([x, y, x + tw + 36, y + 34], 8, fill=PH_COL[phase] + (50,), outline=PH_COL[phase])
    d.ellipse([x + 10, y + 12, x + 20, y + 22], fill=PH_COL[phase]); d.text((x + 26, y + 4), lab, font=F_H, fill=TXT)


def detection_bar(d, x, y, w, ncrop, nweed):
    d.rectangle([x, y, x + w, y + 26], fill=(0, 0, 0, 150))
    d.text((x + 10, y + 3), f"crops detected {ncrop:3d}     weeds rejected {nweed:2d}", font=F_XS, fill=(250, 250, 120))
    d.rectangle([x + w - 220, y + 9, x + w - 208, y + 19], outline=(250, 250, 60)); d.text((x + w - 202, y + 3), "crop", font=F_XS, fill=DIM)
    d.rectangle([x + w - 150, y + 9, x + w - 138, y + 19], outline=(255, 70, 200)); d.text((x + w - 132, y + 3), "weed (rejected)", font=F_XS, fill=DIM)


def strip_chart(d, x, y, w, h, lt, series, t_now, window, title, unit, lo, hi, col, current):
    d.rectangle([x, y, x + w, y + h], fill=(20, 24, 31), outline=EDGE)
    for gy in np.linspace(lo, hi, 3)[1:]:
        yy = y + h - (gy - lo) / (hi - lo) * h
        d.line([x, yy, x + w, yy], fill=(40, 46, 56)); d.text((x + w + 6, yy - 8), f"{gy:g}", font=F_NUMS, fill=DIM)
    k = np.nonzero((lt <= t_now) & (lt >= t_now - window))[0]
    if len(k) > 2:
        k = k[::max(1, len(k) // 600)]
        xs = x + (lt[k] - (t_now - window)) / window * w
        ys = y + h - (np.clip(series[k], lo, hi) - lo) / (hi - lo) * h
        d.line(list(zip(xs, ys)), fill=col, width=2)
    d.text((x + 8, y + 4), title, font=F_XS, fill=DIM)
    d.text((x + w - 110, y + 4), f"{current:6.2f} {unit}", font=F_NUMS, fill=col)


def nozzle_raster(d, x, y, w, h, lt, valves, t_now, window):
    d.rectangle([x, y, x + w, y + h], fill=(20, 24, 31), outline=EDGE)
    m = (lt <= t_now) & (lt >= t_now - window)
    if m.sum() > 1:
        xs = x + (lt[m] - (t_now - window)) / window * w
        vl = valves[m]
        for n in range(6):
            yy = y + 6 + n * (h - 10) / 6
            for k in np.nonzero(vl[:, n])[0]:
                d.line([xs[k], yy, xs[k], yy + (h - 10) / 6 - 2], fill=(56, 189, 248), width=2)
    d.text((x + 8, y - 20), "Nozzle valves 1-6 (vision-gated)", font=F_XS, fill=DIM)


def spray_panel(d, x, y, valve, flow, L):
    """SPRAY SYSTEM block, 460 x 270 px."""
    d.text((x, y + 4), "SPRAY SYSTEM", font=F_H, fill=ACC)
    bxs = x + 16; byb = y + 80
    d.line([bxs, byb, bxs + 420, byb], fill=(90, 98, 110), width=6)
    for n, ny in enumerate(NOZZLE_POS[:, 1]):
        xx = bxs + 210 - ny / 0.5 * 200; on = bool(valve[n])
        d.ellipse([xx - 13, byb - 13, xx + 13, byb + 13], fill=(56, 189, 248) if on else (50, 56, 66), outline=(200, 210, 220))
        d.text((xx - 5, byb - 10), str(n + 1), font=F_XS, fill=(10, 10, 10) if on else DIM)
        if on:
            d.polygon([(xx - 4, byb + 14), (xx + 4, byb + 14), (xx + 22, byb + 52), (xx - 22, byb + 52)], fill=(56, 189, 248, 70))
    d.text((bxs, y + 40), "boom (left)", font=F_XS, fill=DIM); d.text((bxs + 340, y + 40), "(right)", font=F_XS, fill=DIM)
    d.text((bxs, y + 150), "flow", font=F_XS, fill=DIM); d.text((bxs, y + 168), f"{flow:4.2f}", font=F_NUMB, fill=TXT)
    d.text((bxs + 100, y + 182), "L/min", font=F_XS, fill=DIM)
    d.text((bxs + 190, y + 150), "target rate", font=F_XS, fill=DIM); d.text((bxs + 190, y + 168), f"{RATE_LHA:.0f}", font=F_NUMB, fill=TXT)
    d.text((bxs + 250, y + 182), "L/ha", font=F_XS, fill=DIM)
    d.text((bxs, y + 222), f"tank  {L:5.2f} / {TANK_L0:.0f} L", font=F_NUMS, fill=TXT)
    d.rectangle([bxs, y + 244, bxs + 420, y + 262], outline=EDGE, fill=(20, 24, 31))
    d.rectangle([bxs + 2, y + 246, bxs + 2 + 416 * max(L, 0) / TANK_L0, y + 260], fill=(56, 189, 248))
    d.text((bxs + 320, y + 222), f"used {TANK_L0 - L:4.2f} L", font=F_NUMS, fill=DIM)


def telemetry_panel(d, x, y, w, lt, alt, spd, valves, t_now, window, i):
    d.text((x, y + 4), "TELEMETRY", font=F_H, fill=ACC)
    strip_chart(d, x, y + 34, w, 66, lt, alt, t_now, window, "altitude", "m", 0, 6, (56, 189, 248), alt[i])
    strip_chart(d, x, y + 108, w, 66, lt, spd, t_now, window, "ground speed", "m/s", 0, 7, (74, 222, 128), spd[i])
    nozzle_raster(d, x, y + 202, w, 66, lt, valves, t_now, window)


def flight_rows(p, v, q, xtrack, power, energy, wind, L):
    roll, pitch, yawd = euler(q)
    return [("position E/N", f"{p[0]:6.2f} / {p[1]:6.2f} m"), ("altitude", f"{p[2]:5.2f} m"),
            ("ground speed", f"{np.hypot(v[0], v[1]):5.2f} m/s"), ("heading", f"{(90 - yawd) % 360:5.1f} deg"),
            ("roll / pitch", f"{roll:5.1f} / {pitch:5.1f} deg"), ("lane x-track", f"{xtrack * 100:5.1f} cm"),
            ("power", f"{power / 1000:5.2f} kW"), ("energy", f"{energy:6.1f} Wh"),
            ("wind", f"{np.hypot(wind[0], wind[1]):4.1f} m/s"), ("mass", f"{M_DRY + L:5.2f} kg")]


def flight_panel(d, x, y, rows, per_col=5, col_w=330, subtitle=""):
    d.text((x, y + 4), "FLIGHT DATA", font=F_H, fill=ACC)
    if subtitle:
        d.text((x + 160, y + 7), subtitle, font=F_XS, fill=DIM)
    for k, (a, b) in enumerate(rows):
        cx = x + (k // per_col) * col_w; yy = y + 36 + (k % per_col) * 24
        d.text((cx, yy), a, font=F_XS, fill=DIM); d.text((cx + 118, yy - 1), b, font=F_NUMS, fill=TXT)


def rpm_bars(d, x, y, omega):
    rpm = np.asarray(omega) * 60 / (2 * np.pi)
    d.text((x, y), "rotor rpm", font=F_XS, fill=DIM)
    for n in range(6):
        bx0 = x + 90 + n * 58; h_ = min(rpm[n] / RPM_MAX, 1) * 52
        d.rectangle([bx0, y + 52 - 52, bx0 + 40, y + 52], outline=EDGE, fill=(20, 24, 31))
        d.rectangle([bx0, y + 52 - h_, bx0 + 40, y + 52], fill=(251, 146, 60) if n % 2 == 0 else (250, 204, 21))
        d.text((bx0 + 4, y + 54), f"{rpm[n]:4.0f}", font=F_NUMS, fill=DIM)


def progress(d, x, y, phase, lane, n_lanes, cov, bar_w=220):
    done = n_lanes if phase >= PH["FIELD COMPLETE - SPRAYER OFF"] else (lane + (1 if phase == PH["HEADLAND TURN"] else 0) if lane >= 0 else 0)
    d.text((x, y), f"lanes {done:2d}/{n_lanes}", font=F_NUMS, fill=TXT)
    d.text((x + 140, y), f"crop plants sprayed {cov:5.1f} %", font=F_NUMS, fill=TXT)
    d.rectangle([x + 430, y + 2, x + 430 + bar_w, y + 16], outline=EDGE, fill=(20, 24, 31))
    d.rectangle([x + 432, y + 4, x + 432 + (bar_w - 4) * cov / 100, y + 14], fill=OK)
