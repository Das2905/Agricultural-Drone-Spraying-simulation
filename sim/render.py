"""Render the logged mission to a 1920x1080 MP4.

Layout: 3D chase view (left) | onboard camera + crop detection (top right) | coverage map (middle right)
        telemetry strip (bottom): spray system, strip charts, flight data.
"""
import json, os, sys, time
import numpy as np
import cv2
import pyvista as pv
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg
from params import *
from planner import PHASES, PH
from core import stamp, q2R
import vision as V

FAST = "--preview" in sys.argv
LOG = np.load(f"{OUT}/log.npz")
STAMPS = np.load(f"{OUT}/stamps.npy")
RES = json.load(open(f"{OUT}/result.json"))
tex = np.load(f"{OUT}/field_tex.npy")
plants = np.load(f"{OUT}/field_plants.npz")["plants"]
mesh_npz = np.load(f"{ROOT}/cad/drone_mesh.npz")
FPS = 30
W, H = 1920, 1080
rng = np.random.default_rng(3)
lt = LOG["t"]; N = len(lt)
z0 = -SKID_PTS[0, 2]

# ------------------------------------------------------------------ fonts / colours
FD = "/System/Library/Fonts/"
def font(name, size, idx=0):
    return ImageFont.truetype(FD + name, size, index=idx)
F_TITLE = font("Avenir Next.ttc", 30, 2); F_H = font("Avenir Next.ttc", 19, 2); F_S = font("Avenir Next.ttc", 16, 0)
F_XS = font("Avenir Next.ttc", 14, 0); F_NUM = font("Menlo.ttc", 18); F_NUMB = font("Menlo.ttc", 30, 1); F_NUMS = font("Menlo.ttc", 14)
F_BIG = font("Avenir Next.ttc", 54, 2); F_MID = font("Avenir Next.ttc", 26, 0)
BG = (16, 20, 26); PANEL = (24, 29, 37); EDGE = (52, 60, 72); TXT = (226, 232, 240); DIM = (140, 152, 168)
ACC = (56, 189, 248); OK = (74, 222, 128); WARN = (251, 191, 36); ORG = (251, 146, 60)
PH_COL = {0: DIM, 1: WARN, 2: ACC, 3: ACC, 4: ACC, 5: OK, 6: WARN, 7: ORG, 8: ACC, 9: ACC, 10: WARN, 11: OK}

# ------------------------------------------------------------------ playback schedule (sim time per video frame)
ph = LOG["phase"]
t_l0 = lt[np.argmax(ph == PH["SPRAYING LANE"])]
t_fc = lt[np.argmax(ph == PH["FIELD COMPLETE - SPRAYER OFF"])]
t_end = lt[-1]
FAST_RATE = 8.0
def rate(t):
    a0, a1 = t_l0 + 13, t_l0 + 21
    b0, b1 = t_fc - 10, t_fc - 1
    if t < a0 or t > b1:
        return 1.0
    if t < a1:
        return 1 + (FAST_RATE - 1) * 0.5 * (1 - np.cos(np.pi * (t - a0) / (a1 - a0)))
    if t > b0:
        return 1 + (FAST_RATE - 1) * 0.5 * (1 + np.cos(np.pi * (t - b0) / (b1 - b0)))
    return FAST_RATE
sim_times = []; tt = 0.0
while tt < t_end:
    sim_times.append(tt); tt += rate(tt) / FPS
sim_times = np.array(sim_times)
INTRO, OUTRO = int(3.5 * FPS), int(6.5 * FPS)
if FAST:
    want = [2.0, 12.0, 22.0, t_l0 + 4, t_l0 + 10.5, t_l0 + 60, t_l0 + 150, t_fc + 3, t_fc + 14, t_end - 6, t_end - 1]
    sel = [int(np.argmin(np.abs(sim_times - w))) for w in want]
    sim_times = sim_times[sel]; INTRO, OUTRO = 2, 3
print(f"frames: {len(sim_times)} + {INTRO + OUTRO} cards, video {(len(sim_times) + INTRO + OUTRO) / FPS:.1f}s")


def idx(t):
    return int(min(N - 1, max(0, round(t * LOG_RATE))))


def euler(q):
    w, x, y, z = q
    roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
    yaw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return roll, pitch, yaw


# ------------------------------------------------------------------ 3D scene
pl = pv.Plotter(off_screen=True, window_size=(1280, 720), lighting="none")
pl.set_background("#a9c9e8", top="#4a86c5")
pl.add_light(pv.Light(position=(-0.45, 0.55, 1.0), focal_point=(0, 0, 0), intensity=0.95, positional=False, light_type="scene light"))
pl.add_light(pv.Light(position=(0.6, -0.4, 0.5), focal_point=(0, 0, 0), intensity=0.35, positional=False, light_type="scene light"))
pl.enable_anti_aliasing("msaa", multi_samples=8)

outer = pv.Plane(center=(30, 20, -0.02), i_size=700, j_size=700)
pl.add_mesh(outer, color=(0.50, 0.55, 0.36), ambient=0.3, diffuse=0.7)
gt = pv.Plane(center=((TEX_X0 + TEX_X1) / 2, (TEX_Y0 + TEX_Y1) / 2, 0.0), i_size=TEX_X1 - TEX_X0, j_size=TEX_Y1 - TEX_Y0, i_resolution=1, j_resolution=1)
gt.texture_map_to_plane(inplace=True)
pl.add_mesh(gt, texture=pv.read_texture(f"{OUT}/field_tex_3d.jpg"), ambient=0.35, diffuse=0.7, specular=0.0)

# crop plants: leaf fans (7 leaves x 8 triangles)
crop = plants[plants[:, 5] == 0]
nL, nP = 7, 8
pts_all, cols_all, faces_all = [], [], []
base_i = 0
ang_p = np.linspace(0, 2 * np.pi, nP, endpoint=False)
for x, y, r, rot, sh, _ in crop:
    for k in range(nL):
        a = rot + k * 2 * np.pi / nL
        Lf, Wf = r * 1.05, r * 0.34
        tilt = 0.55
        lx = Lf * 0.5 * (1 + np.cos(ang_p)); ly = Wf * np.sin(ang_p)
        lz = 0.02 + lx * np.sin(tilt) * 0.9
        gx = x + lx * np.cos(a) - ly * np.sin(a); gy = y + lx * np.sin(a) + ly * np.cos(a)
        P = np.column_stack([np.r_[x, gx], np.r_[y, gy], np.r_[0.03 + r * 0.25, lz + r * 0.25]])
        pts_all.append(P)
        c_in = np.array([0.42, 0.68, 0.28]) * sh; c_out = np.array([0.20, 0.45, 0.15]) * sh
        cols_all.append(np.vstack([c_in, np.tile(c_out, (nP, 1))]))
        f = np.column_stack([np.full(nP, 3), np.full(nP, base_i), base_i + 1 + np.arange(nP), base_i + 1 + (np.arange(nP) + 1) % nP])
        faces_all.append(f); base_i += nP + 1
pm = pv.PolyData(np.vstack(pts_all), np.vstack(faces_all).ravel())
pm["rgb"] = (np.clip(np.vstack(cols_all), 0, 1) * 255).astype(np.uint8)
pl.add_mesh(pm, scalars="rgb", rgb=True, ambient=0.35, diffuse=0.75, specular=0.05)
del pts_all, cols_all, faces_all
print("plants mesh", pm.n_cells, "tris")

# tree line / hedges around the farm
trees = pv.MultiBlock()
tr_pts = [(x, rng.uniform(56, 61)) for x in np.arange(-26, 92, 5.5)] + [(rng.uniform(-30, -26), y) for y in np.arange(-14, 56, 6)] + \
         [(rng.uniform(86, 92), y) for y in np.arange(-14, 56, 6)]
for x, y in tr_pts:
    h = rng.uniform(5, 9)
    pl.add_mesh(pv.Cylinder(center=(x, y, h * 0.25), direction=(0, 0, 1), radius=0.25, height=h * 0.5), color=(0.33, 0.24, 0.17))
    pl.add_mesh(pv.Sphere(radius=h * 0.38, center=(x, y, h * 0.68), theta_resolution=14, phi_resolution=10),
                color=tuple(np.array([0.20, 0.36, 0.17]) * rng.uniform(0.8, 1.15)), ambient=0.3, diffuse=0.7)

# planned path + flown trail
trail = pv.lines_from_points(np.array([[HOME[0], HOME[1], 0.3], [HOME[0], HOME[1], 0.31]]))
trail_actor = pl.add_mesh(trail, color=(1.0, 0.55, 0.15), line_width=2.5, opacity=0.9)

# drone actors
info = json.load(open(f"{ROOT}/cad/drone.json"))
drone_actors, prop_actors, disc_actors = [], [], []
for key in sorted({k.split("__")[0] for k in mesh_npz.files}):
    m = pv.PolyData(mesh_npz[f"{key}__v"].astype(float), np.column_stack([np.full(len(mesh_npz[f"{key}__t"]), 3), mesh_npz[f"{key}__t"]]).ravel())
    m = m.compute_normals(split_vertices=True, feature_angle=40)
    col = info["colors"].get(key, (0.08, 0.08, 0.09))
    spec = 0.5 if key in ("alu", "steel") else 0.25
    a = pl.add_mesh(m, color=col, ambient=0.25, diffuse=0.75, specular=spec, specular_power=25, smooth_shading=True)
    if key.startswith("propeller"):
        prop_actors.append((a, int(key.split("_")[1]) - 1))
    else:
        drone_actors.append(a)
for i, rp in enumerate(ROTOR_POS):
    d = pv.Disc(center=rp + [0, 0, 0.004], inner=0.02, outer=PROP_R, normal=(0, 0, 1), c_res=48)
    a = pl.add_mesh(d, color=(0.15, 0.15, 0.17), opacity=0.22)
    disc_actors.append(a)
shadow = pl.add_mesh(pv.Disc(center=(0, 0, 0.012), inner=0, outer=0.75, c_res=40), color="black", opacity=0.32)
fp_poly = pv.PolyData(np.zeros((5, 3)), lines=np.array([5, 0, 1, 2, 3, 4]))
fp_actor = pl.add_mesh(fp_poly, color=(1.0, 0.85, 0.2), line_width=2.5, opacity=0.9)
spray = pv.PolyData(np.zeros((1, 3)))
spray_actor = pl.add_mesh(spray, color=(0.88, 0.95, 1.0), point_size=2.5, render_points_as_spheres=False, opacity=0.5,
                          lighting=False)


def mat(R, p):
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p
    return M


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


# ------------------------------------------------------------------ chase camera path (filtered heading, rate-dependent distance)
cam_yaw = None; cams = []
for k, ts in enumerate(sim_times):
    i = idx(ts); p = LOG["pos"][i]; R = q2R(LOG["quat"][i]); yaw = np.arctan2(R[1, 0], R[0, 0])
    v = LOG["vel"][i]; r = rate(ts)
    hd = np.arctan2(v[1], v[0]) if np.hypot(v[0], v[1]) > 1.0 else yaw
    if cam_yaw is None:
        cam_yaw = hd
    dt = (sim_times[k] - sim_times[k - 1]) if k else 0
    d = np.angle(np.exp(1j * (hd - cam_yaw)))
    cam_yaw += d * (1 - np.exp(-dt / (2.2 if r < 2 else 6.0)))
    f = (r - 1) / (FAST_RATE - 1)
    back, up, side = 7.0 + 11 * f, 3.2 + 9 * f, 2.2 + 4 * f
    if ts < 3.5 + 3:     # pre-flight orbit around the parked drone
        a = cam_yaw + np.pi * 0.85 - ts * 0.12
        cp = p + np.array([np.cos(a) * 6.0, np.sin(a) * 6.0, 2.4 + ts * 0.15]); fpnt = p + [0, 0, 0.4]
    else:
        fw = np.array([np.cos(cam_yaw), np.sin(cam_yaw), 0]); lf = np.array([-fw[1], fw[0], 0])
        cp_c = p - 7.0 * fw + 2.2 * lf + np.array([0, 0, 3.2]); fp_c = p + 2.5 * fw + np.array([0, 0, -0.2])
        cp_o = p + np.array([-5.0, -11.0, 8.5]); fp_o = p + np.array([1.5, 2.0, -1.2])     # world-fixed overview
        cp = (1 - f) * cp_c + f * cp_o; fpnt = (1 - f) * fp_c + f * fp_o
    cams.append((cp, fpnt))
cams = np.array(cams)
# low-pass the camera trajectory itself (removes any residual jerk)
from scipy.ndimage import gaussian_filter1d
cams = gaussian_filter1d(cams, 4 if not FAST else 0.1, axis=0, mode="nearest")


def render3d(ts):
    i = idx(ts)
    p = LOG["pos"][i]; R = q2R(LOG["quat"][i]); v = LOG["vel"][i]; armed = bool(LOG["armed"][i])
    M = mat(R, p)
    for a in drone_actors:
        a.user_matrix = M
    for a, k in prop_actors:
        hub = ROTOR_POS[k]
        ang = (rng.uniform(0, 2 * np.pi) if armed else 0.4 * k)
        Mp = M @ mat(np.eye(3), hub) @ mat(Rz(ang), np.zeros(3)) @ mat(np.eye(3), -hub)
        a.user_matrix = Mp
        a.prop.opacity = 0.45 if armed else 1.0
    for a in disc_actors:
        a.user_matrix = M; a.SetVisibility(armed)
    hz = max(p[2], 0)
    shadow.user_matrix = mat(np.eye(3), [p[0] + 0.25 * hz, p[1] - 0.2 * hz, 0])
    shadow.prop.opacity = 0.35 * np.exp(-hz / 8)
    # camera footprint on the ground
    if ts > 3.5:
        Rwc, C = V.cam_pose(p + R @ CAM_POS, np.arctan2(R[1, 0], R[0, 0]))
        Hig = np.linalg.inv(V.H_ground_to_img(Rwc, C))
        cs = np.array([[0, 0, 1], [V.CAM_W, 0, 1], [V.CAM_W, V.CAM_H, 1], [0, V.CAM_H, 1], [0, 0, 1]], float)
        g_ = (Hig @ cs.T).T; g_ = g_[:, :2] / g_[:, 2:]
        fp_poly.points = np.column_stack([g_, np.full(5, 0.06)]); fp_actor.SetVisibility(True)
    else:
        fp_actor.SetVisibility(False)
    # spray droplets: stateless cone sampled along the fall trajectory
    vl = LOG["valve"][i]; P_ = []
    sp = np.hypot(v[0], v[1]); hd = np.array([v[0], v[1]]) / sp if sp > 0.3 else R[:2, 0] / np.linalg.norm(R[:2, 0])
    lat = np.array([-hd[1], hd[0]])
    for n in np.nonzero(vl)[0]:
        nw = p + R @ NOZZLE_POS[n]; h = max(nw[2], 0.1); tf = h / DROPLET_FALL_V
        npt = 900
        a = rng.uniform(0, tf, npt)
        fall = a * DROPLET_FALL_V
        spread = rng.normal(0, 1, npt) * SPRAY_FAN_K * fall * 0.9
        along = rng.normal(0, 1, npt) * 0.12 * fall / h
        xy = nw[:2] - np.outer(a, v[:2]) * 0.7 + np.outer(spread, lat) + np.outer(along, hd) + np.outer(a, LOG["wind"][i][:2]) * DRIFT_K
        P_.append(np.column_stack([xy, nw[2] - fall]))
    if P_:
        spray.copy_from(pv.PolyData(np.vstack(P_))); spray_actor.SetVisibility(True)
    else:
        spray_actor.SetVisibility(False)
    # trail
    tr = LOG["pos"][0:i + 1:3]
    if len(tr) > 2:
        trail.copy_from(pv.lines_from_points(tr))
    return pl


# ------------------------------------------------------------------ 2D panels
MAP_X0m, MAP_Y0m, MAP_Wm, MAP_Hm = -HEADLAND, -HEADLAND, FIELD_W + 2 * HEADLAND, FIELD_H + 2 * HEADLAND
PPM = 6.9
MW, MH = int(MAP_Wm * PPM), int(MAP_Hm * PPM)
u0 = int((MAP_X0m - TEX_X0) / TEX_RES); u1 = int((MAP_X0m + MAP_Wm - TEX_X0) / TEX_RES)
v0 = int((TEX_Y1 - (MAP_Y0m + MAP_Hm)) / TEX_RES); v1 = int((TEX_Y1 - MAP_Y0m) / TEX_RES)
map_base = cv2.resize(np.ascontiguousarray(tex[v0:v1, u0:u1]), (MW, MH), interpolation=cv2.INTER_AREA).astype(np.float32)
map_base = (map_base * 0.8).astype(np.uint8)
DGR = 0.1
dgrid = np.zeros((int(MAP_Hm / DGR), int(MAP_Wm / DGR)))
st_ptr = 0
# plant -> grid cells for the running "plants sprayed" counter
pc_i = ((crop[:, 1] - MAP_Y0m) / DGR).astype(int); pc_j = ((crop[:, 0] - MAP_X0m) / DGR).astype(int)
lanes_y = LOG["lanes_y"]


def w2m(x, y):
    return (x - MAP_X0m) * PPM, (MAP_Y0m + MAP_Hm - y) * PPM


def map_panel(ts):
    global st_ptr
    while st_ptr < len(STAMPS) and STAMPS[st_ptr, 0] <= ts:
        s_ = STAMPS[st_ptr]
        stamp(dgrid, MAP_X0m, MAP_Y0m, DGR, s_[1], s_[2], s_[3], s_[4], s_[5], s_[6], s_[7])
        st_ptr += 1
    lha = dgrid / (DGR * DGR / 1e4)
    img = map_base.copy().astype(np.float32)
    d = cv2.resize(np.flipud(lha).astype(np.float32), (MW, MH), interpolation=cv2.INTER_LINEAR)
    al = np.clip(d / RATE_LHA, 0, 1.25) / 1.25 * 0.72
    blue = np.array([40, 150, 255], np.float32)
    img = img * (1 - al[..., None]) + blue * al[..., None]
    img = img.astype(np.uint8)
    # planned lanes, field boundary, home
    x0, y0 = w2m(0, FIELD_H); x1, y1 = w2m(FIELD_W, 0)
    cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (255, 255, 255), 1, cv2.LINE_AA)
    pts = np.array([w2m(*q[:2]) for q in LOG["path"][::20]], np.int32)
    cv2.polylines(img, [pts], False, (200, 200, 200), 1, cv2.LINE_AA)
    i = idx(ts)
    tr = np.array([w2m(*q[:2]) for q in LOG["pos"][:i + 1:6]], np.int32)
    if len(tr) > 1:
        cv2.polylines(img, [tr], False, (255, 140, 40), 2, cv2.LINE_AA)
    hx, hy = w2m(*HOME); cv2.putText(img, "H", (int(hx) - 6, int(hy) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 60), 2, cv2.LINE_AA)
    p = LOG["pos"][i]; R = q2R(LOG["quat"][i]); yaw = np.arctan2(R[1, 0], R[0, 0])
    # camera footprint
    if ts > 3.5:
        Rwc, C = V.cam_pose(p + R @ CAM_POS, yaw)
        Hig = np.linalg.inv(V.H_ground_to_img(Rwc, C))
        cs = np.array([[0, 0, 1], [V.CAM_W, 0, 1], [V.CAM_W, V.CAM_H, 1], [0, V.CAM_H, 1]], float)
        g_ = (Hig @ cs.T).T; g_ = g_[:, :2] / g_[:, 2:]
        cv2.polylines(img, [np.array([w2m(*q) for q in g_], np.int32)], True, (255, 215, 50), 1, cv2.LINE_AA)
    cx, cy = w2m(p[0], p[1])
    tri = np.array([[14, 0], [-9, 8], [-5, 0], [-9, -8]], float)
    c, s = np.cos(yaw), np.sin(yaw)
    tri = np.array([[cx + q[0] * c - q[1] * s, cy - (q[0] * s + q[1] * c)] for q in tri], np.int32)
    cv2.fillPoly(img, [tri], (255, 255, 255), cv2.LINE_AA); cv2.polylines(img, [tri], True, (20, 20, 20), 1, cv2.LINE_AA)
    pd = lha[np.clip(pc_i, 0, lha.shape[0] - 1), np.clip(pc_j, 0, lha.shape[1] - 1)]
    return img, float((pd >= 0.5 * RATE_LHA).mean() * 100)


def camera_panel(ts):
    i = idx(ts)
    p = LOG["pos"][i]; R = q2R(LOG["quat"][i]); yaw = np.arctan2(R[1, 0], R[0, 0])
    Rwc, C = V.cam_pose(p + R @ CAM_POS, yaw)
    img = V.render(tex, Rwc, C, rng)
    if ts < 3.5:
        img = (img * 0.25).astype(np.uint8)
        cv2.putText(img, "CAMERA STANDBY", (210, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2, cv2.LINE_AA)
        return img, 0, 0
    Hgi = V.H_ground_to_img(Rwc, C)
    mask, dets, thr = V.detect(img, Hgi)
    vis = img.copy()
    m = mask > 0
    vis[m] = (vis[m] * 0.55 + np.array([20, 230, 60]) * 0.45).astype(np.uint8)
    nc = nw = 0
    for (x, y, w, h, c, a) in dets:
        if c == "crop":
            cv2.rectangle(vis, (x, y), (x + w, y + h), (250, 250, 60), 1, cv2.LINE_AA); nc += 1
        elif c == "weed":
            cv2.rectangle(vis, (x - 2, y - 2), (x + w + 2, y + h + 2), (255, 70, 200), 1, cv2.LINE_AA); nw += 1
    return vis, nc, nw


def strip_chart(d, x, y, w, h, series, t_now, window, title, unit, lo, hi, col):
    d.rectangle([x, y, x + w, y + h], fill=(20, 24, 31), outline=EDGE)
    for gy in np.linspace(lo, hi, 3)[1:]:
        yy = y + h - (gy - lo) / (hi - lo) * h
        d.line([x, yy, x + w, yy], fill=(40, 46, 56)); d.text((x + w + 6, yy - 8), f"{gy:g}", font=F_NUMS, fill=DIM)
    m = (lt <= t_now) & (lt >= t_now - window)
    if m.sum() > 2:
        xs = x + (lt[m] - (t_now - window)) / window * w
        ys = y + h - (np.clip(series[m], lo, hi) - lo) / (hi - lo) * h
        d.line(list(zip(xs, ys)), fill=col, width=2)
    d.text((x + 8, y + 4), title, font=F_XS, fill=DIM)
    d.text((x + w - 110, y + 4), f"{series[idx(t_now)]:6.2f} {unit}", font=F_NUMS, fill=col)


def nozzle_raster(d, x, y, w, h, t_now, window):
    d.rectangle([x, y, x + w, y + h], fill=(20, 24, 31), outline=EDGE)
    m = (lt <= t_now) & (lt >= t_now - window)
    if m.sum() > 1:
        xs = x + (lt[m] - (t_now - window)) / window * w
        vl = LOG["valve"][m]
        for n in range(6):
            yy = y + 6 + n * (h - 10) / 6
            on = vl[:, n]
            for k in np.nonzero(on)[0][::1]:
                d.line([xs[k], yy, xs[k], yy + (h - 10) / 6 - 2], fill=(56, 189, 248))
    d.text((x + 8, y - 20), "Nozzle valves 1-6 (vision-gated)", font=F_XS, fill=DIM)


def compose(ts, frame3d, cam, ncrop, nweed, mapimg, cov, speed_label):
    i = idx(ts)
    canvas = Image.new("RGB", (W, H), BG)
    canvas.paste(Image.fromarray(frame3d), (0, 60))
    canvas.paste(Image.fromarray(cam), (1280, 60))
    mp = Image.new("RGB", (640, 360), PANEL); mp.paste(Image.fromarray(mapimg), ((640 - MW) // 2, (360 - MH) // 2))
    canvas.paste(mp, (1280, 420))
    d = ImageDraw.Draw(canvas, "RGBA")
    # top bar
    d.rectangle([0, 0, W, 60], fill=(12, 15, 20))
    d.text((24, 12), "Autonomous Agricultural Hexacopter  |  Pesticide Spraying Mission", font=F_TITLE, fill=TXT)
    phn = int(LOG["phase"][i]); lane = int(LOG["lane"][i])
    lab = PHASES[phn] + (f"  {lane + 1}/{len(lanes_y)}" if phn in (PH["SPRAYING LANE"],) else "")
    tw = d.textlength(lab, font=F_H)
    bx = 1050
    d.rounded_rectangle([bx, 13, bx + tw + 36, 47], 8, fill=PH_COL[phn] + (50,), outline=PH_COL[phn])
    d.ellipse([bx + 10, 25, bx + 20, 35], fill=PH_COL[phn]); d.text((bx + 26, 17), lab, font=F_H, fill=TXT)
    mm, ss = divmod(ts, 60)
    d.text((1620, 16), f"T+ {int(mm):02d}:{ss:04.1f}", font=F_NUM, fill=TXT)
    d.text((1790, 16), speed_label, font=F_NUM, fill=WARN if speed_label != "1x" else DIM)
    # panel captions
    def cap(x, y, t1, t2=""):
        tw_ = d.textlength(t1, font=F_S) + (d.textlength(t2, font=F_XS) + 12 if t2 else 0)
        d.rectangle([x, y, x + tw_ + 20, y + 26], fill=(0, 0, 0, 150)); d.text((x + 10, y + 3), t1, font=F_S, fill=TXT)
        if t2:
            d.text((x + 22 + d.textlength(t1, font=F_S), y + 5), t2, font=F_XS, fill=DIM)
    cap(0, 60, "3D CHASE VIEW", "6-DOF rigid-body dynamics, CAD mass properties")
    cap(1280, 60, "ONBOARD CAMERA", "gimbal-stabilised, ExG + Otsu crop segmentation")
    d.rectangle([1280, 394, 1920, 420], fill=(0, 0, 0, 150))
    d.text((1290, 397), f"crops detected {ncrop:3d}     weeds rejected {nweed:2d}", font=F_XS, fill=(250, 250, 120))
    d.rectangle([1700, 403, 1712, 413], outline=(250, 250, 60)); d.text((1718, 397), "crop", font=F_XS, fill=DIM)
    d.rectangle([1770, 403, 1782, 413], outline=(255, 70, 200)); d.text((1788, 397), "weed (rejected)", font=F_XS, fill=DIM)
    cap(1280, 420, "COVERAGE MAP", "deposition (blue) | planned path | flown track")
    d.line([1280, 60, 1280, 780], fill=EDGE, width=2); d.line([1280, 420, 1920, 420], fill=EDGE, width=2)
    d.line([0, 780, W, 780], fill=EDGE, width=2)
    # ---------------- bottom strip
    y0 = 790
    # spray system
    d.text((24, y0 + 4), "SPRAY SYSTEM", font=F_H, fill=ACC)
    vl = LOG["valve"][i]
    bxs = 40; byb = y0 + 80
    d.line([bxs, byb, bxs + 420, byb], fill=(90, 98, 110), width=6)
    for n, ny in enumerate(NOZZLE_POS[:, 1]):
        xx = bxs + 210 - ny / 0.5 * 200
        on = bool(vl[n])
        d.ellipse([xx - 13, byb - 13, xx + 13, byb + 13], fill=(56, 189, 248) if on else (50, 56, 66), outline=(200, 210, 220))
        d.text((xx - 5, byb - 10), str(n + 1), font=F_XS, fill=(10, 10, 10) if on else DIM)
        if on:
            d.polygon([(xx - 4, byb + 14), (xx + 4, byb + 14), (xx + 22, byb + 52), (xx - 22, byb + 52)], fill=(56, 189, 248, 70))
    d.text((bxs, y0 + 40), "boom (left)", font=F_XS, fill=DIM); d.text((bxs + 340, y0 + 40), "(right)", font=F_XS, fill=DIM)
    Lq = LOG["liquid"][i]
    d.text((40, y0 + 150), "flow", font=F_XS, fill=DIM); d.text((40, y0 + 168), f"{LOG['flow'][i]:4.2f}", font=F_NUMB, fill=TXT)
    d.text((140, y0 + 182), "L/min", font=F_XS, fill=DIM)
    d.text((230, y0 + 150), "target rate", font=F_XS, fill=DIM); d.text((230, y0 + 168), f"{RATE_LHA:.0f}", font=F_NUMB, fill=TXT)
    d.text((290, y0 + 182), "L/ha", font=F_XS, fill=DIM)
    d.text((40, y0 + 222), f"tank  {Lq:5.2f} / {TANK_L0:.0f} L", font=F_NUMS, fill=TXT)
    d.rectangle([40, y0 + 244, 460, y0 + 262], outline=EDGE, fill=(20, 24, 31))
    d.rectangle([42, y0 + 246, 42 + 416 * Lq / TANK_L0, y0 + 260], fill=(56, 189, 248))
    d.text((360, y0 + 222), f"used {TANK_L0 - Lq:4.2f} L", font=F_NUMS, fill=DIM)
    # charts
    cx0 = 520; win = 40.0 if speed_label == "1x" else 120.0
    d.text((cx0, y0 + 4), "TELEMETRY", font=F_H, fill=ACC)
    alt = LOG["pos"][:, 2]; spd = np.hypot(LOG["vel"][:, 0], LOG["vel"][:, 1])
    strip_chart(d, cx0, y0 + 34, 640, 66, alt, ts, win, "altitude", "m", 0, 6, (56, 189, 248))
    strip_chart(d, cx0, y0 + 108, 640, 66, spd, ts, win, "ground speed", "m/s", 0, 7, (74, 222, 128))
    nozzle_raster(d, cx0, y0 + 202, 640, 66, ts, win)
    # flight data
    fx = 1250
    d.text((fx, y0 + 4), "FLIGHT DATA", font=F_H, fill=ACC)
    roll, pitch, yawd = euler(LOG["quat"][i])
    p = LOG["pos"][i]; w = LOG["wind"][i]
    rows = [("position E/N", f"{p[0]:6.2f} / {p[1]:6.2f} m"), ("altitude", f"{p[2]:5.2f} m"), ("ground speed", f"{spd[i]:5.2f} m/s"),
            ("heading", f"{(90 - yawd) % 360:5.1f} deg"), ("roll / pitch", f"{roll:5.1f} / {pitch:5.1f} deg"),
            ("lane x-track", f"{LOG['xtrack'][i] * 100:5.1f} cm"), ("power", f"{LOG['power'][i] / 1000:5.2f} kW"),
            ("energy", f"{LOG['energy'][i]:6.1f} Wh"), ("wind", f"{np.hypot(w[0], w[1]):4.1f} m/s"),
            ("mass", f"{M_DRY + Lq:5.2f} kg")]
    for k, (a, b) in enumerate(rows):
        col_x = fx + (k // 5) * 330; yy = y0 + 36 + (k % 5) * 24
        d.text((col_x, yy), a, font=F_XS, fill=DIM); d.text((col_x + 118, yy - 1), b, font=F_NUMS, fill=TXT)
    # rotor rpm bars
    rpm = LOG["omega"][i] * 60 / (2 * np.pi)
    d.text((fx, y0 + 160), "rotor rpm", font=F_XS, fill=DIM)
    for n in range(6):
        bx0 = fx + 90 + n * 58; h_ = rpm[n] / RPM_MAX * 52
        d.rectangle([bx0, y0 + 212 - 52, bx0 + 40, y0 + 212], outline=EDGE, fill=(20, 24, 31))
        d.rectangle([bx0, y0 + 212 - h_, bx0 + 40, y0 + 212], fill=(251, 146, 60) if n % 2 == 0 else (250, 204, 21))
        d.text((bx0 + 4, y0 + 214), f"{rpm[n]:4.0f}", font=F_NUMS, fill=DIM)
    # progress
    lanes_done = 0
    if phn >= PH["FIELD COMPLETE - SPRAYER OFF"]:
        lanes_done = len(lanes_y)
    elif lane >= 0:
        lanes_done = lane + (1 if phn == PH["HEADLAND TURN"] else 0)
    d.text((fx, y0 + 244), f"lanes {lanes_done:2d}/{len(lanes_y)}", font=F_NUMS, fill=TXT)
    d.text((fx + 140, y0 + 244), f"crop plants sprayed {cov:5.1f} %", font=F_NUMS, fill=TXT)
    d.rectangle([fx + 430, y0 + 246, fx + 650, y0 + 260], outline=EDGE, fill=(20, 24, 31))
    d.rectangle([fx + 432, y0 + 248, fx + 432 + 216 * cov / 100, y0 + 258], fill=OK)
    return canvas


def title_card(base, k, n):
    im = Image.fromarray(base).convert("RGB")
    ov = Image.new("RGBA", im.size, (8, 12, 18, 205)); im = Image.alpha_composite(im.convert("RGBA"), ov)
    d = ImageDraw.Draw(im)
    d.text((120, 300), "Autonomous Agricultural Spraying Drone", font=F_BIG, fill=TXT)
    d.text((122, 380), "Full-mission simulation  |  hexacopter, 15 L tank, 6-nozzle boom", font=F_MID, fill=ACC)
    lines = ["6-DOF rigid-body flight dynamics with mass, CoG and inertia from the CAD assembly (27.0 kg take-off)",
             "Cascaded position / geometric attitude control, 6-rotor allocation, motor lag, wind gusts, ground effect",
             "Onboard camera simulated from the field; crops segmented with Excess-Green + Otsu, weeds rejected by size",
             f"Boustrophedon coverage: {len(lanes_y)} lanes at {LOG['spacing']:.2f} m spacing chosen for spray-pattern CV <= 10 %",
             "Vision-gated nozzles with valve latency, droplet drift and ground-speed flow control; return-to-home and landing"]
    for j, s in enumerate(lines):
        d.text((124, 470 + j * 40), "•  " + s, font=F_MID if False else F_H, fill=(200, 210, 222))
    return np.array(im.convert("RGB"))


def end_card(base):
    im = Image.fromarray(base).convert("RGBA")
    im = Image.alpha_composite(im, Image.new("RGBA", im.size, (8, 12, 18, 215)))
    d = ImageDraw.Draw(im)
    d.text((120, 120), "MISSION COMPLETE", font=F_BIG, fill=OK)
    d.text((122, 200), "Field covered, sprayer off, returned home and landed autonomously", font=F_MID, fill=TXT)
    R_ = RES
    items = [("Field", f"{FIELD_W:.0f} x {FIELD_H:.0f} m  ({FIELD_W * FIELD_H / 1e4:.2f} ha), {R_['crop_plants']} crop plants"),
             ("Mission", f"{R_['mission_time_s'] / 60:.1f} min, {R_['path_length_m'] / 1000:.2f} km path, {R_['n_lanes']} lanes at {R_['lane_spacing_m']:.2f} m"),
             ("Lane tracking", f"cross-track error {R_['xtrack_rms_cm']:.1f} cm RMS (max {R_['xtrack_max_cm']:.0f} cm) at 4 m/s, 2.6 m altitude"),
             ("Dose on crops", f"median {R_['dose_median_L_ha']:.1f} L/ha (target {R_['target_rate_L_ha']:.0f}), {R_['plants_ge_80pct']:.1f} % of plants >= 80 % of target"),
             ("Spot spraying", f"{R_['liquid_used_L']:.2f} L used vs {R_['blanket_volume_L']:.2f} L blanket ({R_['saving_pct']:.1f} % saved); {R_['on_fallow_pct'] + R_['on_bare_patches_pct']:.1f} % landed on bare soil"),
             ("Landing", f"{R_['landing_error_cm']:.1f} cm from the pad centre; energy used {R_['energy_Wh']:.0f} Wh")]
    for j, (a, b) in enumerate(items):
        d.text((124, 300 + j * 62), a, font=F_H, fill=ACC); d.text((360, 298 + j * 62), b, font=F_MID, fill=TXT)
    d.text((124, 720), "Simulated with Python: NumPy/Numba dynamics, OpenCV vision, PyVista rendering. Drone geometry and mass properties from the CAD assembly.",
           font=F_S, fill=DIM)
    return np.array(im.convert("RGB"))


# ------------------------------------------------------------------ main loop
out_path = f"{OUT}/agri_drone_mission{'_preview' if FAST else ''}.mp4"
writer = imageio_ffmpeg.write_frames(out_path, (W, H), fps=FPS, codec="libx264", quality=None, macro_block_size=1,
                                     output_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"])
writer.send(None)
t0 = time.time(); first = last = None
for k, ts in enumerate(sim_times):
    render3d(ts)
    pl.camera.position = tuple(cams[k][0]); pl.camera.focal_point = tuple(cams[k][1]); pl.camera.up = (0, 0, 1)
    pl.camera.view_angle = 50
    pl.camera.clipping_range = (0.3, 600)
    pl.render()
    f3 = pl.screenshot(return_img=True)
    cam, nc, nw = camera_panel(ts)
    mimg, cov = map_panel(ts)
    r = rate(ts)
    canvas = np.array(compose(ts, f3, cam, nc, nw, mimg, cov, "1x" if r < 1.05 else f"{r:.0f}x"))
    if first is None:
        first = canvas
        for j in range(INTRO):
            writer.send(np.ascontiguousarray(title_card(canvas, j, INTRO)))
    writer.send(np.ascontiguousarray(canvas)); last = canvas
    if k % 50 == 0:
        el = time.time() - t0
        import resource; rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
        print(f"frame {k}/{len(sim_times)}  t={ts:6.1f}s  {el:6.1f}s elapsed, eta {el / (k + 1) * (len(sim_times) - k):5.0f}s  maxrss {rss:.2f} GB", flush=True)
    if FAST:
        Image.fromarray(canvas).save(f"{OUT}/_preview_{k}.png")
ec = end_card(last)
for j in range(OUTRO):
    writer.send(np.ascontiguousarray(ec))
writer.close()
Image.fromarray(ec).save(f"{OUT}/_endcard.png")
Image.fromarray(title_card(first, 0, 1)).save(f"{OUT}/_titlecard.png")
print("wrote", out_path, f"{time.time() - t0:.0f}s")
