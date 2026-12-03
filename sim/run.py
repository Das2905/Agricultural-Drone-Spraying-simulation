"""Closed-loop mission simulation: dynamics + control + estimation + vision + sprayer + mission logic.

Writes out/log.npz (30 Hz telemetry), out/stamps.npy (spray deposition events), out/result.json.
"""
import json, time
import numpy as np
from params import *
from core import step_inner, q2R, stamp
from planner import build_mission, PHASES, PH
import vision as V

rng = np.random.default_rng(SEED)
tex = np.load(f"{OUT}/field_tex.npy")
plants = np.load(f"{OUT}/field_plants.npz")["plants"]


# ------------------------------------------------------------------ mass properties (liquid as rigid box in the tank)
def mass_props(L):
    bb = TANK_BB; ax, ay = bb[1] - bb[0] - 0.006, bb[3] - bb[2] - 0.006
    m_l = L * RHO_LIQ; h = L / 1000 / (ax * ay)
    c_l = np.array([(bb[0] + bb[1]) / 2, (bb[2] + bb[3]) / 2, bb[4] + 0.003 + h / 2])
    m = M_DRY + m_l
    cg = (M_DRY * CG_DRY + m_l * c_l) / m

    def par(mm, c):
        d = c - cg
        return mm * (d @ d * np.eye(3) - np.outer(d, d))
    Jl = m_l / 12 * np.diag([ay ** 2 + h ** 2, ax ** 2 + h ** 2, ax ** 2 + ay ** 2])
    J = J_DRY + par(M_DRY, CG_DRY) + Jl + par(m_l, c_l)
    return m, cg, J


def vehicle_arrays(L):
    m, cg, J = mass_props(L)
    rp = ROTOR_POS - cg
    P = np.concatenate([[m], J.ravel(), np.linalg.inv(J).ravel(), [K_T, K_Q, TAU_MOTOR], CD_BODY,
                        [C_ROT_DRAG, PROP_R, 40000.0, 1500.0, 0.6, float(np.mean(rp[:, 2]))], SPIN])
    B = np.vstack([np.ones(6), rp[:, 1], -rp[:, 0], -SPIN * K_Q / K_T])
    Binv = np.linalg.pinv(B)
    Bn = np.linalg.pinv(B[:3]); Binv_ny = np.hstack([Bn, np.zeros((6, 1))])
    return m, cg, P, rp, SKID_PTS - cg, Binv, Binv_ny


def rot_small(a):
    ax, ay, az = a
    Rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


class KF:
    """Per-axis constant-velocity Kalman filter driven by the IMU acceleration."""
    def __init__(self, p, q_acc=IMU_ACC_SIGMA):
        self.x = np.array([p, 0.0]); self.P = np.eye(2) * 0.01; self.q = q_acc

    def predict(self, a, dt):
        F = np.array([[1, dt], [0, 1]]); Bm = np.array([0.5 * dt * dt, dt])
        self.x = F @ self.x + Bm * a
        self.P = F @ self.P @ F.T + np.outer(Bm, Bm) * self.q ** 2

    def update(self, z, r):
        S = self.P[0, 0] + r * r; Kg = self.P[:, 0] / S
        self.x = self.x + Kg * (z - self.x[0]); self.P = self.P - np.outer(Kg, self.P[0])


# ------------------------------------------------------------------ initial state
L = TANK_L0
m, cg, P, rp, cp, Binv, Binv_ny = vehicle_arrays(L)
z0 = -SKID_PTS[0, 2]                                   # body origin height when resting on the skids
ref, info = build_mission([HOME[0], HOME[1], z0])
yaw0 = ref["yaw"][0]
q0 = np.array([np.cos(yaw0 / 2), 0, 0, np.sin(yaw0 / 2)])
x = np.zeros(19)
x[0:3] = [HOME[0], HOME[1], z0 + cg[2] - 0.0016]; x[6:10] = q0
x[0:2] += (q2R(q0) @ cg)[:2]
kf = [KF(x[0]), KF(x[1]), KF(x[2])]

gains = np.array([36, 36, 16, 10.5, 10.5, 7, 2.0, 2.0, 1.0], float)
Kp = np.array([2.0, 2.0, 3.5]); Kd = np.array([2.8, 2.8, 3.8]); Ki = np.array([0.35, 0.35, 0.8])
integ = np.zeros(3); eint = np.zeros(3)
wind_g = np.zeros(3)
att_err = np.zeros(3)
cmap = V.CropMap()
dep = np.zeros((int((FIELD_H + 2 * HEADLAND) / DEP_RES), int((FIELD_W + 2 * HEADLAND) / DEP_RES)), np.float64)
DEP_X0, DEP_Y0 = -HEADLAND, -HEADLAND

q_noz = RATE_LHA / 1e4 * info["spacing"] / len(NOZZLE_POS)       # L per metre travelled, per nozzle
valve_cmd = np.zeros(6, bool); valve = np.zeros(6, bool); valve_t = np.zeros(6)
stamps = []
LOG = {k: [] for k in ["t", "pos", "quat", "vel", "ref", "omega", "valve", "valve_cmd", "phase", "lane", "liquid", "flow",
                       "power", "energy", "xtrack", "wind", "ncrop", "nweed", "thr", "agl", "tau", "est", "armed"]}

DT_C = DT * CTRL_DIV
t = 0.0; tau = 0.0; energy = 0.0; armed = False; phase = PH["PRE-FLIGHT CHECK"]; lane = -1
t_arm, t_go = 2.0, 3.5
touchdown_t = None; end_t = None; T_hold = None
next_log = 0.0; next_vis = 0.0; next_gnss = 0.0
x_prev_v = x[3:6].copy(); acc_true = np.zeros(3)
ncrop = nweed = 0; thr = 0
tick = 0
t_wall = time.time()
T_ref_end = ref["t"][-1]

while True:
    # ---------------- environment
    wind_g += (-wind_g / WIND_GUST_TAU) * DT_C + WIND_GUST_SIGMA * np.sqrt(2 * DT_C / WIND_GUST_TAU) * rng.standard_normal(3) * np.array([1, 1, 0.3])
    wind = WIND_MEAN + wind_g
    # z wind (and gusts) fade in the ground boundary layer
    wind = wind * min(1.0, max(0.2, (x[2] + 0.5) / 3.0))
    att_err += (-att_err * 0.5 * DT_C) + ATT_SIGMA * 0.3 * np.sqrt(DT_C) * rng.standard_normal(3)
    R_err = rot_small(att_err * np.array([1, 1, 2]))

    # ---------------- estimation (IMU predict at 100 Hz, GNSS 10 Hz, radar altimeter 100 Hz)
    a_meas = acc_true + rng.normal(0, IMU_ACC_SIGMA, 3)
    for k in range(3):
        kf[k].predict(a_meas[k], DT_C)
    if t >= next_gnss:
        next_gnss += 1 / GNSS_RATE
        for k in range(2):
            kf[k].update(x[k] + rng.normal(0, GNSS_SIGMA), GNSS_SIGMA)
    kf[2].update(x[2] + rng.normal(0, BARO_SIGMA), BARO_SIGMA)
    p_est = np.array([k.x[0] for k in kf]); v_est = np.array([k.x[1] for k in kf])

    R = q2R(x[6:10])
    yaw_true = np.arctan2(R[1, 0], R[0, 0])
    origin_est = p_est - R @ cg

    # ---------------- mission logic / reference
    if t < t_arm:
        phase = PH["PRE-FLIGHT CHECK"]; armed = False
    elif t < t_go:
        phase = PH["ARMING"]; armed = True
    if t >= t_go and touchdown_t is None:
        i = min(int(tau / 0.01), len(ref["t"]) - 1)
        pr, vr, ar, yr = ref["p"][i], ref["v"][i], ref["a"][i], ref["yaw"][i]
        phase = int(ref["phase"][i]); lane = int(ref["lane"][i])
        e = pr - origin_est
        rate = 1.0 if np.linalg.norm(e) < 0.6 else max(0.25, 1.0 - (np.linalg.norm(e) - 0.6))
        tau = min(tau + rate * DT_C, T_ref_end)
        vr = vr * rate; ar = ar * rate
        # touchdown: skids loaded and descending stopped during the landing phase
        if phase == PH["LANDING"] and fn > 0.35 * m * g and abs(x[5]) < 0.15:
            touchdown_t = t; T_hold = Tcmd
    else:
        i = min(int(tau / 0.01), len(ref["t"]) - 1)
        pr, vr, ar, yr = ref["p"][i], np.zeros(3), np.zeros(3), ref["yaw"][i]

    # ---------------- position controller (100 Hz)
    on_ground = (t < t_go) or (x[2] - cg[2] < z0 + 0.02 and phase in (PH["TAKE-OFF"], PH["LANDING"]))
    e_p = pr - origin_est; e_v = vr - v_est
    if not on_ground:
        integ = np.clip(integ + e_p * DT_C, -1.5, 1.5)
    vref_h = vr.copy()
    drag_ff = (0.5 * RHO_AIR * CD_BODY * np.linalg.norm(vref_h) * vref_h + 6 * C_ROT_DRAG * vref_h * np.array([1, 1, 0])) / m
    a_cmd = ar + Kp * e_p + Kd * e_v + Ki * integ + drag_ff
    ah = np.hypot(a_cmd[0], a_cmd[1]); amax = g * np.tan(np.deg2rad(28))
    if ah > amax:
        a_cmd[:2] *= amax / ah
    a_cmd[2] = np.clip(a_cmd[2], -4.0, 5.0)
    F = m * (a_cmd + np.array([0, 0, g]))
    zb = F / np.linalg.norm(F)
    xc = np.array([np.cos(yr), np.sin(yr), 0.0])
    yb = np.cross(zb, xc); yb /= np.linalg.norm(yb); xb = np.cross(yb, zb)
    Rd = np.column_stack([xb, yb, zb])
    Tcmd = float(F @ R[:, 2])
    if t < t_go:
        Tcmd = 0.0
    if touchdown_t is not None:                       # spool down after touchdown, then disarm
        k = max(0.0, 1.0 - (t - touchdown_t) / 1.2)
        Tcmd = T_hold * k
        Rd = np.array([[np.cos(yaw_true), -np.sin(yaw_true), 0], [np.sin(yaw_true), np.cos(yaw_true), 0], [0, 0, 1.0]])
        phase = PH["LANDING"]
        if k == 0.0:
            armed = False; phase = PH["LANDED - DISARMED"]
            if end_t is None:
                end_t = t + 3.0

    # ---------------- vision (10 Hz): render the camera, detect crops, update the crop map
    if t >= next_vis and t >= t_go:
        next_vis += 1 / VISION_RATE
        p_cam = (x[0:3] - R @ cg) + R @ CAM_POS
        Rwc, C = V.cam_pose(p_cam, yaw_true, roll_err=att_err[0], pitch_err=att_err[1])
        img = V.render(tex, Rwc, C, rng)
        yaw_est = yaw_true + att_err[2] * 2
        Rwc_e, C_e = V.cam_pose(origin_est + R @ CAM_POS, yaw_est)
        Hgi = V.H_ground_to_img(Rwc_e, C_e)
        mask, dets, thr = V.detect(img, Hgi)
        ncrop = sum(1 for d in dets if d[4] == "crop"); nweed = sum(1 for d in dets if d[4] == "weed")
        if p_cam[2] > 1.0:
            cmap.update(mask, Hgi)

    # ---------------- sprayer (50 Hz)
    if tick % (SPRAY_DIV // CTRL_DIV) == 0:
        dts = DT * SPRAY_DIV
        vxy = x[3:5]; sp = np.hypot(*vxy)
        hd = vxy / sp if sp > 0.3 else np.array([np.cos(yaw_true), np.sin(yaw_true)])
        org = x[0:3] - R @ cg
        lane_active = touchdown_t is None and t >= t_go and bool(ref["spray"][min(int(tau / 0.01), len(ref["t"]) - 1)]) and L > 0.05
        for n_ in range(6):
            nw = org + R @ NOZZLE_POS[n_]
            h_n = max(nw[2], 0.05); t_fall = h_n / DROPLET_FALL_V
            drift = WIND_MEAN[:2] * DRIFT_K * t_fall
            p_imp = nw[:2] + vxy * (VALVE_OPEN_DELAY + 0.3 * t_fall) + drift
            want = False
            if lane_active and -0.1 <= p_imp[0] <= FIELD_W + 0.1 and -0.1 <= p_imp[1] <= FIELD_H + 0.1:
                frac, seen = cmap.query(p_imp[0], p_imp[1], hd[0], hd[1], 0.35, 0.45)
                want = frac > 0.01 or seen < 0.5               # fail-safe: spray where the camera has not looked
            if want != valve_cmd[n_]:
                valve_cmd[n_] = want; valve_t[n_] = t + (VALVE_OPEN_DELAY if want else VALVE_CLOSE_DELAY)
            if valve[n_] != valve_cmd[n_] and t >= valve_t[n_]:
                valve[n_] = valve_cmd[n_]
            if valve[n_]:
                amount = q_noz * max(sp, 0.5) * dts
                amount = min(amount, L / 6)
                L -= amount
                c_imp = nw[:2] + vxy * 0.3 * t_fall + wind[:2] * DRIFT_K * t_fall
                sa = np.hypot(SPRAY_ALONG_SIGMA, sp * dts / np.sqrt(12)); sc = SPRAY_FAN_K * h_n
                stamp(dep, DEP_X0, DEP_Y0, DEP_RES, c_imp[0], c_imp[1], hd[0], hd[1], sa, sc, amount)
                stamps.append((t, c_imp[0], c_imp[1], hd[0], hd[1], sa, sc, amount, n_))
        if tick % 100 == 0:   # liquid mass changes slowly: refresh mass properties every second
            m, cg, P, rp, cp, Binv, Binv_ny = vehicle_arrays(L)

    # ---------------- physics + attitude loop (400 Hz x CTRL_DIV)
    v_before = x[3:6].copy()
    x, ff, eint = step_inner(x, Rd, Tcmd, CTRL_DIV, DT, P, rp, cp, wind, Binv, Binv_ny, gains, armed,
                             0.04 * T_MAX if armed else 0.0, eint, T_MAX, R_err)
    acc_true = (x[3:6] - v_before) / DT_C
    fn = ff[0]; thrusts = ff[1:]
    A_disc = np.pi * PROP_R ** 2
    pw = float(np.sum(thrusts * np.sqrt(thrusts / (2 * RHO_AIR * A_disc))) / FM) + (150.0 if armed else 20.0)
    energy += pw * DT_C / 3600
    t += DT_C; tick += 1

    # ---------------- log (30 Hz)
    if t >= next_log:
        next_log += 1 / LOG_RATE
        org = x[0:3] - q2R(x[6:10]) @ cg
        xt = 0.0
        if phase == PH["SPRAYING LANE"] and lane >= 0:
            xt = org[1] - info["lanes_y"][lane]
        sp = np.hypot(x[3], x[4])
        flow = q_noz * max(sp, 0.5) * valve.sum() * 60
        for k_, v_ in (("t", t), ("pos", org), ("quat", x[6:10].copy()), ("vel", x[3:6].copy()), ("ref", pr.copy()),
                       ("omega", x[13:19].copy()), ("valve", valve.copy()), ("valve_cmd", valve_cmd.copy()), ("phase", phase),
                       ("lane", lane), ("liquid", L), ("flow", flow), ("power", pw), ("energy", energy), ("xtrack", xt),
                       ("wind", wind.copy()), ("ncrop", ncrop), ("nweed", nweed), ("thr", thr), ("agl", org[2] - z0),
                       ("tau", tau), ("est", origin_est.copy()), ("armed", armed)):
            LOG[k_].append(v_)
    if end_t is not None and t >= end_t:
        break
    if t > 900:
        print("timeout"); break
    if tick % 3000 == 0:
        print(f"t={t:6.1f}s phase={PHASES[phase]:28s} lane={lane:2d} pos=({x[0]:6.1f},{x[1]:6.1f},{x[2]:5.2f}) L={L:5.2f} wall={time.time() - t_wall:5.1f}s", flush=True)

print(f"sim done: t={t:.1f}s, wall {time.time() - t_wall:.1f}s")
np.savez_compressed(f"{OUT}/log.npz", **{k: np.array(v) for k, v in LOG.items()},
                    path=info["path"], lanes_y=info["lanes_y"], spacing=info["spacing"])
np.save(f"{OUT}/stamps.npy", np.array(stamps))
np.save(f"{OUT}/deposition.npy", dep)
np.save(f"{OUT}/cropmap.npy", cmap.crop)

# ------------------------------------------------------------------ evaluation
cell_ha = DEP_RES ** 2 / 1e4
crop = plants[plants[:, 5] == 0]
dose = []
for xx, yy, r in crop[:, :3]:
    i0, i1 = int((yy - r - DEP_Y0) / DEP_RES), int((yy + r - DEP_Y0) / DEP_RES) + 1
    j0, j1 = int((xx - r - DEP_X0) / DEP_RES), int((xx + r - DEP_X0) / DEP_RES) + 1
    dose.append(dep[i0:i1, j0:j1].mean() / cell_ha)
dose = np.array(dose)
np.save(f"{OUT}/plant_dose.npy", dose)
# where did the liquid land?
Yc = DEP_Y0 + (np.arange(dep.shape[0]) + 0.5) * DEP_RES; Xc = DEP_X0 + (np.arange(dep.shape[1]) + 0.5) * DEP_RES
XX, YY = np.meshgrid(Xc, Yc)
inside = (XX >= 0) & (XX <= FIELD_W) & (YY >= 0) & (YY <= FIELD_H)
fallow = inside & (XX >= FALLOW_X[0]) & (XX <= FALLOW_X[1])
bare = np.zeros_like(inside)
for (bx, by), br in BARE_PATCHES:
    bare |= inside & (np.hypot(XX - bx, YY - by) < br - 0.5)
tot = dep.sum()
lanes_ref = LOG["phase"]
lane_idx = [i for i, p_ in enumerate(LOG["phase"]) if p_ == PH["SPRAYING LANE"] and 0 <= LOG["pos"][i][0] <= FIELD_W]
xt = np.array([LOG["xtrack"][i] for i in lane_idx])
org_end = LOG["pos"][-1]
blanket = RATE_LHA * FIELD_W * FIELD_H / 1e4
res = dict(
    mission_time_s=round(t, 1), path_length_m=round(info["length"], 1), lane_spacing_m=round(info["spacing"], 3), n_lanes=info["n_lanes"],
    nozzle_height_m=round(info["h_noz"], 2), target_rate_L_ha=RATE_LHA,
    liquid_used_L=round(TANK_L0 - L, 3), blanket_volume_L=round(blanket, 3), saving_pct=round(100 * (1 - (TANK_L0 - L) / blanket), 1),
    crop_plants=int(len(dose)), dose_median_L_ha=round(float(np.median(dose)), 2), dose_cv_pct=round(float(dose.std() / dose.mean() * 100), 1),
    plants_ge_80pct=round(float((dose >= 0.8 * RATE_LHA).mean() * 100), 1), plants_lt_50pct=round(float((dose < 0.5 * RATE_LHA).mean() * 100), 2),
    on_fallow_pct=round(float(dep[fallow].sum() / tot * 100), 2), on_bare_patches_pct=round(float(dep[bare].sum() / tot * 100), 2),
    outside_field_pct=round(float(dep[~inside].sum() / tot * 100), 2),
    xtrack_rms_cm=round(float(np.sqrt(np.mean(xt ** 2)) * 100), 1), xtrack_max_cm=round(float(np.abs(xt).max() * 100), 1),
    landing_error_cm=round(float(np.hypot(org_end[0] - HOME[0], org_end[1] - HOME[1]) * 100), 1),
    energy_Wh=round(energy, 1), mass_takeoff_kg=round(M_DRY + TANK_L0, 2),
)
json.dump(res, open(f"{OUT}/result.json", "w"), indent=1)
print(json.dumps(res, indent=1))
