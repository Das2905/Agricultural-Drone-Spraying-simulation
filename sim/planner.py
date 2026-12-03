"""Coverage path planning (boustrophedon) + time-parameterised reference trajectory."""
import numpy as np
from params import *

PHASES = ["PRE-FLIGHT CHECK", "ARMING", "TAKE-OFF", "TRANSIT TO FIELD", "DESCEND TO SPRAY ALT", "SPRAYING LANE",
          "HEADLAND TURN", "FIELD COMPLETE - SPRAYER OFF", "RETURN TO HOME", "DESCENT", "LANDING", "LANDED - DISARMED"]
PH = {n: i for i, n in enumerate(PHASES)}


def single_pass_profile(h_noz, y):
    """Across-track deposition profile of one pass (all 6 nozzles), normalised per nozzle flow."""
    s = SPRAY_FAN_K * h_noz
    prof = np.zeros_like(y)
    for ny in NOZZLE_POS[:, 1]:
        prof += np.exp(-0.5 * ((y - ny) / s) ** 2) / (np.sqrt(2 * np.pi) * s)
    return prof / len(NOZZLE_POS)


def choose_spacing(h_noz):
    """Widest lane spacing whose overlapped pattern has CV <= 10 %, rounded so the field holds whole lanes."""
    y = np.linspace(-30, 30, 6001)
    res = []
    for s in np.arange(1.5, 6.01, 0.05):
        tot = np.zeros_like(y)
        for k in range(-12, 13):
            tot += single_pass_profile(h_noz, y - k * s)
        mid = np.abs(y) < 2 * s
        cv = tot[mid].std() / tot[mid].mean()
        res.append((s, cv))
    res = np.array(res)
    ok = res[res[:, 1] <= 0.10]
    s_max = ok[:, 0].max()
    edge = 0.25 * s_max                     # outer lanes pulled towards the boundary so edge rows get a full dose
    n = int(np.ceil((FIELD_H - 2 * edge) / s_max)) + 1
    spacing = (FIELD_H - 2 * edge) / (n - 1)
    return spacing, n, res, edge


def _line(a, b, ds=0.05):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(2, int(np.ceil(np.linalg.norm(b - a) / ds)) + 1)
    return a + (b - a) * np.linspace(0, 1, n)[:, None]


def _arc(c, r, a0, a1, z, ds=0.05):
    n = max(3, int(np.ceil(abs(a1 - a0) * r / ds)) + 1)
    a = np.linspace(a0, a1, n)
    return np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(n, z)])


def build_mission(start_xyz):
    h_noz = ALT_SPRAY + NOZZLE_POS[0, 2]
    spacing, n_lanes, cv_curve, edge = choose_spacing(h_noz)
    ys = edge + spacing * np.arange(n_lanes)
    xa, xb = -RUN_IN, FIELD_W + RUN_IN
    segs = []   # (points, vmax, phase, lane, spray_enable, stop_at_end)
    p0 = np.array(start_xyz, float)
    top = np.array([p0[0], p0[1], ALT_TRANSIT])
    segs.append((_line(p0, top), V_CLIMB, PH["TAKE-OFF"], -1, False, True))
    lane0 = np.array([xa, ys[0], ALT_TRANSIT])
    segs.append((_line(top, lane0), V_TRANSIT, PH["TRANSIT TO FIELD"], -1, False, True))
    segs.append((_line(lane0, [xa, ys[0], ALT_SPRAY]), V_DESC, PH["DESCEND TO SPRAY ALT"], -1, False, True))
    for k, y in enumerate(ys):
        fwd = k % 2 == 0
        a, b = (xa, xb) if fwd else (xb, xa)
        segs.append((_line([a, y, ALT_SPRAY], [b, y, ALT_SPRAY]), V_SPRAY, PH["SPRAYING LANE"], k, True, False))
        if k < n_lanes - 1:
            r = spacing / 2; c = (b, y + r)
            arc = _arc(c, r, -np.pi / 2, np.pi / 2, ALT_SPRAY) if fwd else _arc(c, r, -np.pi / 2, -3 * np.pi / 2, ALT_SPRAY)
            segs.append((arc, V_TURN, PH["HEADLAND TURN"], k, False, False))
    end = segs[-1][0][-1]
    up = np.array([end[0], end[1], ALT_TRANSIT])
    segs.append((_line(end, up), V_CLIMB, PH["FIELD COMPLETE - SPRAYER OFF"], -1, False, True))
    home_hi = np.array([HOME[0], HOME[1], ALT_TRANSIT])
    segs.append((_line(up, home_hi), V_TRANSIT, PH["RETURN TO HOME"], -1, False, True))
    z_td = -SKID_PTS[0, 2]                                   # body-origin height when the skids touch
    segs.append((_line(home_hi, [HOME[0], HOME[1], z_td + 1.0]), V_DESC, PH["DESCENT"], -1, False, True))
    segs.append((_line([HOME[0], HOME[1], z_td + 1.0], [HOME[0], HOME[1], z_td - 0.25]), V_LAND, PH["LANDING"], -1, False, True))

    P, VM, PHs, LN, SP, STOP = [], [], [], [], [], []
    for pts, vm, ph, ln, sp, stop in segs:
        if P:
            pts = pts[1:]
        P.append(pts); n = len(pts)
        VM.append(np.full(n, vm)); PHs.append(np.full(n, ph)); LN.append(np.full(n, ln)); SP.append(np.full(n, sp))
        st = np.zeros(n, bool); st[-1] = stop; STOP.append(st)
    P = np.vstack(P); VM = np.concatenate(VM); PHs = np.concatenate(PHs); LN = np.concatenate(LN)
    SP = np.concatenate(SP); STOP = np.concatenate(STOP)
    STOP[0] = True

    d = np.diff(P, axis=0); ds = np.linalg.norm(d, axis=1); ds[ds < 1e-9] = 1e-9
    s = np.concatenate([[0], np.cumsum(ds)])
    tang = d / ds[:, None]
    # curvature from heading change of horizontal tangent
    hd = np.unwrap(np.arctan2(tang[:, 1], tang[:, 0]))
    horiz = np.hypot(tang[:, 0], tang[:, 1]) > 0.5
    kappa = np.zeros(len(P))
    dh = np.abs(np.diff(hd)) / ds[1:]
    dh[~(horiz[1:] & horiz[:-1])] = 0
    kappa[1:-1] = dh
    vlim = VM.copy()
    with np.errstate(divide="ignore"):
        vlim = np.minimum(vlim, np.where(kappa > 1e-3, np.sqrt(A_LAT / np.maximum(kappa, 1e-9)), 1e9))
        vlim = np.minimum(vlim, np.where(kappa > 1e-3, YAW_RATE_MAX / np.maximum(kappa, 1e-9), 1e9))
    vlim[STOP] = 0.0
    v = vlim.copy()
    for i in range(1, len(v)):                       # forward pass (acceleration)
        v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * A_MAX * ds[i - 1]))
    for i in range(len(v) - 2, -1, -1):              # backward pass (braking)
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * A_MAX * ds[i]))
    vavg = np.maximum(0.5 * (v[1:] + v[:-1]), 1e-3)
    t = np.concatenate([[0], np.cumsum(ds / vavg)])

    # yaw: horizontal tangent heading; during vertical segments hold the next horizontal heading
    yaw = np.full(len(P), np.nan)
    yaw[:-1][horiz] = np.arctan2(tang[horiz, 1], tang[horiz, 0])
    nxt = np.nan
    for i in range(len(P) - 1, -1, -1):
        if np.isnan(yaw[i]):
            yaw[i] = nxt
        else:
            nxt = yaw[i]
    # after the last horizontal leg (descent/landing) keep the last heading
    last = np.nan
    for i in range(len(P)):
        if np.isnan(yaw[i]):
            yaw[i] = last
        else:
            last = yaw[i]
    yaw = np.unwrap(np.nan_to_num(yaw, nan=0.0))

    # resample uniformly in time at 100 Hz, then rate-limit yaw
    T = np.arange(0, t[-1], 0.01)
    ref = dict(t=T)
    from scipy.ndimage import gaussian_filter1d
    ref["p"] = np.column_stack([np.interp(T, t, P[:, k]) for k in range(3)])
    ref["p"] = gaussian_filter1d(ref["p"], 30, axis=0, mode="nearest")      # 0.3 s jerk smoothing
    ref["v"] = np.gradient(ref["p"], T, axis=0)
    ref["a"] = np.gradient(ref["v"], T, axis=0)
    idx = np.clip(np.searchsorted(t, T, side="right") - 1, 0, len(t) - 1)
    y_raw = yaw[idx]
    yl = np.empty_like(y_raw); yl[0] = y_raw[0]
    for i in range(1, len(T)):
        yl[i] = yl[i - 1] + np.clip(y_raw[i] - yl[i - 1], -YAW_RATE_MAX * 0.01, YAW_RATE_MAX * 0.01)
    ref["yaw"] = yl
    ref["phase"] = PHs[idx]; ref["lane"] = LN[idx]; ref["spray"] = SP[idx]
    info = dict(spacing=spacing, n_lanes=n_lanes, lanes_y=ys, h_noz=h_noz, cv_curve=cv_curve, path=P, path_phase=PHs,
                length=s[-1], duration=t[-1])
    return ref, info
