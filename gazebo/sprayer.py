"""Vision-gated spray boom: valve decisions from the crop map, and the spray deposition on the ground.

Used by the companion node (gazebo/mission.py) and by the offline replay (gazebo/tools/replay_sprayer.py), so both run
exactly the same logic.

Decisions use only what the drone knows (PX4 EKF2 position / attitude / velocity and the camera crop map). Where the
liquid really lands (the deposition grid that the evaluation scores) uses the true pose from the simulator.

Each nozzle opens when the crop map shows crop inside its look-up window around the predicted impact point:
  * across the track: where its fan delivers >= half its peak dose (+-1.18 sigma), widened by ACROSS_EXTRA so the
    plants between two lanes also get the overlap from the neighbouring nozzles;
  * along the track: +-ALONG_HALF, so the valve is already open when the first plant of a row enters the spray
    (and stays open over the last one); the spray footprint is a Gaussian, not a sharp edge;
  * the field-boundary gate is widened by GATE_MARGIN for the same reason at the field ends.
Cells the camera has not looked at are sprayed (fail-safe: never skip a crop because it was not seen).
"""
import numpy as np
from params import (NOZZLE_POS, RATE_LHA, VALVE_OPEN_DELAY, VALVE_CLOSE_DELAY, SPRAY_FAN_K, SPRAY_ALONG_SIGMA,
                    DROPLET_FALL_V, DRIFT_K, DEP_RES, WIND_MEAN, FIELD_W, FIELD_H, HEADLAND)

ALONG_HALF = 0.80          # m, look-up window along the track (each side of the impact point)
ACROSS_EXTRA = 0.30        # m, window widening across the track beyond the swath half-width
GATE_MARGIN = 0.60         # m, spraying allowed this far outside the crop area (field ends)
MIN_SPEED = 0.25           # m/s, below this the boom is closed (hover, safety stop)
DEP_X0, DEP_Y0 = -HEADLAND, -HEADLAND


class Sprayer:
    def __init__(self, spacing, h_noz, n_lanes=None):
        self.q_noz = RATE_LHA / 1e4 * spacing / len(NOZZLE_POS)               # L per metre travelled, per nozzle
        reach = 1.18 * SPRAY_FAN_K * h_noz
        half = spacing / 2 + ACROSS_EXTRA
        lo = np.maximum(NOZZLE_POS[:, 1] - reach, -half); hi = np.minimum(NOZZLE_POS[:, 1] + reach, half)
        self.win_c, self.win_half = (lo + hi) / 2, (hi - lo) / 2
        self.dep = np.zeros((int((FIELD_H + 2 * HEADLAND) / DEP_RES), int((FIELD_W + 2 * HEADLAND) / DEP_RES)))
        self.valve_cmd = np.zeros(6, bool); self.valve = np.zeros(6, bool); self.valve_t = np.zeros(6)
        self.stamps = []

    def _stamp(self, cx, cy, hx, hy, sa, sc, amount):
        dep = self.dep; r = 3.0 * max(sa, sc)
        i0 = max(0, int((cy - r - DEP_Y0) / DEP_RES)); i1 = min(dep.shape[0], int((cy + r - DEP_Y0) / DEP_RES) + 1)
        j0 = max(0, int((cx - r - DEP_X0) / DEP_RES)); j1 = min(dep.shape[1], int((cx + r - DEP_X0) / DEP_RES) + 1)
        if i1 <= i0 or j1 <= j0:
            return
        yy = (DEP_Y0 + (np.arange(i0, i1) + 0.5) * DEP_RES - cy)[:, None]
        xx = (DEP_X0 + (np.arange(j0, j1) + 0.5) * DEP_RES - cx)[None, :]
        a = xx * hx + yy * hy; c = -xx * hy + yy * hx
        dep[i0:i1, j0:j1] += amount * DEP_RES ** 2 / (2 * np.pi * sa * sc) * np.exp(-a * a / (2 * sa * sa) - c * c / (2 * sc * sc))

    def step(self, t, tm, dt, est, true, active, cmap, tank_L):
        """One control step. est / true = (position, rotation body->world, velocity) in the Gazebo ENU frame.
        Returns (tank litres left, flow L/min, list of valve changes (nozzle, open), list of deposits (nozzle, x, y, hx, hy))."""
        p_e, R_e, v_e = est
        p_t, R_t, v_t = true
        vxy = v_e[:2]; spd = float(np.hypot(*vxy))
        yaw = np.arctan2(R_e[1, 0], R_e[0, 0])
        hd = vxy / spd if spd > 0.3 else np.array([np.cos(yaw), np.sin(yaw)])
        moving = spd > MIN_SPEED
        changes, deposits = [], []
        for n in range(6):
            nw = p_e + R_e @ NOZZLE_POS[n]
            h_n = max(nw[2], 0.05); t_fall = h_n / DROPLET_FALL_V
            p_imp = nw[:2] + vxy * (VALVE_OPEN_DELAY + 0.3 * t_fall) + WIND_MEAN[:2] * DRIFT_K * t_fall
            p_q = p_imp + np.array([-hd[1], hd[0]]) * (self.win_c[n] - NOZZLE_POS[n, 1])
            want = False
            if active and moving and tank_L > 0.05 and -GATE_MARGIN <= p_q[0] <= FIELD_W + GATE_MARGIN \
                    and -GATE_MARGIN <= p_q[1] <= FIELD_H + GATE_MARGIN:
                frac, seen = cmap.query(p_q[0], p_q[1], hd[0], hd[1], ALONG_HALF, self.win_half[n])
                want = frac > 0.01 or seen < 0.5
            if want != self.valve_cmd[n]:
                self.valve_cmd[n] = want; self.valve_t[n] = t + (VALVE_OPEN_DELAY if want else VALVE_CLOSE_DELAY)
            if self.valve[n] != self.valve_cmd[n] and t >= self.valve_t[n]:
                self.valve[n] = self.valve_cmd[n]; changes.append((n, bool(self.valve[n])))
            if self.valve[n]:                         # where the liquid really goes: true nozzle position and speed
                nt = p_t + R_t @ NOZZLE_POS[n]; ht = max(nt[2], 0.05); tf = ht / DROPLET_FALL_V
                vt = v_t[:2]; st = float(np.hypot(*vt)); ht_dir = vt / st if st > 0.3 else hd
                amount = min(self.q_noz * st * dt, tank_L / 6)
                tank_L -= amount
                # centre of the stretch flown in this step (v_t is the step's mean velocity): exact for long steps too
                c_imp = nt[:2] - vt * dt / 2 + vt * 0.3 * tf + WIND_MEAN[:2] * DRIFT_K * tf
                sa = np.hypot(SPRAY_ALONG_SIGMA, st * dt / np.sqrt(12)); sc = SPRAY_FAN_K * ht
                if amount > 0:
                    self._stamp(c_imp[0], c_imp[1], ht_dir[0], ht_dir[1], sa, sc, amount)
                    self.stamps.append((tm, c_imp[0], c_imp[1], ht_dir[0], ht_dir[1], sa, sc, amount, n))
                    deposits.append((n, c_imp[0], c_imp[1], ht_dir[0], ht_dir[1]))
        flow = self.q_noz * spd * self.valve.sum() * 60
        return tank_L, flow, changes, deposits


def crop_dose(dep, plants, rate=RATE_LHA):
    """Dose of every crop plant (mean deposition over its disc), as a fraction of the target rate."""
    cell_ha = DEP_RES ** 2 / 1e4
    crop = plants[plants[:, 5] == 0]; d = np.empty(len(crop))
    for k, (x, y, r) in enumerate(crop[:, :3]):
        i0, i1 = int((y - r - DEP_Y0) / DEP_RES), int((y + r - DEP_Y0) / DEP_RES) + 1
        j0, j1 = int((x - r - DEP_X0) / DEP_RES), int((x + r - DEP_X0) / DEP_RES) + 1
        d[k] = dep[i0:i1, j0:j1].mean() / cell_ha / rate
    return d, crop
