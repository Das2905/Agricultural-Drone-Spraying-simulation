"""Rigid-body hexacopter dynamics + geometric attitude controller + mixer (numba, 400 Hz).

State x (19): p_cg world (3), v world (3), q body->world (w,x,y,z) (4), omega body (3), rotor speed rad/s (6).
"""
import numpy as np
from numba import njit

G = 9.81


@njit(cache=True)
def q2R(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


@njit(cache=True)
def cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


@njit(cache=True)
def deriv(x, om_cmd, P, rp, cp, wind, out_f):
    """P = [m, Jxx..(9), Jinv(9), kT, kQ, tau_m, rhoA_cd(3), c_rot, R_prop, k_c, c_c, mu, rotor_dz] ; rp rotor pos rel CG (6x3);
    cp contact pts rel CG (4x3). out_f[0] = total contact normal force, out_f[1..6] = rotor thrusts."""
    m = P[0]; J = P[1:10].reshape(3, 3); Jinv = P[10:19].reshape(3, 3)
    kT, kQ, tau = P[19], P[20], P[21]
    cd = P[22:25]; c_rot = P[25]; Rp = P[26]; kc = P[27]; cc = P[28]; mu = P[29]; dzr = P[30]
    p = x[0:3]; v = x[3:6]; q = x[6:10]; w = x[10:13]; om = x[13:19]
    R = q2R(q)
    dx = np.zeros(19)
    # rotors
    F_b = np.zeros(3); M_b = np.zeros(3)
    hz = p[2] + dzr                                      # rotor plane height above ground (approx)
    ge = 1.0
    if hz > Rp * 0.3:
        r4 = Rp / (4.0 * hz)
        ge = 1.0 / (1.0 - r4 * r4)                       # Cheeseman-Bennett ground effect
    for i in range(6):
        T = kT * om[i] * om[i] * ge
        out_f[1 + i] = T
        F_b[2] += T
        M_b += cross(rp[i], np.array([0.0, 0.0, T]))
        M_b[2] += -P[31 + i] * kQ * om[i] * om[i]         # reaction torque (spin dir in P[31:37])
        dx[13 + i] = (om_cmd[i] - om[i]) / tau
    # aerodynamic drag (body axes) relative to the air
    vrel_b = R.T @ (v - wind)
    sp = np.sqrt(vrel_b[0] ** 2 + vrel_b[1] ** 2 + vrel_b[2] ** 2)
    for k in range(3):
        F_b[k] += -0.5 * 1.225 * cd[k] * sp * vrel_b[k]
    F_b[0] += -6 * c_rot * vrel_b[0]; F_b[1] += -6 * c_rot * vrel_b[1]
    F_w = R @ F_b
    F_w[2] -= m * G
    # ground contact (skid points): spring-damper + regularised Coulomb friction
    fn_tot = 0.0
    for j in range(cp.shape[0]):
        pc = p + R @ cp[j]
        if pc[2] < 0.0:
            vc = v + R @ cross(w, cp[j])
            fn = -kc * pc[2] - cc * vc[2]
            if fn < 0.0:
                fn = 0.0
            vt = np.sqrt(vc[0] ** 2 + vc[1] ** 2)
            s = vt if vt > 0.02 else 0.02
            fc = np.array([-mu * fn * vc[0] / s, -mu * fn * vc[1] / s, fn])
            F_w += fc
            M_b += cross(cp[j], R.T @ fc)
            fn_tot += fn
    out_f[0] = fn_tot
    dx[0:3] = v
    dx[3:6] = F_w / m
    # quaternion kinematics
    qw, qx, qy, qz = q[0], q[1], q[2], q[3]
    dx[6] = 0.5 * (-qx * w[0] - qy * w[1] - qz * w[2])
    dx[7] = 0.5 * (qw * w[0] + qy * w[2] - qz * w[1])
    dx[8] = 0.5 * (qw * w[1] - qx * w[2] + qz * w[0])
    dx[9] = 0.5 * (qw * w[2] + qx * w[1] - qy * w[0])
    dx[10:13] = Jinv @ (M_b - cross(w, J @ w))
    return dx


@njit(cache=True)
def vee(S):
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


@njit(cache=True)
def step_inner(x, Rd, Tcmd, n, dt, P, rp, cp, wind, Binv, Binv_noyaw, gains, armed, idle, eint, Tmax, att_noise):
    """n physics steps with the attitude loop at every step. Returns (x, thrusts, fn, eint)."""
    m = P[0]; J = P[1:10].reshape(3, 3)
    kT = P[19]
    kR, kW, kI = gains[0:3], gains[3:6], gains[6:9]
    out_f = np.zeros(7); fsum = np.zeros(7)
    for _ in range(n):
        R = q2R(x[6:10])
        Rm = R @ att_noise                               # attitude as seen by the AHRS
        w = x[10:13]
        eR = 0.5 * vee(Rd.T @ Rm - Rm.T @ Rd)
        if Tcmd > 0.3 * m * G:
            eint += eR * dt
            for k in range(3):
                eint[k] = min(max(eint[k], -0.3), 0.3)
        tau = J @ (-kR * eR - kW * w - kI * eint) + cross(w, J @ w)
        u = np.array([Tcmd, tau[0], tau[1], tau[2]])
        Ti = Binv @ u
        bad = False
        for i in range(6):
            if Ti[i] < idle or Ti[i] > Tmax:
                bad = True
        if bad:
            Ti = Binv_noyaw @ u
        om_cmd = np.zeros(6)
        if armed:
            for i in range(6):
                t = min(max(Ti[i], idle), Tmax)
                om_cmd[i] = np.sqrt(t / kT)
        # RK4
        k1 = deriv(x, om_cmd, P, rp, cp, wind, out_f)
        fsum += out_f
        k2 = deriv(x + 0.5 * dt * k1, om_cmd, P, rp, cp, wind, out_f)
        k3 = deriv(x + 0.5 * dt * k2, om_cmd, P, rp, cp, wind, out_f)
        k4 = deriv(x + dt * k3, om_cmd, P, rp, cp, wind, out_f)
        x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        qn = np.sqrt(x[6] ** 2 + x[7] ** 2 + x[8] ** 2 + x[9] ** 2)
        x[6:10] = x[6:10] / qn
    return x, fsum / n, eint


@njit(cache=True)
def stamp(grid, x0, y0, res, cx, cy, hx, hy, sig_along, sig_across, amount):
    """Deposit `amount` (litres) as a rotated anisotropic Gaussian; (hx, hy) = unit along-track direction.
    grid rows = y index from y0 upward, cols = x index from x0."""
    r = 3.0 * max(sig_along, sig_across)
    i0 = max(0, int((cy - r - y0) / res)); i1 = min(grid.shape[0] - 1, int((cy + r - y0) / res) + 1)
    j0 = max(0, int((cx - r - x0) / res)); j1 = min(grid.shape[1] - 1, int((cx + r - x0) / res) + 1)
    if i1 <= i0 or j1 <= j0:
        return
    norm = amount * res * res / (2 * np.pi * sig_along * sig_across)
    ia = 1.0 / (2 * sig_along * sig_along); ic = 1.0 / (2 * sig_across * sig_across)
    for i in range(i0, i1 + 1):
        yy = y0 + (i + 0.5) * res - cy
        for j in range(j0, j1 + 1):
            xx = x0 + (j + 0.5) * res - cx
            a = xx * hx + yy * hy
            c = -xx * hy + yy * hx
            grid[i, j] += norm * np.exp(-a * a * ia - c * c * ic)
