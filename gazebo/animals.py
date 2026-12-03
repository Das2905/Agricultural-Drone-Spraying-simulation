"""Moving farm animals: Holstein cows that wander and graze in the pasture, and three dogs that trot, sniff and look
around the farmyard, with stepping legs, nodding heads and wagging / swishing tails.

Gazebo has no animated meshes for these, so every animal is built from separate light models (body, neck, head,
four legs, tail) and this process moves them together, ~25 times a second, with one /world/<w>/set_pose_vector
request. The models only have visuals (no collisions, no gravity), so physics and the drone are unaffected.

    build(models_dir, obstacles)   called by gazebo/build_world.py: writes the part meshes into models/german_farm
                                   and returns the world SDF of the part models (standing at their start poses)
    python gazebo/animals.py       runs the animals (started by ros2/launch/agri_px4.launch.py; any Python with the
                                   gz-transport bindings works, e.g. ros2/run.sh python gazebo/animals.py)

The process only sends requests and subscribes to nothing (a gz-transport request from a process with a
subscription can deadlock, see chase_cam.py). It follows the wall clock; the animals keep clear of the drone's
path by more than the 8 m people-safety corridor, except dog_field, which crosses the field once (the drone stops for it).
"""
import os, sys, json, time, signal
import numpy as np

WORLD = "agri_field"
FARM_MODEL = "german_farm"
HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, "worlds", "agri_field_animals.json")    # static obstacles (lying cows) found at build time
RATE = 25.0


# ============================================================================================ small maths
def Rz(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def Ry(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rx(a):
    c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot2quat(R):
    """rotation matrix -> (w, x, y, z), Shepperd's method"""
    tr = np.trace(R)
    if tr > 0:
        s = 2 * np.sqrt(tr + 1); q = [s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2 * np.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]); q = [(R[2, 1] - R[1, 2]) / s, s / 4, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2 * np.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]); q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, s / 4, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2 * np.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]); q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, s / 4]
    q = np.array(q); return q / np.linalg.norm(q)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ============================================================================================ kinds
# Pivots in the animal frame (x forward, y left, z up, origin on the ground under the body centre).
# legs: name -> (pivot, gait phase offset); leg length L; the leg meshes hang from their pivot.
KINDS = {
    "cow": dict(
        legs={"lf": ((0.62, 0.22, 0.85), 0.25), "rf": ((0.62, -0.22, 0.85), 0.75),
              "lh": ((-0.68, 0.22, 0.85), 0.0), "rh": ((-0.68, -0.22, 0.85), 0.5)},
        L=0.85, neck=(0.62, 0.0, 1.12), poll=(0.82, 0.0, 0.22), tail=(-1.02, 0.0, 1.32),
        stride=1.4, amp_max=np.radians(24), turn_step=0.35, bob=0.012,
        speeds=dict(walk=0.55, graze=0.12, stand=0.0), wmax=0.55, accel=0.5, tau_pose=0.9, r_avoid=3.6),
    "dog": dict(
        legs={"lf": ((0.27, 0.09, 0.47), 0.0), "rf": ((0.27, -0.09, 0.47), 0.5),
              "lh": ((-0.28, 0.09, 0.47), 0.5), "rh": ((-0.28, -0.09, 0.47), 0.0)},       # trot: diagonal pairs
        L=0.47, neck=(0.30, 0.0, 0.62), poll=None, tail=(-0.37, 0.0, 0.62),
        stride=0.95, amp_max=np.radians(30), turn_step=0.2, bob=0.015,
        speeds=dict(trot=1.9, walk=0.9, sniff=0.25, stand=0.0), wmax=2.6, accel=2.5, tau_pose=0.3, r_avoid=1.0),
}
# posture per mode: neck pitch (+ = nose down), head pitch relative to the neck (cows), tail pitch (+ = raised, dogs)
POSTURE = {
    "cow": dict(walk=(0.15, 0.0, 0.0), graze=(1.08, -0.87, 0.0), stand=(-0.25, 0.1, 0.0)),
    "dog": dict(trot=(0.15, 0.0, 0.5), walk=(0.1, 0.0, 0.3), sniff=(0.75, 0.0, 0.25), stand=(-0.12, 0.0, 0.15)),
}
# what an animal does next: mode -> [(next mode, weight)]
NEXT = {
    "cow": dict(graze=[("walk", 0.6), ("stand", 0.4)], walk=[("graze", 0.75), ("stand", 0.25)],
                stand=[("graze", 0.5), ("walk", 0.5)]),
    "dog": dict(trot=[("stand", 0.4), ("sniff", 0.4), ("walk", 0.2)], walk=[("sniff", 0.5), ("stand", 0.3), ("trot", 0.2)],
                sniff=[("walk", 0.4), ("trot", 0.3), ("stand", 0.3)], stand=[("trot", 0.4), ("walk", 0.4), ("sniff", 0.2)]),
    "collie": dict(trot=[("stand", 0.7), ("sniff", 0.3)], walk=[("stand", 0.6), ("sniff", 0.4)],
                   sniff=[("stand", 0.6), ("walk", 0.4)], stand=[("walk", 0.5), ("trot", 0.2), ("sniff", 0.3)]),
}
# (min, max) travel distance to a new target, or duration for modes that stay in place
TRAVEL = {"walk": (6.0, 22.0), "graze": (0.8, 2.5), "trot": (5.0, 14.0), "sniff": (0.6, 2.0)}
DUR = {"graze": (10.0, 30.0), "stand": (3.0, 8.0), "sniff": (2.0, 5.0)}
DOG_WALK = (2.0, 7.0)

# the animals: name, kind, look (cow / shepherd / collie), start (x, y, yaw), roaming rectangle, obstacles (x, y, r)
# (the collie stays > 4 m from the drone's home pad at (-9, -7); all dogs stay > 10 m from the spray path)
COW_STARTS = [(8.0, -24.0, 0.4), (14.0, -31.0, 2.1), (22.0, -21.0, -0.7), (36.0, -27.0, 1.3), (44.0, -33.0, 3.0),
              (51.0, -22.0, -2.2)]
PASTURE = (1.5, 58.5, -41.0, -18.5)                          # inside the fence (-2..62, -44..-15.5)
PASTURE_OBST = [(30.0, -17.8, 2.2)] + [(x, -40.0, 2.0) for x in (40, 44, 48, 52, 56)]   # trough, wrapped bales
ANIMALS = [dict(name=f"cow{k}", kind="cow", look="cow", start=s, region=PASTURE, obst=PASTURE_OBST, herd="cows")
           for k, s in enumerate(COW_STARTS)] + [
    dict(name="dog_yard", kind="dog", look="shepherd", start=(-30.5, -1.0, -2.2), region=(-43.5, -21.5, -6.4, 0.8),
         obst=[(-38.0, -2.8, 0.7), (-29.0, -5.4, 1.9), (-24.5, -2.0, 1.1)], herd="dogs", plan="dog"),
    dict(name="dog_kennel", kind="dog", look="shepherd", start=(-25.0, -8.0, 0.3), region=(-25.6, -16.5, -10.5, -4.2),
         obst=[(-26.3, -9.6, 1.1)], herd="dogs", plan="dog"),
    # the farm's second collie crosses the field once, from beyond the farm track to the meadow north of the field.
    # It sets off when the mission reports "SPRAYING LANE 8" (/agri/phase) at 1.12 m/s, so it walks into lane 9's
    # spraying path at x = 55 when the drone is ~14 m away (lane 8 start -> drone at x = 41 on lane 9: 35.0 s).
    # Before and after it stays > 8 m from the drone's path. Without ROS 2 it sets off at t = 235 s (wall clock).
    dict(name="dog_field", kind="dog", look="collie", start=(55.0, -12.8, 1.57), region=(52.0, 58.0, -14.5, -11.0),
         obst=[], herd="field_dog", plan="dog",
         cross=dict(cue="SPRAYING LANE 8", t=235.0, v=1.12, to=(55.0, 53.0), region=(51.0, 59.0, 51.0, 55.0))),
    dict(name="dog_collie", kind="dog", look="collie", start=(-12.3, -11.6, 0.75), region=(-17.0, -12.0, -14.5, -10.0),
         obst=[(-13.2, -10.6, 1.0)], herd="dogs", plan="collie"),
]


# ============================================================================================ build (meshes + SDF)
def _part_meshes(kind, look):
    """{part: {material: Mesh}} in each part's own frame (its pivot at the origin, neutral posture)."""
    sys.path.insert(0, HERE)
    from farm import Mesh, ell, cyl, rod, X, I3   # noqa: E402  (build time only: farm needs cv2)
    from collections import defaultdict
    P = defaultdict(lambda: defaultdict(Mesh))
    K = KINDS[kind]
    if kind == "cow":
        zt = 1.1
        b = P["body"]
        ell(b["holstein"], I3, (0, 0, zt), (1.0, 0.40, 0.43), 18, 10)
        ell(b["holstein"], I3, (-0.62, 0, zt + 0.1), (0.42, 0.38, 0.36), 12, 8)            # hips
        ell(b["holstein"], I3, (0.55, 0, zt + 0.05), (0.38, 0.36, 0.38), 12, 8)            # shoulders
        ell(b["pink"], I3, (-0.38, 0, zt - 0.45), (0.2, 0.17, 0.12), 10, 6)                # udder
        for e in (-0.06, 0.06):
            for ex in (-0.45, -0.31):
                cyl(b["pink"], *X(I3, (ex, e, zt - 0.62)), 0.022, 0.08, 6, 1.0)           # teats
        n = P["neck"]
        ell(n["holstein"], Ry(np.radians(-13)), (0.42, 0, 0.10), (0.48, 0.23, 0.28), 12, 8)
        h = P["head"]; Rh = Ry(np.radians(50)); u = Rh @ np.array([1.0, 0, 0])
        ell(h["holstein"], Rh, 0.2 * u, (0.30, 0.15, 0.16), 12, 8)
        ell(h["pink"], Rh, 0.42 * u, (0.11, 0.12, 0.09), 10, 6)                           # muzzle
        ell(h["nose"], Rh, 0.50 * u, (0.03, 0.06, 0.04), 8, 4)                             # nostrils
        for e in (-1, 1):
            ell(h["holstein"], I3, (-0.02, 0.19 * e, 0.06), (0.07, 0.11, 0.035), 8, 5)       # ears
            ell(h["nose"], I3, (0.13, 0.13 * e, -0.05), (0.03, 0.02, 0.03), 6, 4)            # eyes
            ell(h["horn"], Ry(-0.4) @ Rx(-0.9 * e), (-0.05, 0.09 * e, 0.13), (0.025, 0.025, 0.07), 6, 4)
        for leg in K["legs"]:
            g = P[f"leg_{leg}"]
            cyl(g["holstein"], I3, (0, 0, -0.75), 0.07, 0.95, 10, 1.0, r_top=0.115)
            ell(g["holstein"], I3, (0, 0, -0.42), (0.085, 0.08, 0.09), 8, 5)               # knee / hock
            cyl(g["hoof"], I3, (0, 0, -0.85), 0.08, 0.1, 10, 1.0)
        t = P["tail"]
        rod(t["holstein"], np.zeros(3), np.array([-0.07, 0, -0.68]), 0.025, 6)
        ell(t["black_fur"], I3, (-0.07, 0, -0.74), (0.05, 0.05, 0.1), 6, 4)
    else:
        sh = look == "shepherd"
        body, chest, legs, head, snout, ear, tail = (
            ("shepherd", "shepherd", "tan", "tan", "black_fur", "black_fur", "black_fur") if sh else
            ("black_fur", "white_fur", "white_fur", "black_fur", "white_fur", "black_fur", "black_fur"))
        zt = 0.55
        b = P["body"]
        ell(b[body], I3, (0, 0, zt), (0.40, 0.15, 0.17), 14, 8)
        ell(b[chest], I3, (0.25, 0, zt - 0.02), (0.18, 0.15, 0.19), 10, 7)
        if not sh:
            ell(b["white_fur"], I3, (0.30, 0, zt + 0.08), (0.12, 0.17, 0.12), 10, 6)       # collie ruff
        n = P["neck"]                                                                       # neck + head together
        ell(n[body if sh else "black_fur"], Ry(np.radians(-40)), (0.08, 0, 0.06), (0.13, 0.1, 0.15), 10, 6)
        ell(n[head], I3, (0.20, 0, 0.16), (0.12, 0.09, 0.09), 12, 8)
        ell(n[snout], Ry(np.radians(10)), (0.33, 0, 0.12), (0.09, 0.045, 0.045), 10, 6)
        ell(n["nose"], I3, (0.415, 0, 0.135), (0.02, 0.022, 0.016), 6, 4)
        for e in (-1, 1):
            cyl(n[ear], Rx(e * 0.3), (0.17, 0.05 * e, 0.21), 0.04, 0.12 if sh else 0.07, 6, 1.0, r_top=0.003)
            ell(n["nose"], I3, (0.295, 0.05 * e, 0.19), (0.015, 0.012, 0.012), 6, 4)        # eyes
        for leg in K["legs"]:
            g = P[f"leg_{leg}"]
            cyl(g[legs], I3, (0, 0, -0.45), 0.033, 0.53, 8, 1.0, r_top=0.048)
            ell(g[legs], I3, (0.025, 0, -0.455), (0.05, 0.035, 0.025), 8, 4)                 # paw
        t = P["tail"]
        d = np.array([-0.45, 0, -0.89]); Rt = Ry(np.arctan2(d[0], d[2]))                    # hangs down and back
        ell(t[tail], Rt, 0.2 * d, (0.045, 0.055, 0.23), 8, 6)
        if not sh:
            ell(t["white_fur"], Rt, 0.4 * d, (0.04, 0.045, 0.06), 6, 4)                       # white tail tip
    return P


def part_poses(a, st=None):
    """World pose (position, rotation) of each part of animal a in state st (None: start pose, neutral)."""
    K = KINDS[a["kind"]]
    if st is None:
        x, y, yaw = a["start"]; ph, amp, pn, yn, hq, tw, tp, tr, z = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    else:
        x, y, yaw = st["x"], st["y"], st["yaw"]
        ph, amp, pn, yn, hq = st["ph"], st["amp"], st["pn"], st["yn"], st["hq"]
        tw, tp, tr = st["tw"], st["tp"], st["tr"]
        z = K["bob"] * amp * np.cos(4 * np.pi * ph)
    Rb = Rz(yaw) @ Rx(0.02 * amp * np.sin(2 * np.pi * ph)); pb = np.array([x, y, z])
    out = {"body": (pb, Rb)}
    for leg, (piv, off) in K["legs"].items():
        th = K["amp_max"] * amp * np.sin(2 * np.pi * (ph + off))
        out[f"leg_{leg}"] = (pb + Rb @ np.array(piv), Rb @ Ry(th))
    Rn = Rz(yn) @ Ry(pn); pn_w = pb + Rb @ np.array(K["neck"])
    out["neck"] = (pn_w, Rb @ Rn)
    if K["poll"] is not None:
        out["head"] = (pn_w + Rb @ Rn @ np.array(K["poll"]), Rb @ Rn @ Ry(hq))
    out["tail"] = (pb + Rb @ np.array(K["tail"]), Rb @ Rz(tw) @ Ry(tp) @ Rx(tr))
    return out


def build(models_dir, static_obstacles=()):
    """Write the part meshes into models/german_farm/meshes; return the world SDF of all part models."""
    sys.path.insert(0, HERE)
    from farm import MATS, _mat   # noqa: E402
    MATS = dict(MATS); MATS.setdefault("horn", (None, (0.85, 0.80, 0.68), 0.5, 0))
    mdir = os.path.join(models_dir, FARM_MODEL, "meshes")
    made = {}
    for a in ANIMALS:
        key = (a["kind"], a["look"])
        if key not in made:
            made[key] = {}
            for part, mats in _part_meshes(*key).items():
                made[key][part] = []
                for mat, m in mats.items():
                    fn = f"anim_{a['look']}_{part}_{mat}.obj"
                    if m.write(os.path.join(mdir, fn)):
                        made[key][part].append((mat, fn))
    xml = ""
    for a in ANIMALS:
        for part, (p, R) in part_poses(a).items():
            rpy = _rpy(R)
            vis = "".join(f"""
          <visual name="{mat}"><geometry><mesh><uri>model://{FARM_MODEL}/meshes/{fn}</uri></mesh></geometry>
            {_mat(*MATS[mat])}</visual>""" for mat, fn in made[(a["kind"], a["look"])][part])
            xml += f"""
    <model name="{a['name']}_{part}">
      <pose>{p[0]:.3f} {p[1]:.3f} {p[2]:.3f} {rpy[0]:.4f} {rpy[1]:.4f} {rpy[2]:.4f}</pose>
      <link name="link"><gravity>false</gravity>
        <inertial><mass>1</mass><inertia><ixx>0.01</ixx><iyy>0.01</iyy><izz>0.01</izz></inertia></inertial>{vis}
      </link>
    </model>"""
    json.dump({"static_obstacles": [list(map(float, o)) for o in static_obstacles]}, open(STATE, "w"), indent=1)
    n = sum(len(part_poses(a)) for a in ANIMALS)
    print(f"animals: {len(ANIMALS)} moving animals, {n} part models")
    return xml


def _rpy(R):
    """rotation -> roll, pitch, yaw (R = Rz(yaw) Ry(pitch) Rx(roll))"""
    return (float(np.arctan2(R[2, 1], R[2, 2])), float(np.arcsin(np.clip(-R[2, 0], -1, 1))),
            float(np.arctan2(R[1, 0], R[0, 0])))


# ============================================================================================ behaviour
class Animal:
    def __init__(self, a, rng, extra_obst):
        self.a, self.K, self.rng = a, KINDS[a["kind"]], rng
        self.kind = a["kind"]; self.plan = a.get("plan", self.kind)
        self.obst = [tuple(o) for o in a["obst"]] + ([tuple(o) for o in extra_obst] if self.kind == "cow" else [])
        x, y, yaw = a["start"]
        self.st = dict(x=x, y=y, yaw=yaw, ph=rng.uniform(), amp=0.0, pn=0.0, yn=0.0, hq=0.0, tw=0.0, tp=0.0, tr=0.0)
        self.v = 0.0; self.w = 0.0; self.target = None; self.t_end = 0.0; self.blocked = 0.0
        self.c = rng.uniform(0, 2 * np.pi)                 # phase for idle motions
        self.crossed = self.crossing = False
        self.mode = "graze" if self.kind == "cow" else "stand"
        self.start_mode(0.0, self.mode, first=True)

    # ------------------------------------------------------------------ targets
    def free(self, p, q, others):
        x0, x1, y0, y1 = self.a["region"]
        if not (x0 <= q[0] <= x1 and y0 <= q[1] <= y1):
            return False
        d = q - p; L2 = max(d @ d, 1e-9)
        for ox, oy, r in self.obst:
            o = np.array([ox, oy]); s = np.clip((o - p) @ d / L2, 0, 1)
            if np.linalg.norm(p + s * d - o) < r + (0.9 if self.kind == "cow" else 0.3):
                return False
        for o in others:                                    # keep the herd spread out
            if o is not self and o.target is not None and np.linalg.norm(o.target - q) < 2.5 * self.K["r_avoid"]:
                return False
        return True

    def pick_target(self, lo, hi, others, ahead=False):
        p = np.array([self.st["x"], self.st["y"]])
        for _ in range(60):
            if ahead:
                ang = self.st["yaw"] + self.rng.normal(0, 0.6)
            else:
                ang = self.rng.uniform(-np.pi, np.pi)
            q = p + self.rng.uniform(lo, hi) * np.array([np.cos(ang), np.sin(ang)])
            if self.free(p, q, others):
                return q
        x0, x1, y0, y1 = self.a["region"]                   # fall back: back towards the middle of the area
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) + self.rng.normal(0, 1.0, 2)
        return c

    def start_mode(self, t, mode, others=(), first=False):
        self.mode = mode; self.blocked = 0.0
        if mode in ("walk", "trot"):
            lo, hi = DOG_WALK if (mode == "walk" and self.kind == "dog") else TRAVEL[mode]
            self.target = self.pick_target(lo, hi, others); self.t_end = t + 120.0
        elif mode in ("graze", "sniff"):
            self.target = None if first else self.pick_target(*TRAVEL[mode], others, ahead=True)
            self.t_end = t + self.rng.uniform(*DUR[mode])
        else:
            self.target = None; self.t_end = t + self.rng.uniform(*DUR[mode])

    def next_mode(self, t, others):
        opts = NEXT[self.plan][self.mode]
        w = np.array([o[1] for o in opts]); k = self.rng.choice(len(opts), p=w / w.sum())
        self.start_mode(t, opts[k][0], others)

    # ------------------------------------------------------------------ step
    def step(self, t, dt, others):
        st, K = self.st, self.K
        cr = self.a.get("cross")
        if cr and not self.crossed and (CUE["go"] or (not CUE["ros"] and t >= cr["t"])):   # the one crossing
            self.crossed = self.crossing = True; self.a = dict(self.a, region=cr["region"])
            print(f"animals: {self.a['name']} sets off across the field (cue: {'mission ' + cr['cue'] if CUE['go'] else 'clock'})",
                  flush=True)
            self.mode = "walk"; self.target = np.array(cr["to"], float); self.blocked = 0.0
        p = np.array([st["x"], st["y"]])
        v_des, w_des = 0.0, 0.0
        if self.target is not None:
            d = self.target - p; dist = np.linalg.norm(d)
            if dist < 0.25:
                if self.mode in ("graze", "sniff") and t < self.t_end:     # grazing: a step or two, then on
                    self.target = self.pick_target(*TRAVEL[self.mode], others, ahead=True) \
                        if self.rng.uniform() < 0.5 else None
                else:
                    self.target = None; self.crossing = False      # (a crossing ends over there)
                    if self.mode in ("walk", "trot"):
                        self.next_mode(t, others)
            else:
                err = wrap(np.arctan2(d[1], d[0]) - st["yaw"])
                w_des = np.clip(2.0 * err, -K["wmax"], K["wmax"])
                v_des = (self.a["cross"]["v"] if self.crossing else K["speeds"][self.mode]) \
                    * max(np.cos(err), 0.0) ** 2 * min(1.0, dist / 1.0 + 0.2)
                fwd = np.array([np.cos(st["yaw"]), np.sin(st["yaw"])])
                for o in others:                                           # someone right ahead: wait, then re-plan
                    if o is self:
                        continue
                    r = np.array([o.st["x"], o.st["y"]]) - p; dr = np.linalg.norm(r)
                    if dr < K["r_avoid"] and r @ fwd > 0.3 * dr:
                        v_des = 0.0; self.blocked += dt
                if self.blocked > 2.0:
                    self.start_mode(t, "stand", others)
        elif self.mode in ("graze", "sniff") and self.rng.uniform() < dt / 6.0:
            self.target = self.pick_target(*TRAVEL[self.mode], others, ahead=True)
        if self.target is None and self.mode not in ("walk", "trot") and t > self.t_end:
            self.next_mode(t, others)
        # motion
        self.v += np.clip(v_des - self.v, -2 * K["accel"] * dt, K["accel"] * dt)
        self.w += np.clip(w_des - self.w, -4 * K["wmax"] * dt, 4 * K["wmax"] * dt)
        st["yaw"] = wrap(st["yaw"] + self.w * dt)
        st["x"] += self.v * np.cos(st["yaw"]) * dt; st["y"] += self.v * np.sin(st["yaw"]) * dt
        st["ph"] = (st["ph"] + (abs(self.v) + K["turn_step"] * abs(self.w)) * dt / K["stride"]) % 1.0
        moving = max(abs(self.v) / 0.1, abs(self.w) / 0.25)
        amp_t = float(np.clip(moving, 0, 1)) * (1.0 if self.mode != "graze" else 0.6)
        st["amp"] += (amp_t - st["amp"]) * min(1.0, dt / 0.25)
        # posture
        pn, hq, tp = POSTURE[self.kind][self.mode]
        yn = 0.0; tw = 0.0; tr = 0.0
        if self.kind == "cow":
            if self.mode == "graze":
                yn = 0.25 * np.sin(0.35 * t + self.c); hq += 0.06 * np.sin(5.0 * t + self.c)     # sweep, bite
            elif self.mode == "stand":
                yn = 0.35 * np.sin(0.25 * t + self.c)
            tw = 0.28 * np.sin(1.6 * t + self.c) + 0.1 * np.sin(4.1 * t); tr = 0.12 * np.sin(1.1 * t + self.c)
        else:
            if self.mode == "stand":
                yn = 0.55 * np.sin(0.5 * t + self.c) * (np.sin(0.13 * t + self.c) > -0.3)
            elif self.mode == "sniff":
                yn = 0.3 * np.sin(1.3 * t + self.c)
            f = {"stand": 2.6, "sniff": 3.2, "walk": 1.8, "trot": 1.4}[self.mode]
            tw = 0.5 * np.sin(2 * np.pi * f * t + self.c)
        k = min(1.0, dt / K["tau_pose"])
        st["pn"] += (pn - st["pn"]) * k; st["hq"] += (hq - st["hq"]) * k; st["tp"] += (tp - st["tp"]) * k
        st["yn"] += (yn - st["yn"]) * min(1.0, dt / 0.4)
        st["tw"] = tw; st["tr"] = tr


# ============================================================================================ run
CUE = dict(go=False, ros=False)     # crossing cue from the mission's /agri/phase (ROS 2), see dog_field
CLOCK = dict(t=None, wall=0.0)      # latest simulation time from /clock (ROS 2, bridged from Gazebo)


def start_ros(cue_text):
    """ROS 2 in a thread of its own (no gz-transport subscription in this process): the simulation clock, so the
    animals keep time with the drone even when the simulation runs slower than real time (e.g. while recording), and
    the mission's /agri/phase, which sets off the crossing dog (CUE["go"] when it reads cue_text)."""
    try:
        import rclpy, threading
        from rclpy.qos import qos_profile_sensor_data
        from std_msgs.msg import String
        from rosgraph_msgs.msg import Clock
    except ImportError:
        return
    rclpy.init()
    node = rclpy.create_node("agri_animals")

    def on_clock(m):
        CLOCK.update(t=m.clock.sec + m.clock.nanosec * 1e-9, wall=time.monotonic())
    node.create_subscription(Clock, "/clock", on_clock, qos_profile_sensor_data)
    if cue_text:
        node.create_subscription(String, "/agri/phase", lambda m: CUE.update(go=CUE["go"] or m.data == cue_text), 10)
        CUE["ros"] = True

    def spin():
        try:
            rclpy.spin(node)
        except Exception:
            pass
    threading.Thread(target=spin, daemon=True).start()


def main():
    from gz.transport13 import Node
    from gz.msgs10.pose_v_pb2 import Pose_V
    from gz.msgs10.boolean_pb2 import Boolean
    extra = json.load(open(STATE))["static_obstacles"] if os.path.exists(STATE) else []
    rng = np.random.default_rng(int(time.time()) % 100000)
    animals = ANIMALS
    if "--after-mission" in sys.argv:          # restarted after the mission: the crossing dog is already over there
        animals = [dict(a, start=(*a["cross"]["to"], -1.57), region=a["cross"]["region"], cross=None) if a.get("cross")
                   else a for a in ANIMALS]
    herd = [Animal(a, np.random.default_rng(rng.integers(1 << 31)), extra) for a in animals]
    cues = [a["cross"]["cue"] for a in animals if a.get("cross")]
    start_ros(cues[0] if cues else None)
    groups = {}
    for h in herd:
        groups.setdefault(h.a["herd"], []).append(h)
    node = Node(); srv = f"/world/{WORLD}/set_pose_vector"
    run = [True]
    signal.signal(signal.SIGTERM, lambda *_: run.__setitem__(0, False))
    signal.signal(signal.SIGINT, lambda *_: run.__setitem__(0, False))
    t = 0.0; t_prev = time.monotonic(); t_clock = None; fails = 0
    print(f"animals: {len(herd)} animals moving ({srv})", flush=True)
    while run[0]:
        # time step: simulation time while /clock is fresh, otherwise the wall clock (e.g. after the mission)
        w = time.monotonic(); fresh = CLOCK["t"] is not None and w - CLOCK["wall"] < 0.5
        dt = (CLOCK["t"] - t_clock) if (fresh and t_clock is not None) else (w - t_prev)
        dt = float(np.clip(dt, 0.0, 0.2)); t += dt; t_prev = w; t_clock = CLOCK["t"] if fresh else None
        pv = Pose_V()
        for h in herd:
            h.step(t, dt, groups[h.a["herd"]])
            for part, (p, R) in part_poses(h.a, h.st).items():
                m = pv.pose.add(); m.name = f"{h.a['name']}_{part}"
                m.position.x, m.position.y, m.position.z = (float(v) for v in p)
                q = rot2quat(R); m.orientation.w, m.orientation.x, m.orientation.y, m.orientation.z = (float(v) for v in q)
        ok, _ = node.request(srv, pv, Pose_V, Boolean, 300)
        fails = 0 if ok else fails + 1
        if fails == 1 or fails % 100 == 0 and fails:
            print("animals: set_pose_vector not answered (is the world running?)", flush=True)
        time.sleep(max(0.0, 1.0 / RATE - (time.monotonic() - w)))


if __name__ == "__main__":
    main()
