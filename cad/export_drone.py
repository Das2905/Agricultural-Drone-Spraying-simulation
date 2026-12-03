"""Export the final hexacopter STEP into simulation data.

Outputs (SI units, body frame FLU: x forward, y left, z up, origin = CAD origin):
  cad/drone_mesh.npz   visual meshes grouped by colour (vertices m, triangles)
  cad/drone.json       mass, CoG, inertia tensor, rotor/nozzle/camera/skid geometry

Run with a Python that has CadQuery/OCP and the STEP reader helper (common/stepx.py of the mechanical-design repo):
  PORTFOLIO_MECH=~/portfolio_mech ~/portfolio_mech/.venv/bin/python cad/export_drone.py path/to/drone.step
The outputs are committed, so this is only needed after the CAD changes.
"""
import json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.expanduser(os.environ.get("PORTFOLIO_MECH", "~/portfolio_mech")))
from common.stepx import read_parts
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp

STEP = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("AGRI_STEP", "Agricultural_Hexacopter_Sprayer.step")
HERE = os.path.dirname(os.path.abspath(__file__))

# densities g/cm3 -- same assignment as the portfolio mass budget (hexa/hexa.py)
CF, AL, ST, PL = 1.55, 2.70, 7.85, 1.15
DENS = {
    "frame_bottom_plate": CF, "frame_top_plate": CF, "arm_tube": CF, "gusset_rib": CF, "gear_leg": CF, "skid_tube": CF,
    "gear_brace": CF, "spray_boom": CF, "boom_strut": CF, "gps_mast": CF, "battery_tray": CF, "liquid_subtray": CF,
    "standoff": AL, "arm_clamp": AL, "motor_mount": AL, "skid_end": AL, "gear_bracket": AL, "tank_side_bracket": AL,
    "boom_clamp": AL, "qr_latch": AL, "nozzle_bracket": AL, "gimbal_mount_plate": AL, "gimbal_arm": AL, "gimbal_pivot": AL,
    "gimbal_yoke": AL, "manifold": AL, "subtray_standoff": AL,
    "motor": 4.0, "propeller": 1.4, "esc": 2.0, "battery": 2.2, "flight_controller": 1.5, "pump_controller": 1.5,
    "flow_control_module": 1.5, "gps_module": 1.5, "pump": 2.0, "pump_head": 1.5, "pressure_regulator": 2.5, "filter": 1.2,
    "flow_meter": 2.0, "camera_body": 1.5, "camera_lens": 2.0,
}

# visual groups -> RGB
COLOR = {
    "carbon": (0.13, 0.135, 0.15), "alu": (0.70, 0.72, 0.75), "motor": (0.22, 0.23, 0.25), "prop": (0.08, 0.08, 0.09),
    "tank": (0.93, 0.93, 0.90), "cap": (0.95, 0.45, 0.05), "battery": (0.17, 0.30, 0.50), "hose": (0.78, 0.84, 0.88),
    "nozzle": (1.0, 0.45, 0.0), "elec": (0.20, 0.24, 0.27), "gps": (0.92, 0.93, 0.94), "camera": (0.10, 0.10, 0.10),
    "steel": (0.55, 0.56, 0.58), "plastic": (0.33, 0.40, 0.45), "pump": (0.15, 0.45, 0.30),
}


def vis_group(base):
    if base == "propeller": return "prop"
    if base == "motor": return "motor"
    if base == "tank_HDPE": return "tank"
    if base in ("tank_cap", "reg_knob", "filter_cap"): return "cap"
    if base == "battery": return "battery"
    if base.startswith("hose"): return "hose"
    if base.startswith("nozzle_tip") or base == "nozzle_body": return "nozzle"
    if base in ("gps_module",): return "gps"
    if base.startswith("camera"): return "camera"
    if base in ("pump", "pump_head", "flow_meter", "pressure_regulator", "filter"): return "pump"
    if base in ("esc", "flight_controller", "fc_cover", "pump_controller", "flow_control_module", "antenna"): return "elec"
    if "bolt" in base or base == "qr_pin": return "steel"
    d = DENS.get(base)
    if d == CF: return "carbon"
    if d == AL: return "alu"
    return "plastic"


def vol_props(shape):
    g = GProp_GProps(); BRepGProp.VolumeProperties_s(shape.wrapped, g)
    c = g.CentreOfMass(); M = g.MatrixOfInertia()
    I = np.array([[M.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)])
    return g.Mass(), np.array([c.X(), c.Y(), c.Z()]), I   # mm3, mm, mm5 (density 1, about CoG)


parts = read_parts(STEP)
print(len(parts), "solids")

m_tot = 0.0; S1 = np.zeros(3); I_o = np.zeros((3, 3))   # inertia about the CAD origin, kg m2
meshes = {k: ([], []) for k in COLOR}; nvert = {k: 0 for k in COLOR}
geo = {}
for name, s in parts:
    base = re.sub(r"_\d+(#\d+)?$", "", name)
    V, c, Ic = vol_props(s)
    if base == "tank_HDPE":
        rho = None
    elif "bolt" in base or base == "qr_pin":
        rho = ST
    else:
        rho = DENS.get(base, PL)
    if rho is not None:
        m = V * 1e-9 * rho * 1e3                 # kg
        cm = c * 1e-3
        Icg = Ic * 1e-15 * rho * 1e3              # kg m2
        I_o += Icg + m * (np.dot(cm, cm) * np.eye(3) - np.outer(cm, cm))
        m_tot += m; S1 += m * cm
    else:  # HDPE shell 3 mm: area x t, treated as a thin box shell at the tank centre
        A = s.Area() * 1e-6; m = A * 3e-3 * 950
        bb = s.BoundingBox(); cm = c * 1e-3
        a, b, h = bb.xlen * 1e-3, bb.ylen * 1e-3, bb.zlen * 1e-3
        Icg = m / 12 * np.diag([b * b + h * h, a * a + h * h, a * a + b * b]) * 1.6  # shell ~ thin-walled factor
        I_o += Icg + m * (np.dot(cm, cm) * np.eye(3) - np.outer(cm, cm))
        m_tot += m; S1 += m * cm
        geo["tank_bb"] = [bb.xmin * 1e-3, bb.xmax * 1e-3, bb.ymin * 1e-3, bb.ymax * 1e-3, bb.zmin * 1e-3, bb.zmax * 1e-3]
    if base in ("motor", "propeller", "nozzle_tip", "camera_lens", "skid_end", "skid_tube"):
        geo.setdefault(base, []).append((name, (c * 1e-3).tolist(), [s.BoundingBox().zmin * 1e-3, s.BoundingBox().zmax * 1e-3]))
    # visual mesh
    grp = vis_group(base)
    tol = 0.6 if grp not in ("steel",) else 1.5
    vs, ts = s.tessellate(tol, 0.35)
    if not ts:
        continue
    v = np.array([[p.x, p.y, p.z] for p in vs]) * 1e-3
    t = np.array(ts, dtype=np.int64)
    key = grp
    if base == "propeller":  # keep props separate so they can spin / be replaced by blur discs
        key = name
        meshes.setdefault(key, ([], []))
        nvert.setdefault(key, 0)
    meshes[key][0].append(v); meshes[key][1].append(t + nvert[key]); nvert[key] += len(v)

cg = S1 / m_tot
J = I_o - m_tot * (np.dot(cg, cg) * np.eye(3) - np.outer(cg, cg))  # about CoG

out = {}
for k, (vl, tl) in meshes.items():
    if not vl:
        continue
    out[f"{k}__v"] = np.vstack(vl).astype(np.float32); out[f"{k}__t"] = np.vstack(tl).astype(np.int32)
np.savez_compressed(f"{HERE}/drone_mesh.npz", **out)

mot = sorted(geo["motor"], key=lambda r: r[0]); props = sorted(geo["propeller"], key=lambda r: r[0])
noz = sorted(geo["nozzle_tip"], key=lambda r: r[0])
skid_z = min(r[2][0] for r in geo["skid_tube"])
skid_pts = [[x, y, skid_z] for x in (-0.19, 0.33) for y in (-0.2, 0.2)]
info = dict(
    source=os.path.basename(STEP), n_solids=len(parts), frame="FLU body frame, origin = CAD origin (bottom plate centre)",
    mass_dry_kg=m_tot, cg_dry_m=cg.tolist(), J_dry_kgm2=J.tolist(),
    rotors=[dict(name=p[0], pos=[p[1][0], p[1][1], p[2][1]]) for p in props],
    motors=[dict(name=m[0], pos=m[1]) for m in mot],
    prop_radius_m=0.184,
    nozzles=[dict(name=n[0], pos=n[1]) for n in noz],
    camera_pos_m=sorted(geo["camera_lens"], key=lambda r: r[0])[0][1],
    skid_contacts_m=skid_pts, tank_bb_m=geo["tank_bb"],
    colors={k: COLOR.get(k, COLOR["prop"]) for k in meshes if meshes[k][0]},
    tris={k: int(len(np.vstack(tl))) for k, (vl, tl) in meshes.items() if tl},
)
json.dump(info, open(f"{HERE}/drone.json", "w"), indent=1)
print(json.dumps({k: info[k] for k in ("mass_dry_kg", "cg_dry_m", "J_dry_kgm2", "camera_pos_m")}, indent=1))
print("triangles", sum(info["tris"].values()))
