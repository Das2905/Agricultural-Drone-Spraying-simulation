"""Generate the Gazebo world, field model and hexacopter model from the project data.

Inputs : cad/drone.json, cad/drone_mesh.npz (CAD export), out/field_tex.npy + out/field_plants.npz (sim/field.py)
Outputs: gazebo/models/agri_hexacopter/   CAD meshes, 6 rotor links + motor models (driven by PX4), camera,
                                          6 spray nozzles, IMU / baro / mag / GNSS for PX4's gz_bridge
         gazebo/models/agri_field/        1 cm/px ground texture, 3D crop plants, tree line
         gazebo/models/german_farm/       farmyard, animals, pond, pasture, countryside (gazebo/farm.py)
         gazebo/worlds/agri_field.sdf     physics, wind, sun, sensor systems, geodetic origin, GUI layout
         gazebo/px4/4101_gz_agri_hexacopter   PX4 airframe (geometry, thrust model, gains) from the same CAD numbers

Run with the Gazebo Python env:  .venv-gz/bin/python gazebo/build_world.py
"""
import os, sys, struct
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "sim"))
from params import *                      # noqa: E402,F403  (field, vehicle, mission parameters)
from planner import build_mission         # noqa: E402

MODELS = os.path.join(HERE, "models")
DRONE_DIR = os.path.join(MODELS, "agri_hexacopter")
FIELD_DIR = os.path.join(MODELS, "agri_field")
WORLD_DIR = os.path.join(HERE, "worlds")
for d in (f"{DRONE_DIR}/meshes", f"{DRONE_DIR}/materials/textures", f"{FIELD_DIR}/meshes",
          f"{FIELD_DIR}/materials/textures", WORLD_DIR):
    os.makedirs(d, exist_ok=True)

MODEL = "agri_hexacopter"
SAFETY_PITCH, SAFETY_HFOV = np.radians(15.0), np.radians(90.0)   # forward safety camera (people detection)
WORLD = "agri_field"
rng = np.random.default_rng(SEED)
f3 = lambda v: " ".join(f"{float(x):.6g}" for x in v)


def mass_props(L):
    """Mass, CoG and inertia (about the CoG) with L litres in the tank (same model as sim/run.py)."""
    bb = TANK_BB; ax, ay = bb[1] - bb[0] - 0.006, bb[3] - bb[2] - 0.006
    m_l = L * RHO_LIQ; h = L / 1000 / (ax * ay)
    c_l = np.array([(bb[0] + bb[1]) / 2, (bb[2] + bb[3]) / 2, bb[4] + 0.003 + h / 2])
    m = M_DRY + m_l
    cg = (M_DRY * CG_DRY + m_l * c_l) / m

    def par(mm, c):
        d = c - cg
        return mm * (d @ d * np.eye(3) - np.outer(d, d))
    Jl = m_l / 12 * np.diag([ay ** 2 + h ** 2, ax ** 2 + h ** 2, ax ** 2 + ay ** 2])
    return m, cg, J_DRY + par(M_DRY, CG_DRY) + Jl + par(m_l, c_l)


def write_obj_smooth(path, V, T, crease_deg=40.0):
    """Mesh as OBJ with smooth vertex normals: each corner averages the normals of the faces around its vertex that
    are within crease_deg of its own face (curved parts look round, sharp edges stay sharp)."""
    V = np.asarray(V, float); T = np.asarray(T, int)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])          # area-weighted face normals
    fu = fn / (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-15)
    inc = [[] for _ in range(len(V))]
    for f, tri in enumerate(T):
        for v in tri:
            inc[v].append(f)
    cos_c = np.cos(np.radians(crease_deg)); N = np.zeros((len(T), 3, 3))
    for f, tri in enumerate(T):
        for j, v in enumerate(tri):
            g = np.array(inc[v]); g = g[fu[g] @ fu[f] > cos_c]
            n = fn[g].sum(0); N[f, j] = n / (np.linalg.norm(n) + 1e-15)
    with open(path, "w") as fo:
        fo.write("".join(f"v {a:.5f} {b:.5f} {c:.5f}\n" for a, b, c in V))
        fo.write("".join(f"vn {a:.4f} {b:.4f} {c:.4f}\n" for a, b, c in N.reshape(-1, 3)))
        fo.write("".join(f"f {a + 1}//{3 * f + 1} {b + 1}//{3 * f + 2} {c + 1}//{3 * f + 3}\n" for f, (a, b, c) in enumerate(T)))


# PBR look of the drone's parts: (metalness, roughness)
DRONE_PBR = {"alu": (0.9, 0.32), "steel": (0.9, 0.25), "motor": (0.65, 0.38), "carbon": (0.15, 0.3), "gps": (0.0, 0.3),
             "cap": (0.0, 0.35), "plastic": (0.0, 0.4), "tank": (0.0, 0.3), "battery": (0.0, 0.45), "camera": (0.1, 0.2),
             "hose": (0.0, 0.25), "nozzle": (0.0, 0.45), "pump": (0.3, 0.45), "elec": (0.2, 0.5)}


def write_stl(path, V, T):
    tri = V[T]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    with open(path, "wb") as f:
        f.write(b"agri_hexacopter".ljust(80, b" ")); f.write(struct.pack("<I", len(T)))
        rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        rec["n"] = n; rec["v"] = tri
        f.write(rec.tobytes())


# =============================================================================================== hexacopter
m_tot, cg, J = mass_props(TANK_L0)
M_ROTOR = 0.06
mesh = np.load(os.path.join(ROOT, "cad", "drone_mesh.npz"))
groups = sorted({k[:-3] for k in mesh.files})
OMEGA_HOVER = np.sqrt(m_tot * g / (6 * K_T))
ROTOR_DRAG = C_ROT_DRAG / OMEGA_HOVER          # motor model: F_drag = -omega * mu * v_perp

visuals = []
for gname in groups:
    if gname.startswith("propeller_"):
        continue
    write_obj_smooth(f"{DRONE_DIR}/meshes/{gname}.obj", mesh[gname + "__v"], mesh[gname + "__t"])
    c = DRONE["colors"].get(gname, (0.1, 0.1, 0.1))
    spec = 0.6 if gname in ("alu", "steel", "gps") else 0.2
    met, rough = DRONE_PBR.get(gname, (0.0, 0.5))
    visuals.append(f"""
      <visual name="{gname}">
        <pose>{f3(-cg)} 0 0 0</pose>
        <geometry><mesh><uri>model://{MODEL}/meshes/{gname}.obj</uri></mesh></geometry>
        <material><ambient>{f3(c)} 1</ambient><diffuse>{f3(c)} 1</diffuse><specular>{spec} {spec} {spec} 1</specular>
          <pbr><metal><metalness>{met}</metalness><roughness>{rough}</roughness></metal></pbr></material>
      </visual>""")

rotor_links, rotor_joints, motor_plugins = [], [], []
for i, pos in enumerate(ROTOR_POS):
    gname = f"propeller_{i + 1}"
    write_obj_smooth(f"{DRONE_DIR}/meshes/{gname}.obj", mesh[gname + "__v"] - pos, mesh[gname + "__t"], 30.0)
    ccw = SPIN[i] > 0
    rel = pos - cg
    rotor_links.append(f"""
    <link name="rotor_{i}">
      <pose relative_to="base_link">{f3(rel)} 0 0 0</pose>
      <inertial><mass>{M_ROTOR}</mass>
        <inertia><ixx>2e-4</ixx><iyy>2e-4</iyy><izz>4e-4</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
      <visual name="prop"><geometry><mesh><uri>model://{MODEL}/meshes/{gname}.obj</uri></mesh></geometry>
        <material><ambient>0.08 0.08 0.09 1</ambient><diffuse>0.08 0.08 0.09 1</diffuse><specular>0.3 0.3 0.3 1</specular>
          <pbr><metal><metalness>0.1</metalness><roughness>0.28</roughness></metal></pbr></material>
      </visual>
    </link>""")
    rotor_joints.append(f"""
    <joint name="rotor_{i}_joint" type="revolute">
      <parent>base_link</parent><child>rotor_{i}</child>
      <axis><xyz>0 0 1</xyz><limit><lower>-1e16</lower><upper>1e16</upper></limit></axis>
    </joint>""")
    motor_plugins.append(f"""
    <plugin filename="gz-sim-multicopter-motor-model-system" name="gz::sim::systems::MulticopterMotorModel">
      <robotNamespace>{MODEL}</robotNamespace>
      <jointName>rotor_{i}_joint</jointName>
      <linkName>rotor_{i}</linkName>
      <turningDirection>{"ccw" if ccw else "cw"}</turningDirection>
      <timeConstantUp>{TAU_MOTOR}</timeConstantUp>
      <timeConstantDown>{TAU_MOTOR * 1.4}</timeConstantDown>
      <maxRotVelocity>{W_MAX:.2f}</maxRotVelocity>
      <motorConstant>{K_T:.6e}</motorConstant>
      <momentConstant>{K_Q / K_T:.5f}</momentConstant>
      <commandSubTopic>command/motor_speed</commandSubTopic>
      <actuator_number>{i}</actuator_number>
      <rotorDragCoefficient>{ROTOR_DRAG:.4e}</rotorDragCoefficient>
      <rollingMomentCoefficient>1e-06</rollingMomentCoefficient>
      <motorSpeedPubTopic>motor_speed/{i}</motorSpeedPubTopic>
      <rotorVelocitySlowdownSim>10</rotorVelocitySlowdownSim>
      <motorType>velocity</motorType>
    </plugin>""")

# landing skids: two bars through the CAD skid contact points
skid_col = []
xs_, ys_ = SKID_PTS[:, 0], SKID_PTS[:, 1]
for k, yy in enumerate(sorted(set(np.round(ys_, 4)))):
    x0, x1 = xs_.min(), xs_.max()
    c = np.array([(x0 + x1) / 2, yy, SKID_PTS[0, 2] + 0.015]) - cg
    skid_col.append(f"""
      <collision name="skid_{k}">
        <pose>{f3(c)} 0 0 0</pose>
        <geometry><box><size>{x1 - x0 + 0.06:.3f} 0.03 0.03</size></box></geometry>
        <surface><friction><ode><mu>0.8</mu><mu2>0.8</mu2></ode></friction>
          <contact><ode><kp>2e5</kp><kd>2e3</kd></ode></contact></surface>
      </collision>""")
body_c = np.array([0.0, 0.0, 0.12]) - cg
skid_col.append(f"""
      <collision name="body"><pose>{f3(body_c)} 0 0 0</pose>
        <geometry><box><size>0.9 0.9 0.4</size></box></geometry></collision>""")

# spray nozzles: particle emitters pointing down (emitter +x = world -z), flat fan across the boom
spray_png = np.zeros((64, 64, 4), np.uint8)
yy, xx = np.mgrid[0:64, 0:64]
rr = np.hypot(xx - 31.5, yy - 31.5) / 31.5
spray_png[..., :3] = 255
spray_png[..., 3] = (np.clip(1 - rr, 0, 1) ** 2.0 * 150).astype(np.uint8)   # faint droplet: ogre2 ignores color_start/end
cv2.imwrite(f"{DRONE_DIR}/materials/textures/spray.png", spray_png)
# Each nozzle's droplets spread ~1.25 m to each side (SPRAY_FAN_K x height, the deposition model), so the six
# nozzles together cover the whole lane. The visible spray shows that swath: every nozzle is a fan of FAN_JETS jets
# angled outwards, aimed at its sixth of the lane (nozzles in order across the boom), so the fans meet at the ground.
_, _info = build_mission([HOME[0], HOME[1], 0.0])
SWATH, H_SPRAY, FAN_JETS, JET_V = _info["spacing"], _info["h_noz"], 3, 4.1


def rpy_of(R_):
    """SDF roll-pitch-yaw (R = Rz(yaw) Ry(pitch) Rx(roll)) of a rotation matrix."""
    return np.arctan2(R_[2, 1], R_[2, 2]), -np.arcsin(np.clip(R_[2, 0], -1, 1)), np.arctan2(R_[1, 0], R_[0, 0])


R_DOWN = np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]])          # emitter +x -> body -z
emitters = []
order = np.argsort(NOZZLE_POS[:, 1])
for rank, k in enumerate(order):
    pos = NOZZLE_POS[k]
    band0 = -SWATH / 2 + rank * SWATH / 6
    for j in range(FAN_JETS):
        aim = band0 + (j + 0.5) * SWATH / 6 / FAN_JETS             # lateral point on the ground (body y)
        th = np.arctan2(aim - pos[1], H_SPRAY)                     # tilt across the boom
        c_, s_ = np.cos(th), np.sin(th)
        R_e = np.array([[1, 0, 0], [0, c_, -s_], [0, s_, c_]]) @ R_DOWN
        r_, p_, y_ = rpy_of(R_e)
        life = H_SPRAY / np.cos(th) / JET_V + 0.03
        name = f"nozzle_{k}" if j == 0 else f"nozzle_{k}_{j}"
        emitters.append(f"""
      <particle_emitter name="{name}" type="box">
        <pose>{f3(pos - cg)} {r_:.5f} {p_:.5f} {y_:.5f}</pose>
        <emitting>false</emitting>
        <size>0.02 {SWATH / 6 / FAN_JETS * 0.8:.3f} 0.02</size>
        <particle_size>0.04 0.04 0.04</particle_size>
        <lifetime>{life:.3f}</lifetime>
        <rate>110</rate>
        <min_velocity>3.6</min_velocity>
        <max_velocity>4.6</max_velocity>
        <scale_rate>0.3</scale_rate>
        <color_start>0.86 0.94 1.0 0.85</color_start>
        <color_end>0.86 0.94 1.0 0.0</color_end>
        <material>
          <diffuse>0.9 0.95 1 0.55</diffuse><specular>0.1 0.1 0.1 1</specular>
          <pbr><metal><albedo_map>model://{MODEL}/materials/textures/spray.png</albedo_map></metal></pbr>
        </material>
      </particle_emitter>""")

cam_rel = CAM_POS - cg
Jd = np.diag(J)
drone_sdf = f"""<?xml version="1.0"?>
<!-- Generated by gazebo/build_world.py from cad/drone.json + cad/drone_mesh.npz. Do not edit by hand. -->
<sdf version="1.9">
  <model name="{MODEL}">
    <!-- model frame = CAD origin (bottom plate centre, FLU); base_link origin = CoG with a full 15 L tank -->
    <link name="base_link">
      <pose>{f3(cg)} 0 0 0</pose>
      <enable_wind>true</enable_wind>
      <inertial>
        <mass>{m_tot - 6 * M_ROTOR:.4f}</mass>
        <inertia><ixx>{J[0, 0]:.5f}</ixx><iyy>{J[1, 1]:.5f}</iyy><izz>{J[2, 2]:.5f}</izz>
          <ixy>{J[0, 1]:.6f}</ixy><ixz>{J[0, 2]:.6f}</ixz><iyz>{J[1, 2]:.6f}</iyz></inertia>
      </inertial>{''.join(visuals)}{''.join(skid_col)}
      <sensor name="crop_camera" type="camera">
        <pose>{f3(cam_rel)} 0 {CAM_PITCH:.5f} 0</pose>
        <always_on>1</always_on>
        <update_rate>{VISION_RATE}</update_rate>
        <visualize>false</visualize>
        <topic>agri/camera</topic>
        <camera>
          <horizontal_fov>{CAM_HFOV:.5f}</horizontal_fov>
          <image><width>{CAM_W}</width><height>{CAM_H}</height><format>R8G8B8</format></image>
          <clip><near>0.05</near><far>200</far></clip>
          <noise><type>gaussian</type><mean>0</mean><stddev>0.008</stddev></noise>
        </camera>
      </sensor>
      <sensor name="safety_camera" type="camera">
        <!-- forward-looking camera for people in the flight path (15 deg down, 90 deg HFOV): sees 15-20 m ahead -->
        <pose>{f3(cam_rel + np.array([0.05, 0.0, 0.04]))} 0 {SAFETY_PITCH:.5f} 0</pose>
        <always_on>1</always_on>
        <update_rate>{VISION_RATE}</update_rate>
        <visualize>false</visualize>
        <topic>agri/safety_camera</topic>
        <camera>
          <horizontal_fov>{SAFETY_HFOV:.5f}</horizontal_fov>
          <image><width>{CAM_W}</width><height>{CAM_H}</height><format>R8G8B8</format></image>
          <clip><near>0.05</near><far>200</far></clip>
          <noise><type>gaussian</type><mean>0</mean><stddev>0.008</stddev></noise>
        </camera>
      </sensor>
      <sensor name="safety_depth" type="depth_camera">
        <!-- forward depth camera, same view as the safety camera: ANY obstacle in the flight path, not only people -->
        <pose>{f3(cam_rel + np.array([0.05, 0.0, 0.04]))} 0 {SAFETY_PITCH:.5f} 0</pose>
        <always_on>1</always_on>
        <update_rate>{VISION_RATE}</update_rate>
        <visualize>false</visualize>
        <topic>agri/safety_depth</topic>
        <camera>
          <horizontal_fov>{SAFETY_HFOV:.5f}</horizontal_fov>
          <image><width>160</width><height>90</height><format>R_FLOAT32</format></image>
          <clip><near>0.2</near><far>30</far></clip>
        </camera>
      </sensor>{''.join(emitters)}
    </link>
{''.join(rotor_links)}
{''.join(rotor_joints)}
{''.join(motor_plugins)}
    <plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
      <dimensions>3</dimensions>
      <odom_publish_frequency>100</odom_publish_frequency>
      <odom_topic>/model/{MODEL}/odometry</odom_topic>
    </plugin>
  </model>
</sdf>
"""
print(f"drone: m={m_tot:.2f} kg, cg={np.round(cg, 4)}, J=diag{np.round(Jd, 3)}, hover {OMEGA_HOVER:.0f} rad/s "
      f"({OMEGA_HOVER / W_MAX * 100:.0f}% of max), T/W={6 * T_MAX / (m_tot * g):.2f}")

# ---------------------------------------------------------------------------------- PX4 sensors
# PX4 SITL flies the drone: it drives the six motor models through gz_bridge and reads these sensors
# (names fixed by gz_bridge, as in PX4's x500 model). There is no Gazebo flight controller in the model.
px4_sensors = """
      <sensor name="imu_sensor" type="imu">
        <gz_frame_id>base_link</gz_frame_id><always_on>1</always_on><update_rate>250</update_rate>
        <imu>
          <angular_velocity>
            <x><noise type="gaussian"><mean>0</mean><stddev>0.0008726646</stddev></noise></x>
            <y><noise type="gaussian"><mean>0</mean><stddev>0.0008726646</stddev></noise></y>
            <z><noise type="gaussian"><mean>0</mean><stddev>0.0008726646</stddev></noise></z>
          </angular_velocity>
          <linear_acceleration>
            <x><noise type="gaussian"><mean>0</mean><stddev>0.00637</stddev></noise></x>
            <y><noise type="gaussian"><mean>0</mean><stddev>0.00637</stddev></noise></y>
            <z><noise type="gaussian"><mean>0</mean><stddev>0.00686</stddev></noise></z>
          </linear_acceleration>
        </imu>
      </sensor>
      <sensor name="air_pressure_sensor" type="air_pressure">
        <gz_frame_id>base_link</gz_frame_id><always_on>1</always_on><update_rate>50</update_rate>
        <air_pressure><pressure><noise type="gaussian"><mean>0</mean><stddev>3</stddev></noise></pressure></air_pressure>
      </sensor>
      <sensor name="magnetometer_sensor" type="magnetometer">
        <gz_frame_id>base_link</gz_frame_id><always_on>1</always_on><update_rate>100</update_rate>
        <magnetometer>
          <x><noise type="gaussian"><stddev>3e-7</stddev></noise></x>
          <y><noise type="gaussian"><stddev>3e-7</stddev></noise></y>
          <z><noise type="gaussian"><stddev>3e-7</stddev></noise></z>
        </magnetometer>
      </sensor>
      <sensor name="navsat_sensor" type="navsat">
        <gz_frame_id>base_link</gz_frame_id><always_on>1</always_on><update_rate>30</update_rate>
      </sensor>"""
k = drone_sdf.index("      </sensor>") + len("      </sensor>")
drone_sdf = drone_sdf[:k] + px4_sensors + drone_sdf[k:]
open(f"{DRONE_DIR}/model.sdf", "w").write(drone_sdf)
open(f"{DRONE_DIR}/model.config", "w").write(f"""<?xml version="1.0"?>
<model><name>{MODEL}</name><version>1.0</version><sdf version="1.9">model.sdf</sdf>
  <description>15 L hexacopter sprayer built from the CAD assembly, flown by PX4 SITL: 6 motor-model rotors, crop camera,
  6 spray nozzles, IMU, baro, mag and GNSS.</description>
</model>
""")

# PX4 airframe (control allocation geometry, motor scaling, gains) from the same CAD numbers
EC_MIN = 100.0                                      # idle rotor speed, rad/s
u_h = (OMEGA_HOVER - EC_MIN) / (W_MAX - EC_MIN)     # hover command
thr_hover = (OMEGA_HOVER / W_MAX) ** 2              # hover thrust fraction
# thrust ~ (EC_MIN + (W_MAX-EC_MIN) u)^2: best fit of PX4's  T = f u^2 + (1-f) u  thrust model
uu = np.linspace(0, 1, 101); tt = ((EC_MIN + (W_MAX - EC_MIN) * uu) / W_MAX) ** 2
thr_fac = float(np.clip(np.linalg.lstsq((uu ** 2 - uu)[:, None], tt - uu, rcond=None)[0][0], 0, 1))
# PX4's rate-loop gains are in normalised torque: scale the x500 defaults by its authority/inertia ratio
X500_ALPHA = 8.54858e-6 * 1000 ** 2 / 0.02167       # max rotor thrust / Jxx of PX4's x500
K_AUTH = X500_ALPHA / (T_MAX / Jd[0]) * 0.75         # 0.75: our motors are 2-4x slower than the x500's
air = [f"""#!/bin/sh
#
# @name Agricultural hexacopter sprayer (Gazebo)
#
# @type Hexarotor x
#
# Generated by agri_drone_sim/gazebo/build_world.py from cad/drone.json: do not edit by hand.
# Take-off mass {m_tot:.1f} kg, 6 x {T_MAX / g:.1f} kgf, hover at {thr_hover * 100:.0f} % thrust.

. ${{R}}etc/init.d/rc.mc_defaults

PX4_SIMULATOR=${{PX4_SIMULATOR:=gz}}
PX4_GZ_WORLD=${{PX4_GZ_WORLD:=agri_field}}

param set-default SIM_GZ_EN 1
param set-default CA_AIRFRAME 0
param set-default CA_ROTOR_COUNT 6
"""]
for i, pos in enumerate(ROTOR_POS):
    rel = pos - cg                                 # FLU about the CoG -> FRD
    air.append(f"param set-default CA_ROTOR{i}_PX {rel[0]:.4f}\nparam set-default CA_ROTOR{i}_PY {-rel[1]:.4f}\n"
               f"param set-default CA_ROTOR{i}_PZ {-rel[2]:.4f}\nparam set-default CA_ROTOR{i}_KM {K_Q / K_T * (1 if SPIN[i] > 0 else -1):.4f}\n")
for i in range(6):
    air.append(f"param set-default SIM_GZ_EC_FUNC{i + 1} {101 + i}\nparam set-default SIM_GZ_EC_MIN{i + 1} {EC_MIN:.0f}\n"
               f"param set-default SIM_GZ_EC_MAX{i + 1} {W_MAX:.0f}\n")
air.append(f"""
# thrust model and hover
param set-default THR_MDL_FAC {thr_fac:.2f}
param set-default MPC_THR_HOVER {thr_hover:.2f}

# rate loop (x500 defaults x {K_AUTH:.2f} for the lower control authority per unit inertia)
param set-default MC_ROLLRATE_P {0.15 * K_AUTH:.3f}
param set-default MC_ROLLRATE_I {0.2 * K_AUTH:.3f}
param set-default MC_ROLLRATE_D {0.003 * K_AUTH:.4f}
param set-default MC_PITCHRATE_P {0.15 * K_AUTH:.3f}
param set-default MC_PITCHRATE_I {0.2 * K_AUTH:.3f}
param set-default MC_PITCHRATE_D {0.003 * K_AUTH:.4f}
param set-default MC_ROLL_P 5.0
param set-default MC_PITCH_P 5.0

# flight envelope of a loaded sprayer
param set-default MPC_TILTMAX_AIR 30
param set-default MPC_XY_VEL_MAX 8
param set-default MPC_XY_CRUISE {V_TRANSIT}
param set-default MPC_ACC_HOR {A_MAX + 1:.1f}
param set-default MPC_ACC_HOR_MAX 4
param set-default MPC_Z_VEL_MAX_UP 2
param set-default MPC_Z_VEL_MAX_DN 1.5
param set-default MPC_Z_V_AUTO_UP {V_CLIMB}
param set-default MPC_Z_V_AUTO_DN {V_DESC}
param set-default MPC_VEL_MANUAL 8
param set-default MPC_TKO_SPEED {V_CLIMB}
param set-default MPC_LAND_SPEED {V_LAND + 0.15:.2f}

# mission: take-off to transit height, return home at the same height, land, disarm
param set-default MIS_TAKEOFF_ALT {ALT_TRANSIT + SKID_PTS[0, 2]:.2f}
param set-default RTL_RETURN_ALT {ALT_TRANSIT + SKID_PTS[0, 2]:.2f}
param set-default RTL_DESCEND_ALT {ALT_TRANSIT + SKID_PTS[0, 2]:.2f}
param set-default RTL_LAND_DELAY 0
param set-default COM_DISARM_LAND 1

# simulation: no RC; the companion computer (gazebo/mission.py) is the ground station and sends offboard setpoints
param set-default COM_RC_IN_MODE 4
param set-default NAV_DLL_ACT 0
param set-default COM_OF_LOSS_T 1.0
param set-default EKF2_DRAG_CTRL 0
""")
os.makedirs(os.path.join(HERE, "px4"), exist_ok=True)
AIRFRAME = os.path.join(HERE, "px4", "4101_gz_agri_hexacopter")
open(AIRFRAME, "w").write("".join(air))
print(f"PX4 airframe: {AIRFRAME}  (hover u={u_h:.2f}, thrust {thr_hover:.2f}, THR_MDL_FAC {thr_fac:.2f}, rate gains x{K_AUTH:.2f})")

# =============================================================================================== field
tex = np.load(os.path.join(OUT, "field_tex.npy"))                 # RGB, 1 cm/px, row 0 = north edge
cv2.imwrite(f"{FIELD_DIR}/materials/textures/field.jpg", cv2.cvtColor(tex, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
print(f"ground texture {tex.shape[1]}x{tex.shape[0]} px")
del tex

with open(f"{FIELD_DIR}/meshes/ground.obj", "w") as f:            # one quad with explicit UVs (v = 1 at the north edge)
    f.write(f"v {TEX_X0} {TEX_Y0} 0\nv {TEX_X1} {TEX_Y0} 0\nv {TEX_X1} {TEX_Y1} 0\nv {TEX_X0} {TEX_Y1} 0\n")
    f.write("vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\nf 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n")

# ---------------------------------------------------------------------------------- 3D crops and weeds
# Leaf texture atlas: horizontal = leaf base -> tip, each band (BAND px tall) = one leaf colour variant across the leaf
# width (midrib in the middle, lighter margins). Bands 0-7 outer crop leaves, 8-15 inner (younger, lighter) leaves,
# 16-19 weeds. The ground texture under each plant (sim/field.py) already holds its soft shadow.
BAND, NB = 16, 20
atlas = np.zeros((BAND * NB, 128, 3), np.float32)
uu_ = np.linspace(0, 1, 128)[None, :]; ww_ = np.linspace(-1, 1, BAND)[:, None]
lrng = np.random.default_rng(SEED + 7)
for b_ in range(NB):
    if b_ < 16:
        sh = 0.84 + 0.30 * (b_ % 8) / 7
        c0, c1 = (np.array([0.22, 0.47, 0.15]), np.array([0.16, 0.38, 0.11])) if b_ < 8 else \
                 (np.array([0.44, 0.67, 0.25]), np.array([0.36, 0.60, 0.21]))
        hue = np.array([1.0 + 0.06 * np.sin(b_ * 1.7), 1.0, 1.0 - 0.05 * np.cos(b_ * 1.3)])
    else:
        sh = 0.9 + 0.12 * (b_ - 16)
        c0, c1 = (np.array([0.46, 0.50, 0.17]), np.array([0.30, 0.34, 0.10])) if b_ < 18 else \
                 (np.array([0.18, 0.31, 0.12]), np.array([0.12, 0.24, 0.09]))
        hue = np.ones(3)
    col = (c0[None, None] * (1 - uu_[..., None]) + c1[None, None] * uu_[..., None]) * sh * hue
    col = col * (1 + 0.10 * np.abs(ww_)[..., None])                                   # lighter margins
    col = col * (1 + 0.04 * lrng.standard_normal((BAND, 128, 1)))                     # leaf texture
    if b_ < 16:
        rib = np.exp(-(ww_ / 0.13) ** 2)[..., None] * (1 - 0.6 * uu_[..., None])      # midrib
        col = col * (1 - rib) + np.array([0.62, 0.78, 0.45]) * sh * rib
        for v_ in (-0.5, 0.5):                                                         # side veins
            col = col * (1 - 0.08 * np.exp(-((ww_ - v_ * np.sin(uu_ * 9)) / 0.08) ** 2)[..., None])
    atlas[b_ * BAND:(b_ + 1) * BAND] = col
cv2.imwrite(f"{FIELD_DIR}/materials/textures/leaf.png", cv2.cvtColor(np.clip(atlas * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))


def band_v(band, w):
    """atlas v coordinate (OBJ: 0 at the bottom) for a leaf band and an across-leaf position w in [-1, 1]"""
    return 1 - (band * BAND + 1 + (w + 1) / 2 * (BAND - 2)) / (BAND * NB)


class MeshOut:
    """Accumulates leaves as indexed triangles; normals are quantised so the OBJ stays compact."""
    def __init__(self):
        self.V, self.UV, self.N, self.F = [], [], [], []
        self.nv = 0

    def leaf(self, x, y, zb, ang, L, W, tilt, droop, cup, band, nu, nw=3):
        u = np.linspace(0, 1, nu)[:, None]; w = np.linspace(-1, 1, nw)[None, :]
        half = W * np.clip(np.sin(np.pi * np.clip(u, 0.03, 0.97)) ** 0.6, 0.12, 1.0)
        lx = L * u * np.cos(tilt) + 0 * w
        ly = w * half
        lz = zb + L * u * np.sin(tilt) - droop * L * u ** 2 + cup * W * np.abs(w) * u
        ca, sa = np.cos(ang), np.sin(ang)
        P = np.stack([x + lx * ca - ly * sa, y + lx * sa + ly * ca, lz], -1)            # nu x nw x 3
        du = np.gradient(P, axis=0); dw = np.gradient(P, axis=1)
        n = np.cross(du, dw); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
        n[n[..., 2] < 0] *= -1
        uv = np.stack([0.02 + 0.96 * np.broadcast_to(u, (nu, nw)), band_v(band, np.broadcast_to(w, (nu, nw)))], -1)
        idx = self.nv + np.arange(nu * nw).reshape(nu, nw)
        for i in range(nu - 1):
            for j in range(nw - 1):
                for tri in ((idx[i, j], idx[i + 1, j], idx[i + 1, j + 1]), (idx[i, j], idx[i + 1, j + 1], idx[i, j + 1])):
                    pa, pb, pc = (P.reshape(-1, 3)[t - self.nv] for t in tri)
                    self.F.append(tri if np.cross(pb - pa, pc - pa)[2] >= 0 else tri[::-1])   # counter-clockwise from above
        self.V.append(P.reshape(-1, 3)); self.UV.append(uv.reshape(-1, 2)); self.N.append(n.reshape(-1, 3))
        self.nv += nu * nw

    def write(self, path, header):
        V = np.vstack(self.V); UV = np.vstack(self.UV); N = np.vstack(self.N); F = np.array(self.F) + 1
        Nq = np.round(N * 20).astype(int); keys, ninv = np.unique(Nq, axis=0, return_inverse=True)
        Nu = keys / np.linalg.norm(keys, axis=1, keepdims=True)
        with open(path, "w") as f:
            f.write(header)
            f.write("".join(f"v {a:.3f} {b:.3f} {c:.3f}\n" for a, b, c in V))
            f.write("".join(f"vt {a:.3f} {b:.4f}\n" for a, b in UV))
            f.write("".join(f"vn {a:.3f} {b:.3f} {c:.3f}\n" for a, b, c in Nu))
            ni = ninv.ravel() + 1
            f.write("".join(f"f {a}/{a}/{ni[a - 1]} {b}/{b}/{ni[b - 1]} {c}/{c}/{ni[c - 1]}\n" for a, b, c in F))
        return len(F)


plants = np.load(os.path.join(OUT, "field_plants.npz"))["plants"]
crop = plants[plants[:, 5] == 0]; weeds = plants[plants[:, 5] == 1]
crops_m = MeshOut()
for x, y, r, rot, sh, _ in crop:                   # lettuce-like rosette: 6 spreading outer leaves + 4 cupped inner leaves
    band = int(np.clip((sh - 0.85) / 0.27, 0, 0.999) * 8)
    jit = np.random.default_rng(int(x * 1000) ^ int(y * 1000))
    for k in range(6):
        crops_m.leaf(x, y, 0.015, rot + k * np.pi / 3 + jit.normal(0, 0.12), r * jit.uniform(0.95, 1.08), r * 0.46,
                     np.radians(jit.uniform(18, 30)), 0.32, 0.30, band, 4)
    for k in range(4):
        crops_m.leaf(x, y, 0.03, rot + np.pi / 6 + k * np.pi / 2 + jit.normal(0, 0.15), r * 0.62, r * 0.36,
                     np.radians(jit.uniform(45, 60)), 0.25, 0.45, 8 + band, 3)
ntri = crops_m.write(f"{FIELD_DIR}/meshes/crops.obj", "# crop plants generated from out/field_plants.npz\n")
print(f"crop mesh: {len(crop)} plants, {ntri} triangles")
weeds_m = MeshOut()
for x, y, r, rot, sh, _ in weeds:                  # weeds: tufts of narrow blades (grass weeds) or small dark rosettes
    jit = np.random.default_rng(int(x * 997) ^ int(y * 991))
    if jit.random() < 0.6:
        for k in range(int(jit.integers(5, 8))):
            weeds_m.leaf(x, y, 0.005, rot + k * 2 * np.pi / 6 + jit.normal(0, 0.3), r * jit.uniform(2.2, 3.2), r * 0.22,
                         np.radians(jit.uniform(50, 78)), 0.45, 0.0, 16 + int(jit.integers(0, 2)), 3, 2)
    else:
        for k in range(5):
            weeds_m.leaf(x, y, 0.008, rot + k * 2 * np.pi / 5, r * 1.6, r * 0.7, np.radians(15), 0.3, 0.2,
                         18 + int(jit.integers(0, 2)), 3)
ntri = weeds_m.write(f"{FIELD_DIR}/meshes/weeds.obj", "# weeds generated from out/field_plants.npz\n")
print(f"weed mesh: {len(weeds)} weeds, {ntri} triangles")

# ---------------------------------------------------------------------------------- trees (Gazebo Fuel models)
FUEL = "https://fuel.gazebosim.org/1.0"
trees = [(x, rng.uniform(56, 61)) for x in np.arange(-26, 92, 5.5)] + [(rng.uniform(-40, -36), y) for y in np.arange(-24, 56, 7)] + \
        [(rng.uniform(86, 92), y) for y in np.arange(-14, 56, 6)]
import farm  # noqa: E402  (German farmyard, animals, pond, pasture, countryside: gazebo/farm.py)
farm_xml, farm_keepout = farm.build(MODELS, SEED)
import animals  # noqa: E402  (moving cows and dogs: gazebo/animals.py)
farm_xml += animals.build(MODELS, farm.STATIC_COWS)
trees = [(x, y) for x, y in trees if not (x < -22 and -22 < y < 17)                 # keep the farmyard clear
         and not any(x0 <= x <= x1 and y0 <= y <= y1 for x0, x1, y0, y1 in farm_keepout)]
tree_inc = []
for k, (x, y) in enumerate(trees):
    kind = "Pine Tree" if (k % 3 == 0) else "Oak tree"
    tree_inc.append(f"""
    <include><name>tree_{k}</name><uri>{FUEL}/OpenRobotics/models/{kind}</uri>
      <pose>{x:.2f} {y:.2f} 0 0 0 {rng.uniform(0, 6.28):.2f}</pose></include>""")
tree_vis = []                                     # the farmyard is the german_farm model (gazebo/farm.py)

# surrounding grassland: a large quad with a tiled grass texture (instead of a flat colour)
GS = 1024; grng = np.random.default_rng(SEED + 11)                      # 1024 px per 6 m repeat, tileable


def _gnoise(scales):
    out = np.zeros((GS, GS), np.float32)
    for sc, amp in scales:
        n_ = grng.standard_normal((GS // sc, GS // sc)).astype(np.float32)
        out += amp * cv2.resize(np.tile(n_, (3, 3)), (GS * 3, GS * 3), interpolation=cv2.INTER_CUBIC)[GS:2 * GS, GS:2 * GS]
    return out


gt = _gnoise(((256, 0.05), (64, 0.05), (16, 0.05), (4, 0.06), (1, 0.05)))
dry = np.clip(_gnoise(((128, 1.0), (32, 0.4))) * 0.5, 0, 1)[..., None]   # patches of drier, yellower grass
gimg = (np.array([0.28, 0.42, 0.16])[None, None] * (1 - 0.35 * dry) + np.array([0.42, 0.45, 0.20]) * 0.35 * dry) * (1 + gt[..., None] * 2.0)
big = np.tile(gimg, (3, 3, 1)).astype(np.float32)                         # blades drawn on a 3x3 canvas, folded back
for _ in range(60000):
    u0, v0 = grng.integers(GS, 2 * GS, 2); a_ = grng.uniform(-0.6, 0.6) - np.pi / 2; l_ = grng.uniform(3, 9)
    c_ = tuple(float(k) for k in np.array([0.25, 0.42, 0.14]) * grng.uniform(0.6, 1.5))
    cv2.line(big, (int(u0), int(v0)), (int(u0 + l_ * np.cos(a_)), int(v0 + l_ * np.sin(a_))), c_, 1, cv2.LINE_AA)
for _ in range(700):                                                     # daisies and dandelions
    u0, v0 = grng.integers(GS, 2 * GS, 2)
    c_ = (0.95, 0.95, 0.92) if grng.random() < 0.6 else (0.95, 0.80, 0.15)
    cv2.circle(big, (int(u0), int(v0)), int(grng.integers(1, 3)), c_, -1, cv2.LINE_AA)
gimg = sum(big[i * GS:(i + 1) * GS, j * GS:(j + 1) * GS] for i in range(3) for j in range(3)) - 8 * gimg
cv2.imwrite(f"{FIELD_DIR}/materials/textures/grass.jpg", cv2.cvtColor(np.clip(gimg * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 90])
cv2.imwrite(f"{FIELD_DIR}/materials/textures/grass_n.png",                  # relief of the blades (normal map)
            cv2.cvtColor(farm.normal_map(np.clip(gimg, 0, 1), 5.0, 0.7), cv2.COLOR_RGB2BGR))
with open(f"{FIELD_DIR}/meshes/grassland.obj", "w") as f:              # 600 x 600 m, texture repeated every 6 m
    x0_, x1_, y0_, y1_, rep_ = -270.0, 330.0, -280.0, 320.0, 100
    f.write(f"v {x0_} {y0_} -0.03\nv {x1_} {y0_} -0.03\nv {x1_} {y1_} -0.03\nv {x0_} {y1_} -0.03\n")
    f.write(f"vt 0 0\nvt {rep_} 0\nvt {rep_} {rep_}\nvt 0 {rep_}\nvn 0 0 1\nf 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n")
matte = lambda tex_uri, nrm="": f"""<material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><specular>0.04 0.04 0.04 1</specular>
          <pbr><metal><albedo_map>{tex_uri}</albedo_map>{f"<normal_map>{nrm}</normal_map>" if nrm else ""}<roughness>0.95</roughness><metalness>0</metalness></metal></pbr></material>"""
leafmat = """<material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><specular>0.12 0.12 0.12 1</specular>
          <pbr><metal><albedo_map>model://agri_field/materials/textures/leaf.png</albedo_map><roughness>0.55</roughness><metalness>0</metalness></metal></pbr></material>"""
field_sdf = f"""<?xml version="1.0"?>
<!-- Generated by gazebo/build_world.py from out/field_tex.npy + out/field_plants.npz. Do not edit by hand. -->
<sdf version="1.9">
  <model name="agri_field">
    <static>true</static>
    <link name="ground">
      <collision name="ground"><geometry><plane><normal>0 0 1</normal><size>800 800</size></plane></geometry>
        <surface><friction><ode><mu>0.8</mu><mu2>0.8</mu2></ode></friction></surface></collision>
      <visual name="farmland">
        <geometry><mesh><uri>model://agri_field/meshes/grassland.obj</uri></mesh></geometry>
        {matte("model://agri_field/materials/textures/grass.jpg", "model://agri_field/materials/textures/grass_n.png")}
      </visual>
      <visual name="field_texture">
        <geometry><mesh><uri>model://agri_field/meshes/ground.obj</uri></mesh></geometry>
        {matte("model://agri_field/materials/textures/field.jpg")}
      </visual>
      <visual name="crops">
        <geometry><mesh><uri>model://agri_field/meshes/crops.obj</uri></mesh></geometry>
        {leafmat}
      </visual>{''.join(tree_vis)}
      <visual name="weeds">
        <geometry><mesh><uri>model://agri_field/meshes/weeds.obj</uri></mesh></geometry>
        {leafmat}
      </visual>
    </link>
  </model>
</sdf>
"""
open(f"{FIELD_DIR}/model.sdf", "w").write(field_sdf)
open(f"{FIELD_DIR}/model.config", "w").write("""<?xml version="1.0"?>
<model><name>agri_field</name><version>1.0</version><sdf version="1.9">model.sdf</sdf>
  <description>70 x 42 m crop field (sim/field.py) with 3D crop rosettes, headland, farm track and tree line.</description>
</model>
""")

# =============================================================================================== world
z0 = -SKID_PTS[0, 2]
ref, info = build_mission([HOME[0], HOME[1], z0])
yaw0 = float(ref["yaw"][0])
sun = np.array([0.35, -0.28, -0.90]); sun /= np.linalg.norm(sun)    # late-morning sun, high and bright


def gui_panel(fname, name, extra, props):
    p = "".join(f'<property type="{t}" key="{k}">{v}</property>' for k, t, v in props)
    return f"""
      <plugin filename="{fname}" name="{name}"><gz-gui>{p}</gz-gui>{extra}</plugin>"""


hidden = [("width", "double", 5), ("height", "double", 5), ("state", "string", "floating"),
          ("showTitleBar", "bool", "false"), ("resizable", "bool", "false")]
cam_eye = np.array([-24.0, -22.0, 16.0]); look = np.array([22.0, 16.0, 0.0]); dv = look - cam_eye
gui = f"""
    <gui fullscreen="0">
      <plugin filename="MinimalScene" name="3D View">
        <gz-gui><title>3D View</title><property type="bool" key="showTitleBar">false</property>
          <property type="string" key="state">docked</property></gz-gui>
        <engine>ogre2</engine><scene>scene</scene>
        <ambient_light>0.6 0.6 0.6</ambient_light><background_color>0.55 0.74 0.95</background_color>
        <sky></sky>
        <camera_pose>{f3(cam_eye)} 0 {np.arctan2(-dv[2], np.hypot(dv[0], dv[1])):.3f} {np.arctan2(dv[1], dv[0]):.3f}</camera_pose>
        <camera_clip><near>0.1</near><far>1500</far></camera_clip>
      </plugin>{gui_panel("EntityContextMenuPlugin", "Entity context menu", "", hidden)}{gui_panel("GzSceneManager", "Scene Manager", "", hidden)}{gui_panel("InteractiveViewControl", "Interactive view control", "", hidden)}{gui_panel("CameraTracking", "Camera Tracking", "", hidden)}{gui_panel("MarkerManager", "Marker manager", "", hidden)}{gui_panel("SelectEntities", "Select Entities", "", hidden)}{gui_panel("VisualizationCapabilities", "Visualization Capabilities", "", hidden)}
      <plugin filename="WorldControl" name="World control">
        <gz-gui><title>World control</title><property type="bool" key="showTitleBar">false</property>
          <property type="bool" key="resizable">false</property><property type="double" key="height">72</property>
          <property type="double" key="z">1</property><property type="string" key="state">floating</property>
          <anchors target="3D View"><line own="left" target="left"/><line own="bottom" target="bottom"/></anchors></gz-gui>
        <play_pause>true</play_pause><step>true</step><start_paused>false</start_paused><use_event>true</use_event>
      </plugin>
      <plugin filename="WorldStats" name="World stats">
        <gz-gui><title>World stats</title><property type="bool" key="showTitleBar">false</property>
          <property type="bool" key="resizable">false</property><property type="double" key="height">110</property>
          <property type="double" key="width">290</property><property type="double" key="z">1</property>
          <property type="string" key="state">floating</property>
          <anchors target="3D View"><line own="right" target="right"/><line own="bottom" target="bottom"/></anchors></gz-gui>
        <sim_time>true</sim_time><real_time>true</real_time><real_time_factor>true</real_time_factor><iterations>false</iterations>
      </plugin>
      <plugin filename="ImageDisplay" name="Mission dashboard">
        <gz-gui><title>Mission dashboard: onboard camera, coverage, spray system, telemetry</title>
          <property key="state" type="string">docked</property></gz-gui>
        <topic>/agri/hud</topic><topic_picker>false</topic_picker>
      </plugin>
    </gui>"""

# ---------------------------------------------------------------------------------- farmyard and people
# Walking farm workers are Gazebo actors (skinned walk animation from Fuel), the others are static person models.
# Their paths go to worlds/agri_field_people.json for the YOLO dataset labels and for the evaluation.
ACTOR = f"{FUEL}/mingfei/models/actor/1/files/meshes/walk.dae"
WALKERS = [   # name, start, end, speed m/s, start delay s (sim time), back and forth (or once, then stands)
    # crosses the field once along the bare strip, from beyond the farm track (13 m from the drone's path) to the
    # meadow beyond the north edge (the path ends at y = 41), then stands and watches. Timed (sim time; the mission
    # starts at 16.1 s in every run) to walk into lane 5's spraying path when the drone is ~14 m away (mission 120.2 s,
    # drone at x = 21): one safety stop. Before and after, they are clear of every lane the drone flies.
    ("worker_fallow", (35.0, -12.0), (35.0, 53.0), 0.9, 109.2, False),
    ("worker_track", (4.0, -9.2), (66.0, -9.2), 1.1, 20.0, True),   # farm track south of the field (not in the field)
]
STANDING = [  # name, Fuel model, x, y, yaw
    ("operator", "Standing person", -13.2, -10.6, 0.75),            # drone operator next to the pad
    ("visitor_yard", "Casual female", -24.5, -2.0, -0.4),
    ("visitor_track", "Walking person", 24.0, 50.5, -1.4),
]


def actor_xml(name, a, b, v, delay, loop):
    a, b = np.array(a), np.array(b); d = np.linalg.norm(b - a); T = d / v
    yf = np.arctan2(*(b - a)[::-1]); yb = yf + np.pi
    # once across: turns round at the far end and stays there for a day. (A <loop>false</loop> script with a
    # <delay_start> never starts in gz-sim 8: the actor stood at its start for the whole mission.)
    wps = [(0, a, yf), (T, b, yf), (T + 1.2, b, yb), (2 * T + 1.2, a, yb), (2 * T + 2.4, a, yf)] if loop else \
          [(0, a, yf), (T, b, yf), (T + 1.2, b, yb), (T + 86400.0, b, yb)]
    w = "".join(f"<waypoint><time>{t:.2f}</time><pose>{p[0]:.2f} {p[1]:.2f} 1.0 0 0 {yy:.3f}</pose></waypoint>" for t, p, yy in wps)
    return f"""
    <actor name="{name}">
      <skin><filename>{ACTOR}</filename><scale>1.0</scale></skin>
      <animation name="walking"><filename>{ACTOR}</filename><scale>1.0</scale><interpolate_x>true</interpolate_x></animation>
      <script><loop>true</loop><delay_start>{delay:.1f}</delay_start><auto_start>true</auto_start>
        <trajectory id="0" type="walking">{w}</trajectory></script>
    </actor>"""


scenery = "".join(tree_inc) + farm_xml
scenery += "".join(actor_xml(*w_) for w_ in WALKERS)
scenery += "".join(f"""
    <include><name>{n}</name><uri>{FUEL}/OpenRobotics/models/{m}</uri><pose>{x:.2f} {y:.2f} 0 0 0 {yw:.2f}</pose></include>"""
                   for n, m, x, y, yw in STANDING)
import json  # noqa: E402
json.dump({"walkers": [dict(name=n, a=a_, b=b_, speed=v, delay=d, loop=lp) for n, a_, b_, v, d, lp in WALKERS],
           "standing": [dict(name=n, model=m, x=x, y=y, yaw=yw) for n, m, x, y, yw in STANDING]},
          open(os.path.join(WORLD_DIR, f"{WORLD}_people.json"), "w"), indent=1)

world_sdf = f"""<?xml version="1.0"?>
<!-- Generated by gazebo/build_world.py. Do not edit by hand.
     Launch (macOS: server and GUI are separate processes):
       GZ_SIM_RESOURCE_PATH=gazebo/models gz sim -s -r gazebo/worlds/{WORLD}.sdf
       GZ_SIM_RESOURCE_PATH=gazebo/models gz sim -g
-->
<sdf version="1.9">
  <world name="{WORLD}">
    <physics name="2ms" type="ignored">
      <max_step_size>0.002</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <gravity>0 0 -{g}</gravity>
    <wind><linear_velocity>{f3(WIND_MEAN)}</linear_velocity></wind>
    <atmosphere type="adiabatic"/>

    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
    <plugin filename="gz-sim-particle-emitter-system" name="gz::sim::systems::ParticleEmitter"/>
    <plugin filename="gz-sim-apply-link-wrench-system" name="gz::sim::systems::ApplyLinkWrench"/>
    <plugin filename="gz-sim-wind-effects-system" name="gz::sim::systems::WindEffects">
      <!-- body drag: F = m k (v_wind - v); k = 0.5 rho CdA |v| / m ~ 0.05 1/s at spray speed (rotor drag is in the motor model) -->
      <force_approximation_scaling_factor>0.05</force_approximation_scaling_factor>
      <horizontal>
        <magnitude>
          <time_for_rise>3</time_for_rise>
          <sin><amplitude_percent>0.25</amplitude_percent><period>11</period></sin>
          <noise type="gaussian"><mean>0</mean><stddev>0.25</stddev></noise>
        </magnitude>
        <direction>
          <time_for_rise>8</time_for_rise>
          <sin><amplitude>12</amplitude><period>23</period></sin>
          <noise type="gaussian"><mean>0</mean><stddev>2</stddev></noise>
        </direction>
      </horizontal>
      <vertical><noise type="gaussian"><mean>0</mean><stddev>0.05</stddev></noise></vertical>
    </plugin>

    <scene>
      <ambient>0.5 0.5 0.5 1</ambient>
      <background>0.55 0.74 0.95 1</background>
      <sky></sky>
      <shadows>true</shadows>
      <grid>false</grid>
    </scene>
    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 50 0 0 0</pose>
      <diffuse>1.0 0.98 0.94 1</diffuse>
      <specular>0.35 0.35 0.35 1</specular>
      <intensity>1.15</intensity>
      <direction>{f3(sun)}</direction>
    </light>
    <light type="directional" name="sky_fill">
      <!-- soft blue light from the open sky on the side away from the sun: shadows are not black -->
      <cast_shadows>false</cast_shadows>
      <diffuse>0.28 0.31 0.36 1</diffuse>
      <specular>0 0 0 1</specular>
      <direction>{f3(np.array([-sun[0], -sun[1], -0.9]) / np.linalg.norm([-sun[0], -sun[1], -0.9]))}</direction>
    </light>
{gui}
    <include><uri>model://agri_field</uri><pose>0 0 0 0 0 0</pose></include>
    <include>
      <uri>model://{MODEL}</uri>
      <pose>{HOME[0]:.3f} {HOME[1]:.3f} {z0 + 0.002:.3f} 0 0 {yaw0:.4f}</pose>
    </include>
{scenery}
  </world>
</sdf>
"""
# sensor systems PX4's gz_bridge needs, and PX4's default geodetic origin + magnetic field (consistent with PX4's own
# gz worlds, so EKF2's heading reference matches)
world_sdf = world_sdf.replace(
    '    <plugin filename="gz-sim-particle-emitter-system"',
    '''    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <plugin filename="gz-sim-air-pressure-system" name="gz::sim::systems::AirPressure"/>
    <plugin filename="gz-sim-navsat-system" name="gz::sim::systems::NavSat"/>
    <plugin filename="gz-sim-magnetometer-system" name="gz::sim::systems::Magnetometer">
      <use_units_gauss>false</use_units_gauss>
      <use_earth_frame_ned>false</use_earth_frame_ned>
    </plugin>
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>
    <plugin filename="gz-sim-particle-emitter-system"''')
world_sdf = world_sdf.replace(
    "    <atmosphere type=\"adiabatic\"/>",
    """    <atmosphere type="adiabatic"/>
    <magnetic_field>6e-06 2.3e-05 -4.2e-05</magnetic_field>
    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>47.397971057728974</latitude_deg>
      <longitude_deg>8.546163739800146</longitude_deg>
      <elevation>488</elevation>
    </spherical_coordinates>""")
world_sdf = world_sdf.replace(f"gz sim -s -r gazebo/worlds/{WORLD}.sdf", f"gz sim -s -r gazebo/worlds/{WORLD}.sdf  (then gazebo/px4_sitl.sh)")
assert "gz-sim-navsat-system" in world_sdf and "<spherical_coordinates>" in world_sdf
open(f"{WORLD_DIR}/{WORLD}.sdf", "w").write(world_sdf)
print(f"world: {WORLD_DIR}/{WORLD}.sdf  (home {HOME}, start yaw {np.degrees(yaw0):.1f} deg, "
      f"{info['n_lanes']} lanes @ {info['spacing']:.2f} m, path {info['length']:.0f} m)")
