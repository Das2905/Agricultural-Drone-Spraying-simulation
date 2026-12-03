"""All simulation parameters in one place (SI units).

World frame: x east, y north, z up (ENU), origin = south-west corner of the crop area.
Body frame: x forward, y left, z up (FLU), origin = CAD origin of the hexacopter.
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out")
os.makedirs(OUT, exist_ok=True)

DRONE = json.load(open(os.path.join(ROOT, "cad", "drone.json")))

g = 9.81
RHO_AIR = 1.225
SEED = 7

# ---------------------------------------------------------------- field
FIELD_W, FIELD_H = 70.0, 42.0                   # crop area (spray polygon), m
CROP_POLY = np.array([[0, 0], [FIELD_W, 0], [FIELD_W, FIELD_H], [0, FIELD_H]], float)
HEADLAND = 5.0                                   # grass margin around the crop area
TEX_RES = 0.01                                   # ground texture resolution, m/px
TEX_X0, TEX_X1 = -16.0, 78.0                     # textured ground extent
TEX_Y0, TEX_Y1 = -12.0, 50.0
HOME = np.array([-9.0, -7.0])                    # take-off / landing pad centre
ROW_SPACING = 0.75                               # crop rows run along x
PLANT_SPACING = 0.40
PLANT_R = (0.12, 0.19)                           # rosette radius range
FALLOW_X = (31.0, 39.0)                          # bare strip across the field
BARE_PATCHES = [((56.0, 12.0), 6.5), ((15.0, 31.0), 4.5)]   # (centre, radius): germination failure / waterlogged
TRAMLINES_Y = [14.25, 32.25]                     # sprayer tramline centres (no plants within +-0.35 m)
MISSING_FRAC = 0.05
WEED_DENSITY = 0.25                              # small weeds per m2 (removed by the size filter)

# ---------------------------------------------------------------- vehicle (from the CAD export)
M_DRY = DRONE["mass_dry_kg"]
CG_DRY = np.array(DRONE["cg_dry_m"])
J_DRY = np.array(DRONE["J_dry_kgm2"])
ROTOR_POS = np.array([r["pos"] for r in DRONE["rotors"]])        # body frame, m (hub centres)
SPIN = np.array([+1, -1, +1, -1, +1, -1], float)                 # +1 = CCW seen from above (reaction torque -z)
PROP_R = DRONE["prop_radius_m"]
NOZZLE_POS = np.array([n["pos"] for n in DRONE["nozzles"]])
CAM_POS = np.array(DRONE["camera_pos_m"])
SKID_PTS = np.array(DRONE["skid_contacts_m"])
TANK_BB = np.array(DRONE["tank_bb_m"])
TANK_L0 = 15.0                                   # litres at take-off
RHO_LIQ = 1.0                                    # kg/L (water-based mix)

# propulsion: T-Motor MN605-S + 22" prop class (portfolio propulsion study)
T_MAX = 8.6 * g                                  # N per rotor
RPM_MAX = 6650.0
W_MAX = RPM_MAX * 2 * np.pi / 60
K_T = T_MAX / W_MAX ** 2                         # N/(rad/s)^2
K_Q = K_T * 0.018                                # N m/(rad/s)^2
TAU_MOTOR = 0.05                                 # s, rotor speed first-order lag
FM = 0.65                                        # figure of merit (power estimate)
CD_BODY = np.array([0.55, 0.55, 0.9])            # linear-quadratic drag area x Cd, m2 (body x, y, z)
C_ROT_DRAG = 0.08                                # rotor H-force/blade-flapping drag, N/(m/s) per rotor

# ---------------------------------------------------------------- sensors / estimation
GNSS_RATE, GNSS_SIGMA = 10.0, 0.02               # RTK GNSS, m
BARO_SIGMA = 0.03                                # radar altimeter, m
IMU_ACC_SIGMA = 0.15                             # m/s2
ATT_SIGMA = np.deg2rad(0.2)

# ---------------------------------------------------------------- environment
WIND_MEAN = np.array([1.2, 0.8, 0.0])            # m/s (light breeze from SW)
WIND_GUST_SIGMA = 0.6
WIND_GUST_TAU = 3.0

# ---------------------------------------------------------------- mission
ALT_SPRAY = 2.6                                  # body origin above ground (nozzles ~2.5 m, ~2.1 m over canopy)
ALT_TRANSIT = 5.0
V_SPRAY = 4.0                                    # m/s along the lanes
V_TRANSIT = 6.0
V_TURN = 2.2
A_MAX = 2.0                                      # m/s2 path acceleration
A_LAT = 2.5                                      # m/s2 lateral (turns)
V_CLIMB, V_DESC, V_LAND = 1.5, 1.2, 0.45
RUN_IN = 4.0                                     # straight run-in before the crop edge, m
YAW_RATE_MAX = np.deg2rad(60)

# ---------------------------------------------------------------- sprayer
RATE_LHA = 20.0                                  # target application rate, L/ha
VALVE_OPEN_DELAY, VALVE_CLOSE_DELAY = 0.15, 0.10
SPRAY_FAN_K = 0.50                               # lateral sigma of one nozzle pattern = K * nozzle height
SPRAY_ALONG_SIGMA = 0.30                         # m
DROPLET_FALL_V = 4.0                             # effective downwash-driven fall speed, m/s
DRIFT_K = 0.6                                    # fraction of wind carried during the fall
DEP_RES = 0.05                                   # deposition grid, m/cell

# ---------------------------------------------------------------- camera (gimbal stabilised)
CAM_W, CAM_H = 640, 360
CAM_HFOV = np.deg2rad(82)
CAM_PITCH = np.deg2rad(52)                       # below the horizon
VISION_RATE = 10.0

# ---------------------------------------------------------------- timing
DT = 1 / 400                                     # physics + attitude loop
CTRL_DIV = 4                                     # position loop 100 Hz
SPRAY_DIV = 8                                    # sprayer logic 50 Hz
LOG_RATE = 30.0
