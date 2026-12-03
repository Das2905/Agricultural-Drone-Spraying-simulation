"""Autonomous pesticide-spraying mission: ROS 2 companion node for PX4 SITL in Gazebo (gazebo/worlds/agri_field.sdf).

This script is the companion computer, a ROS 2 Jazzy node (agri_companion):
  PX4 SITL (EKF2, position / attitude / rate control) <-uXRCE-DDS-> Micro XRCE-DDS Agent <-DDS-> this node
    out: /fmu/in/offboard_control_mode, /fmu/in/trajectory_setpoint, /fmu/in/vehicle_command_v1
    in:  /fmu/out/vehicle_status_v5, /fmu/out/vehicle_local_position_v1, /fmu/out/vehicle_attitude,
         /fmu/out/vehicle_land_detected
  Gazebo sensors via ros_gz_bridge: /agri/camera (crop camera), /agri/safety_camera (forward camera),
         /model/agri_hexacopter/odometry (ground truth: only for the spray physics, the GUI and the evaluation)
  YOLO detector node (gazebo/yolo/detector_node.py): /agri/detections, /agri/safety/detections (vision_msgs)
  -> boustrophedon coverage plan (sim/planner.py) streamed as Offboard trajectory setpoints (50 Hz)
  -> YOLO crop boxes projected to the ground with the EKF2 pose at the frame time -> crop map
  -> per-nozzle valve logic (gazebo/sprayer.py, impact-point prediction) -> particle-emitter spray + deposition
  -> YOLO people boxes -> ground positions -> safety stop while spraying (the drone holds until they are clear)
  Every decision uses PX4's EKF2 estimate (IMU + GNSS + baro + mag), not the simulator's ground truth.
  mission state for other nodes: /agri/phase (std_msgs/String), /agri/valves (std_msgs/UInt8MultiArray)

Mission: pre-flight check -> arm -> PX4 take-off -> transit -> descend -> spray lanes / headland turns
         -> field complete (sprayer off) -> return to home -> descent -> hold over the pad -> PX4 Land -> disarm.
The return and descent stay in Offboard mode: the node holds the drone ~1 m over the pad until it is within 3 cm of
the centre and still, then hands over to PX4's Land mode (vertical descent). PX4's Return-to-Launch is not used for
the landing: it stops short of home by its acceptance radius and lands there, 10-25 cm off the pad.

Started by the ROS 2 launch file (with the Gazebo server, the GUI and PX4 already running):
    ros2/run.sh ros2 launch ros2/launch/agri_px4.launch.py [follow:=false] [record:=true]
"""
import os, sys, time, json, argparse, threading, queue, collections, signal
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "sim"))
from params import *                       # noqa: E402,F403
from planner import build_mission, PHASES, PH   # noqa: E402
import vision as V                         # noqa: E402
sys.path.insert(0, HERE)
from dashboard import footprint   # noqa: E402
from sprayer import Sprayer       # noqa: E402

from gz.transport13 import Node            # noqa: E402
from gz.msgs10.entity_pb2 import Entity    # noqa: E402
from gz.msgs10.entity_wrench_pb2 import EntityWrench   # noqa: E402
from gz.msgs10.marker_pb2 import Marker    # noqa: E402
from gz.msgs10.particle_emitter_pb2 import ParticleEmitter   # noqa: E402
from gz.msgs10.actuators_pb2 import Actuators   # noqa: E402
from gz.msgs10.stringmsg_pb2 import StringMsg   # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--no-follow", action="store_true", help="do not make the GUI camera follow the drone")
ap.add_argument("--out", default=os.path.join(OUT, "gazebo_px4_ros2"), help="output folder for the log and results")
ap.add_argument("--record", action="store_true",
                help="record a chase camera and the onboard camera for the mission video (gazebo/render_video.py)")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

MODEL, WORLD = "agri_hexacopter", "agri_field"
CTRL_DT = 0.02                                   # 50 Hz setpoint stream + sprayer
z0 = -SKID_PTS[0, 2]                             # CAD-origin height when resting on the skids


def q2R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


# ============================================================================ transport
# Robot I/O (PX4, odometry, camera) goes through ROS 2 (Px4Ros2Link). gz-transport is used only for simulation
# effects: motor speeds for the power estimate, spray particles, tank weight, GUI markers and the recorder state.
node = Node()
lock = threading.Lock()
odom_hist = collections.deque(maxlen=300)        # (t, p_origin(3), R(3x3)), filled by the ROS 2 odometry callback
latest_img = {"t": -1.0, "img": None, "new": False}
img_hist = collections.deque(maxlen=20)          # recent crop-camera frames (t, img), to draw the YOLO boxes on
latest_safety = {"img": None}
safety_hist = collections.deque(maxlen=20)       # recent forward-camera frames (t, img), for the dashboard
latest_depth = {"t": -1.0, "d": None, "new": False}   # forward depth camera (obstacles of any kind)
det_q = collections.deque(maxlen=50)             # YOLO results (camera, image stamp, boxes) not yet used
motor = {"w": np.zeros(6)}


def on_motor(m):                                  # rotor speed commands from PX4 (via its gz_bridge)
    if len(m.velocity) >= 6:
        motor["w"] = np.array(m.velocity[:6])


node.subscribe(Actuators, f"/{MODEL}/command/motor_speed", on_motor)
pub_state = node.advertise("/agri/state", StringMsg)
pub_wrench = node.advertise(f"/world/{WORLD}/wrench/persistent", EntityWrench)
pub_wclear = node.advertise(f"/world/{WORLD}/wrench/clear", Entity)
# each nozzle's visible spray is a fan of three particle emitters (gazebo/build_world.py), switched together
pub_noz = [[node.advertise(f"/model/{MODEL}/link/base_link/particle_emitter/{nm}/cmd", ParticleEmitter)
            for nm in (f"nozzle_{k}", f"nozzle_{k}_1", f"nozzle_{k}_2")] for k in range(6)]


def publish_nozzle(k, on):
    msg = ParticleEmitter(); msg.emitting.data = bool(on)
    for pub in pub_noz[k]:
        pub.publish(msg)


def publish_liquid_weight(dm):
    """The tank empties during the mission: the lost weight is applied as an upward force at the CoG."""
    ent = Entity(); ent.name = MODEL; ent.type = Entity.MODEL
    pub_wclear.publish(ent)
    if dm > 1e-3:
        msg = EntityWrench(); msg.entity.name = MODEL; msg.entity.type = Entity.MODEL
        msg.wrench.force.z = float(dm * g)
        pub_wrench.publish(msg)


# ---------------------------------------------------------------- PX4 over ROS 2 (companion computer side)
def ned_enu(v):
    """NED <-> ENU (the same swap both ways)."""
    return np.array([v[1], v[0], -v[2]])


T_NED_ENU = np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, -1]])
FLU_FRD = np.diag([1.0, -1, -1])


def att_enu(q):
    """PX4 attitude (quaternion FRD body -> NED) as a rotation FLU body -> ENU world (the Gazebo frames)."""
    return T_NED_ENU @ q2R(*q) @ FLU_FRD


class Px4Ros2Link:
    """PX4 SITL over ROS 2: PX4's uXRCE-DDS topics (px4_msgs) through the Micro XRCE-DDS Agent.

    Out:  /fmu/in/offboard_control_mode, /fmu/in/trajectory_setpoint, /fmu/in/vehicle_command
    In:   /fmu/out/vehicle_status, /fmu/out/vehicle_local_position, /fmu/out/vehicle_land_detected
    Sensors: /model/agri_hexacopter/odometry (nav_msgs/Odometry) and /agri/camera (sensor_msgs/Image) from ros_gz_bridge.
    Mission state for other ROS 2 nodes: /agri/phase (std_msgs/String), /agri/valves (std_msgs/UInt8MultiArray).
    """
    AUTO, OFFBOARD = 4, 6                         # PX4 main modes (as in MAVLink's custom_mode)
    TAKEOFF, LOITER, RTL, LAND = 2, 3, 5, 6       # PX4 AUTO sub-modes

    def __init__(self):
        import rclpy
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
        from px4_msgs.msg import (OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleStatus,
                                  VehicleLocalPosition, VehicleLandDetected, VehicleAttitude)
        from vision_msgs.msg import Detection2DArray
        from nav_msgs.msg import Odometry as RosOdometry
        from sensor_msgs.msg import Image as RosImage
        from std_msgs.msg import String, UInt8MultiArray
        self.M = dict(ocm=OffboardControlMode, tsp=TrajectorySetpoint, cmd=VehicleCommand, String=String, U8=UInt8MultiArray)
        self.VS = VehicleStatus
        rclpy.init()
        self.node = rclpy.create_node("agri_companion")
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=1)

        def topic(direction, name, cls):         # PX4 appends _v<N> to versioned messages
            v = getattr(cls, "MESSAGE_VERSION", 0)
            return f"/fmu/{direction}/{name}" + (f"_v{v}" if v else "")
        n = self.node
        self.pub_ocm = n.create_publisher(OffboardControlMode, topic("in", "offboard_control_mode", OffboardControlMode), qos)
        self.pub_tsp = n.create_publisher(TrajectorySetpoint, topic("in", "trajectory_setpoint", TrajectorySetpoint), qos)
        self.pub_cmd = n.create_publisher(VehicleCommand, topic("in", "vehicle_command", VehicleCommand), qos)
        self.pub_phase = n.create_publisher(String, "/agri/phase", 10)
        self.pub_valves = n.create_publisher(UInt8MultiArray, "/agri/valves", 10)
        n.create_subscription(VehicleStatus, topic("out", "vehicle_status", VehicleStatus), self._status, qos)
        n.create_subscription(VehicleLocalPosition, topic("out", "vehicle_local_position", VehicleLocalPosition), self._lpos, qos)
        n.create_subscription(VehicleLandDetected, topic("out", "vehicle_land_detected", VehicleLandDetected), self._land, qos)
        n.create_subscription(VehicleAttitude, topic("out", "vehicle_attitude", VehicleAttitude), self._att, qos)
        n.create_subscription(Detection2DArray, "/agri/detections", self._dets("crop"), 10)
        n.create_subscription(Detection2DArray, "/agri/safety/detections", self._dets("safety"), 10)
        n.create_subscription(RosImage, "/agri/safety_camera", self._safety_image, 2)
        n.create_subscription(RosImage, "/agri/safety_depth", self._depth, 2)
        n.create_subscription(RosOdometry, f"/model/{MODEL}/odometry", self._odom, 50)
        n.create_subscription(RosImage, "/agri/camera", self._image, 5)
        self.topics = [topic("in", "trajectory_setpoint", TrajectorySetpoint), topic("out", "vehicle_status", VehicleStatus)]
        self.armed = False; self.main = self.sub = 0
        self.lpos = None; self.landed = 0; self.prearm = None; self.hb_t = None; self.q_att = None; self.lpos_t = None
        threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True).start()

    # ---- PX4 -> companion
    def _status(self, m):
        VS = self.VS
        self.hb_t = time.time()
        self.armed = m.arming_state == VS.ARMING_STATE_ARMED
        self.prearm = bool(m.pre_flight_checks_pass)
        self.main, self.sub = {VS.NAVIGATION_STATE_OFFBOARD: (6, 0), VS.NAVIGATION_STATE_AUTO_TAKEOFF: (4, 2),
                               VS.NAVIGATION_STATE_AUTO_LOITER: (4, 3), VS.NAVIGATION_STATE_AUTO_RTL: (4, 5),
                               VS.NAVIGATION_STATE_AUTO_LAND: (4, 6)}.get(m.nav_state, (0, 0))

    def _lpos(self, m):
        self.lpos = np.array([m.x, m.y, m.z, m.vx, m.vy, m.vz])
        self.lpos_t = m.timestamp_sample * 1e-6     # PX4 time (lockstep: the simulation clock) of the EKF2 sample

    def _land(self, m):
        self.landed = 1 if m.landed else 2        # MAV_LANDED_STATE: 1 on ground, 2 in air

    def _att(self, m):                            # EKF2 attitude: quaternion FRD body -> NED (w, x, y, z)
        self.q_att = np.array(m.q, float)

    def _dets(self, cam):                         # YOLO boxes: (x, y, w, h, class, score), image stamp
        def cb(m):
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            boxes = [(d.bbox.center.position.x - d.bbox.size_x / 2, d.bbox.center.position.y - d.bbox.size_y / 2,
                      d.bbox.size_x, d.bbox.size_y, d.results[0].hypothesis.class_id, d.results[0].hypothesis.score)
                     for d in m.detections if d.results]
            with lock:
                det_q.append((cam, t, boxes))
        return cb

    def _safety_image(self, m):
        img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3).copy()
        with lock:
            latest_safety["img"] = img
            safety_hist.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, img))

    def _depth(self, m):                          # 32FC1, metres along the optical axis (inf: nothing within 30 m)
        d = np.frombuffer(bytes(m.data), np.float32).reshape(m.height, m.width).copy()
        with lock:
            latest_depth.update(t=m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, d=d, new=True)

    # ---- sensors from ros_gz_bridge
    def _odom(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        o = m.pose.pose.orientation; q = m.pose.pose.position
        with lock:
            if odom_hist and t < odom_hist[-1][0] - 1e-6:
                odom_hist.clear()
            odom_hist.append((t, np.array([q.x, q.y, q.z]), q2R(o.w, o.x, o.y, o.z)))

    def _image(self, m):
        img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)
        with lock:
            latest_img.update(t=m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, img=img.copy(), new=True)
            img_hist.append((latest_img["t"], latest_img["img"]))

    # ---- companion -> PX4
    def _us(self):
        return int(self.node.get_clock().now().nanoseconds / 1000)

    def command(self, cmd, *p):
        m = self.M["cmd"]()
        p = [float(x) for x in p] + [0.0] * (7 - len(p))
        m.param1, m.param2, m.param3, m.param4, m.param5, m.param6, m.param7 = p
        m.command = int(cmd); m.target_system = 1; m.target_component = 1
        m.source_system = 1; m.source_component = 1; m.from_external = True; m.timestamp = self._us()
        self.pub_cmd.publish(m)

    def arm(self):
        self.command(self.M["cmd"].VEHICLE_CMD_COMPONENT_ARM_DISARM, 1)

    def takeoff(self):                            # NaN altitude: PX4 climbs to MIS_TAKEOFF_ALT
        nan = float("nan")
        self.command(self.M["cmd"].VEHICLE_CMD_NAV_TAKEOFF, -1, 0, 0, nan, nan, nan, nan)

    def set_mode(self, main, sub=0):
        self.command(self.M["cmd"].VEHICLE_CMD_DO_SET_MODE, 1, main, sub)

    def land(self):                               # NaN lat/lon: land at the current position
        nan = float("nan")
        self.command(self.M["cmd"].VEHICLE_CMD_NAV_LAND, 0, 0, 0, nan, nan, nan, nan)

    def setpoint(self, p_ned, v_ned, a_ned, yaw_ned):
        """Offboard heartbeat + trajectory setpoint (position, velocity and acceleration feed-forward, yaw)."""
        t = self._us()
        ocm = self.M["ocm"](); ocm.timestamp = t; ocm.position = True; ocm.velocity = True; ocm.acceleration = True
        self.pub_ocm.publish(ocm)
        sp = self.M["tsp"](); sp.timestamp = t
        sp.position = [float(x) for x in p_ned]; sp.velocity = [float(x) for x in v_ned]
        sp.acceleration = [float(x) for x in a_ned]; sp.jerk = [float("nan")] * 3
        sp.yaw = float(yaw_ned); sp.yawspeed = float("nan")
        self.pub_tsp.publish(sp)

    def publish_state(self, phase, lane, valve):
        s_ = self.M["String"](); s_.data = f"{PHASES[phase]}" + (f" {lane + 1}" if lane >= 0 else ""); self.pub_phase.publish(s_)
        v_ = self.M["U8"](); v_.data = [int(x) for x in valve]; self.pub_valves.publish(v_)


mav = Px4Ros2Link()
P = Px4Ros2Link


# ---------------------------------------------------------------- GUI markers + camera follow (helper process)
# gz-transport service calls block the Python interpreter until the GUI answers, so they live in gazebo/gui_link.py.
# The control loop only fills `pending`; flush_markers() hands one batch per second to a writer thread.
import struct, subprocess                    # noqa: E402
from gz.msgs10.marker_v_pb2 import Marker_V  # noqa: E402

gui_proc = subprocess.Popen([sys.executable, os.path.join(HERE, "gui_link.py"), MODEL, "0" if args.no_follow else "1"],
                            stdin=subprocess.PIPE)
gui_q = queue.Queue()
pending = {}


def gui_writer():
    while True:
        item = gui_q.get()
        try:
            if item is None:
                gui_proc.stdin.close(); return
            gui_proc.stdin.write(struct.pack("<I", len(item)) + item); gui_proc.stdin.flush()
        except (BrokenPipeError, OSError):
            return


threading.Thread(target=gui_writer, daemon=True).start()


def marker(mid, mtype, pts, rgba, ns="agri"):
    m = Marker(); m.ns = ns; m.id = mid; m.action = Marker.ADD_MODIFY; m.type = mtype
    m.visibility = Marker.GUI
    for c in (m.material.ambient, m.material.diffuse):
        c.r, c.g, c.b, c.a = rgba
    e = m.material.emissive; e.r, e.g, e.b, e.a = rgba[0] * 0.6, rgba[1] * 0.6, rgba[2] * 0.6, rgba[3]
    for p in pts:
        v = m.point.add(); v.x, v.y, v.z = (float(a) for a in p)
    pending[(ns, mid)] = m


def flush_markers():
    if not pending:
        return
    mv = Marker_V()
    for m in pending.values():
        mv.marker.add().CopyFrom(m)
    pending.clear()
    gui_q.put(mv.SerializeToString())


# ============================================================================ plan
ref, info = build_mission([HOME[0], HOME[1], z0])
T_REF = ref["t"][-1]
P2_REF = ref["p"][:, :2]
S_REF = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P2_REF, axis=0).T))]     # arc length along the planned path


def corridor_hit(gp, i, half_w=None):
    """True if ground point gp is within half_w (default SAFE_HALF_W) of the next SAFE_AHEAD m of planned path from
    sample i (a point beyond the end of that stretch is not in it)."""
    j1 = max(int(np.searchsorted(S_REF, S_REF[i] + SAFE_AHEAD)), i + 1)
    w = P2_REF[i:j1 + 1:5]
    d = np.hypot(*(gp - w).T); k = int(d.argmin())
    if k == len(w) - 1 and len(w) > 1 and (gp - w[-1]) @ (w[-1] - w[-2]) > 0:
        return False
    return bool(d[k] < (SAFE_HALF_W if half_w is None else half_w))


def corridor_mask(P, i, half_w, ahead):
    """corridor_hit for many ground points P (N x 2) at once: the next `ahead` m of path, sampled every 0.25 m."""
    js = np.minimum(np.searchsorted(S_REF, S_REF[i] + np.arange(0.0, ahead + 0.25, 0.25)), len(S_REF) - 1)
    w = P2_REF[np.unique(js)]
    D = np.hypot(P[:, None, 0] - w[None, :, 0], P[:, None, 1] - w[None, :, 1]); k = D.argmin(1)
    hit = D[np.arange(len(P)), k] < half_w
    if len(w) > 1:
        hit &= ~((k == len(w) - 1) & ((P - w[-1]) @ (w[-1] - w[-2]) > 0))
    return hit
sprayer = Sprayer(info["spacing"], info["h_noz"])                       # valve logic + deposition (gazebo/sprayer.py)
q_noz = sprayer.q_noz
print(f"plan: {info['n_lanes']} lanes @ {info['spacing']:.2f} m, {info['length']:.0f} m path, "
      f"nozzles {info['h_noz']:.2f} m above ground, {RATE_LHA} L/ha")

# camera mount: Gazebo camera frame (x forward, y left, z up) pitched down, -> OpenCV optical frame
cp, sp_ = np.cos(CAM_PITCH), np.sin(CAM_PITCH)
R_MOUNT = np.array([[cp, 0, sp_], [0, 1, 0], [-sp_, 0, cp]])
M_GZ2CV = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)

# crop map (10 cm cells) built from the YOLO crop boxes
DEP_X0, DEP_Y0 = -HEADLAND, -HEADLAND
dep = sprayer.dep


class CropMapYolo(V.CropMap):
    """sim/vision.py's crop map, but a cell once seen as crop stays crop: a crop YOLO found in one frame and missed in
    the next is still sprayed (a missed crop costs yield, a wrongly sprayed cell only a little liquid)."""
    def update(self, mask, Hgi):
        Hmi = np.linalg.inv(V.A_MAP) @ np.linalg.inv(Hgi)
        fp = cv2.warpPerspective(self.ones, Hmi, (V.MAP_W, V.MAP_H), flags=cv2.INTER_NEAREST) > 0
        cm = cv2.warpPerspective(mask, Hmi, (V.MAP_W, V.MAP_H), flags=cv2.INTER_LINEAR) > 64
        self.crop[fp & cm] = 255
        self.seen[fp] = 255


cmap = CropMapYolo()
# The skids are in the bottom corners of every frame: those pixels are not "looked at".
cmap.ones[262:, :62] = 0
cmap.ones[262:, 578:] = 0

# forward safety camera (people ahead): 90 deg HFOV, pitched 15 deg down
SAFETY_PITCH, SAFETY_HFOV = np.radians(15.0), np.radians(90.0)   # as in gazebo/build_world.py
K_SAFE = np.array([[320.0 / np.tan(SAFETY_HFOV / 2), 0, 320.0], [0, 320.0 / np.tan(SAFETY_HFOV / 2), 180.0], [0, 0, 1.0]])
cs_, ss_ = np.cos(SAFETY_PITCH), np.sin(SAFETY_PITCH)
R_MOUNT_SAFE = np.array([[cs_, 0, ss_], [0, 1, 0], [-ss_, 0, cs_]])
SAFE_POS = CAM_POS + np.array([0.05, 0.0, 0.04])
# forward depth camera (same mount and field of view, 160x90): anything taller than the crop in the path ahead
DEPTH_W, DEPTH_H = 160, 90
K_DEPTH = np.array([[80.0 / np.tan(SAFETY_HFOV / 2), 0, 80.0], [0, 80.0 / np.tan(SAFETY_HFOV / 2), 45.0], [0, 0, 1.0]])
_uu, _vv = np.meshgrid(np.arange(DEPTH_W) + 0.5, np.arange(DEPTH_H) + 0.5)
RAYS_D = np.stack([(_uu - K_DEPTH[0, 2]) / K_DEPTH[0, 0], (_vv - K_DEPTH[1, 2]) / K_DEPTH[1, 1], np.ones_like(_uu)], -1).reshape(-1, 3)
OBST_MIN_H, OBST_HALF_W, OBST_AHEAD, OBST_NEAR, OBST_MIN_PTS = 0.6, 2.0, 10.0, 1.5, 6   # m, m, m, m, pixels
COLLIDE_MARGIN = 0.8                          # m: a depth obstacle within this of the drone's height would hit it
PEOPLE_HALF_W_FLY = 3.0                       # transit / return: a person within 3 m of the path ahead


def depth_obstacles(dimg, p_i, R_i, i_ref):
    """Obstacle of any kind (person, animal, vehicle, pole, tree...) in the forward depth image: points more than
    OBST_MIN_H above the ground (the crop is lower), not above the drone, within OBST_HALF_W of the next OBST_AHEAD m
    of planned path. Returns the nearest one (ground position, distance, height, box in safety-camera pixels)."""
    C = p_i + R_i @ SAFE_POS; Rwc = R_i @ R_MOUNT_SAFE @ M_GZ2CV
    z = dimg.reshape(-1)
    ok = np.flatnonzero(np.isfinite(z) & (z > 0.4) & (z < 29.0))
    if len(ok) < 50:
        return None
    P = C + (RAYS_D[ok] * z[ok, None]) @ Rwc.T
    # heights above the ground plane seen in this frame (fitted, robust): a degree of attitude or timing error tilts
    # the whole ground by ~0.2 m per 10 m, which would otherwise look like an obstacle far ahead
    A = np.c_[P[:, 0] - p_i[0], P[:, 1] - p_i[1], np.ones(len(P))]; g = np.array([0.0, 0.0, 0.0])
    for tol in (1.5, 0.6, 0.3):
        inl = np.abs(P[:, 2] - A @ g) < tol
        if inl.sum() < 30:
            return None
        g = np.linalg.lstsq(A[inl], P[inl, 2], rcond=None)[0]
    hgt = P[:, 2] - A @ g
    sel = (hgt > OBST_MIN_H) & (P[:, 2] < p_i[2] + 1.0) & (np.hypot(P[:, 0] - p_i[0], P[:, 1] - p_i[1]) > OBST_NEAR)
    if sel.sum() < OBST_MIN_PTS:
        return None
    P, ok, hgt = P[sel], ok[sel], hgt[sel]
    hit = corridor_mask(P[:, :2], i_ref, OBST_HALF_W, OBST_AHEAD)
    if hit.sum() < OBST_MIN_PTS:
        return None
    P, ok, hgt = P[hit], ok[hit], hgt[hit]
    d = np.hypot(P[:, 0] - p_i[0], P[:, 1] - p_i[1]); k = int(d.argmin())
    near = d < d[k] + 1.5                                       # the nearest object only
    u, v = ok[near] % DEPTH_W, ok[near] // DEPTH_W
    sx, sy = CAM_W / DEPTH_W, CAM_H / DEPTH_H
    box = (float(u.min() * sx), float(v.min() * sy), float((u.max() - u.min() + 1) * sx), float((v.max() - v.min() + 1) * sy))
    return dict(xy=P[k, :2].copy(), dist=float(d[k]), h=float(hgt[near].max()), n=int(near.sum()), box=box)


def ground_from_px(K_, Rwc, C, u, v):
    """Ground point (z = 0) seen at pixel (u, v) by a camera at C with rotation Rwc (OpenCV frame -> world)."""
    d = Rwc @ np.linalg.solve(K_, np.array([u, v, 1.0]))
    if d[2] > -1e-3:
        return None
    return C[:2] + d[:2] * (-C[2] / d[2])


# Widest a box of a living class can be on the ground (m), with margin for loose boxes. A box far wider than its class is a misdetection: e.g. the
# custom model takes the landing pad's "H" in its circle for a person (~5 m wide seen from the return altitude).
MAX_GROUND_W = {"person": 2.0, "dog": 2.0, "cat": 1.5, "sheep": 2.5, "cow": 4.0, "horse": 4.0, "bear": 3.5}
GATE_RANGE = 12.0    # m: only near boxes are judged (far away a small pitch error inflates the ground width)


def ground_width(K_, Rwc, C, x, y, w, h):
    """Width on the ground (m) of a box's bottom edge, or inf when it does not meet the ground."""
    a, b = ground_from_px(K_, Rwc, C, x, y + h), ground_from_px(K_, Rwc, C, x + w, y + h)
    return float(np.hypot(*(a - b))) if a is not None and b is not None else np.inf


def crop_mask(boxes):
    """Crop-camera mask from the YOLO crop boxes: a filled ellipse per box, slightly enlarged."""
    m = np.zeros((V.CAM_H, V.CAM_W), np.uint8)
    for x, y, w, h, c, _ in boxes:
        if c == "crop":
            cv2.ellipse(m, (int(x + w / 2), int(y + h / 2)), (int(w * 0.6) + 1, int(h * 0.6) + 1), 0, 0, 360, 255, -1)
    return m


def overlay_yolo(img, boxes, persons_txt=None):
    vis = img.copy()
    col = {"crop": (250, 250, 60), "weed": (255, 70, 200), "person": (255, 60, 40)}
    for x, y, w, h, c, sc in boxes:
        p0, p1 = (int(x), int(y)), (int(x + w), int(y + h))
        cv2.rectangle(vis, p0, p1, col.get(c, (255, 255, 255)), 2 if c == "person" else 1, cv2.LINE_AA)
        if c == "person":
            cv2.putText(vis, f"person {sc:.2f}", (p0[0], max(12, p0[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col[c], 1, cv2.LINE_AA)
    cv2.putText(vis, "YOLO", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if persons_txt:
        cv2.putText(vis, persons_txt, (8, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 80, 60), 2, cv2.LINE_AA)
    return vis


# people in the world (ground truth, for the evaluation only: the closest distance between the drone and a person)
PEOPLE = json.load(open(os.path.join(HERE, "worlds", f"{WORLD}_people.json")))


def walker_xy(w, t):
    a, b = np.array(w["a"]), np.array(w["b"]); T = np.linalg.norm(b - a) / w["speed"]
    if not w.get("loop", True):              # once across, then stands at the far end
        return a + (b - a) * float(np.clip((t - w["delay"]) / T, 0.0, 1.0))
    per = 2 * T + 2.4; tt = (t - w["delay"]) % per if t >= w["delay"] else 0.0
    if tt < T:
        return a + (b - a) * tt / T
    if tt < T + 1.2:
        return b
    if tt < 2 * T + 1.2:
        return b + (a - b) * (tt - T - 1.2) / T
    return a


def people_xy(t):
    return np.array([walker_xy(w, t) for w in PEOPLE["walkers"]] + [(s_["x"], s_["y"]) for s_ in PEOPLE["standing"]])


# safety rule (while spraying): only a person or animal that comes into the drone's spraying path stops it - within
# SAFE_HALF_W of the next SAFE_AHEAD m of planned path (the path, not the heading: at a headland turn the nose points off
# the field into the farmyard). Someone beside the path is left alone. The boom shuts at once, the drone brakes and
# flies back past the point where the boom shut (further if they keep coming closer than SAFE_R); 2 s after they are
# clear it sprays on from behind that point, so the stop leaves no gap.
SAFE_R, SAFE_AHEAD, SAFE_HALF_W = 6.0, 14.0, 3.0     # m; 3 m = half the 3.35 m swath + 1.3 m drift margin
SAFE_DECEL, SAFE_ACCEL, SAFE_CLEAR_S = 3.0, 1.0, 2.0  # m/s^2, m/s^2, s
SAFE_REWIND, SAFE_BACK_MAX, SAFE_BACK_V = 0.5, 3.0, 1.0   # s of path behind the breakpoint, at most, m/s backwards
SAFE_JERK = 6.0                       # m/s^3: braking and speeding up follow S-curves (no jolts)
SAFE_CLEAR_MAX, SAFE_RESTOP_S = 8.0, 10.0   # stopped again within 10 s of moving on: wait twice as long (<= 8 s)
SAFE_CAM_TIMEOUT = 2.0                # s without a forward-camera YOLO result: the drone cannot see ahead -> hold
SAFE_PHASES = (PH["DESCEND TO SPRAY ALT"], PH["SPRAYING LANE"], PH["HEADLAND TURN"])        # stop, back off, resume
FLY_PHASES = (PH["TRANSIT TO FIELD"], PH["FIELD COMPLETE - SPRAYER OFF"], PH["RETURN TO HOME"])   # stop and hover
# EKF2's local position sample is normally ~0.09 s NEWER than the odometry stamp the companion's clock follows
# (the Gazebo odometry reaches it through ros_gz_bridge later than PX4's topics through uXRCE-DDS): the age is negative.
EST_AGE_DEFAULT = -0.09                               # s, used only if the sample's timestamp is unusable


# ============================================================================ HUD
# ---------------------------------------------------------------- live dashboard (helper process gazebo/hud.py)
# The panels of the mission video, drawn in a separate process and shown in the GUI's dashboard panel (/agri/hud).
hud_proc = subprocess.Popen([sys.executable, os.path.join(HERE, "hud.py"), os.path.join(args.out, "hud_last.png")],
                            stdin=subprocess.PIPE)
hud_q = queue.Queue(maxsize=100)


def hud_writer():
    import pickle
    while True:
        item = hud_q.get()
        try:
            if item is None:
                hud_proc.stdin.close(); return
            b_ = pickle.dumps(item, protocol=pickle.HIGHEST_PROTOCOL)
            hud_proc.stdin.write(struct.pack("<I", len(b_)) + b_); hud_proc.stdin.flush()
        except (BrokenPipeError, OSError):
            return


def hud_send(item):
    try:
        hud_q.put_nowait(item)
    except queue.Full:
        pass


threading.Thread(target=hud_writer, daemon=True).start()
hud_send({"init": dict(path=info["path"], n_lanes=info["n_lanes"],
                       controller="flight controller: PX4 SITL via ROS 2")})


# ============================================================================ recording for the mission video
REC = os.path.join(args.out, "video") if args.record else None
cam_q = queue.Queue(maxsize=50)
if REC:
    os.makedirs(os.path.join(REC, "cam"), exist_ok=True)
    for d_ in ("cam", "chase"):
        for f_ in os.listdir(os.path.join(REC, d_)) if os.path.isdir(os.path.join(REC, d_)) else []:
            os.remove(os.path.join(REC, d_, f_))
    rec_proc = subprocess.Popen([sys.executable, os.path.join(HERE, "chase_cam.py"), REC], stdin=subprocess.PIPE)

    def cam_writer():
        while True:
            item = cam_q.get()
            if item is None:
                return
            t_, vis_ = item
            cv2.imwrite(os.path.join(REC, "cam", f"{int(round(t_ * 1000)):09d}.jpg"), cv2.cvtColor(vis_, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])

    threading.Thread(target=cam_writer, daemon=True).start()


def record_camera(t_, vis):
    try:
        cam_q.put_nowait((t_, vis))
    except queue.Full:
        pass


def rot2quat(R_):
    """Rotation matrix -> unit quaternion (w, x, y, z), stable for every attitude (Shepperd's method)."""
    tr = R_[0, 0] + R_[1, 1] + R_[2, 2]
    if tr > 0:
        s = 2 * np.sqrt(1 + tr)
        q = [s / 4, (R_[2, 1] - R_[1, 2]) / s, (R_[0, 2] - R_[2, 0]) / s, (R_[1, 0] - R_[0, 1]) / s]
    elif R_[0, 0] > R_[1, 1] and R_[0, 0] > R_[2, 2]:
        s = 2 * np.sqrt(1 + R_[0, 0] - R_[1, 1] - R_[2, 2])
        q = [(R_[2, 1] - R_[1, 2]) / s, s / 4, (R_[0, 1] + R_[1, 0]) / s, (R_[0, 2] + R_[2, 0]) / s]
    elif R_[1, 1] > R_[2, 2]:
        s = 2 * np.sqrt(1 + R_[1, 1] - R_[0, 0] - R_[2, 2])
        q = [(R_[0, 2] - R_[2, 0]) / s, (R_[0, 1] + R_[1, 0]) / s, s / 4, (R_[1, 2] + R_[2, 1]) / s]
    else:
        s = 2 * np.sqrt(1 + R_[2, 2] - R_[0, 0] - R_[1, 1])
        q = [(R_[1, 0] - R_[0, 1]) / s, (R_[0, 2] + R_[2, 0]) / s, (R_[1, 2] + R_[2, 1]) / s, s / 4]
    q = np.array(q)
    return q / np.linalg.norm(q)


# ============================================================================ wait for the simulation
print("waiting for Gazebo (odometry + camera via ros_gz_bridge) and PX4 (uXRCE-DDS) ...")
t_wait = time.time()
while True:
    with lock:
        sensors = len(odom_hist) > 5 and latest_img["img"] is not None
    if sensors and mav.lpos is not None:
        break
    if time.time() - t_wait > 60:
        if not sensors:
            sys.exit("no odometry/camera on ROS 2: is ros_gz_bridge running and the Gazebo server running "
                     "gazebo/worlds/agri_field.sdf? (ros2/run.sh ros2 launch ros2/launch/agri_px4.launch.py)")
        sys.exit("no PX4 topics on ROS 2 (" + ", ".join(mav.topics) + "): is the Micro XRCE-DDS Agent running, and PX4 "
                 "started with gazebo/px4_sitl.sh?")
    time.sleep(0.1)
for k in range(6):
    publish_nozzle(k, False)
publish_liquid_weight(0.0)
marker(1, Marker.LINE_STRIP, info["path"][::20] + np.array([0, 0, 0.05]), (1.0, 0.8, 0.1, 1.0), ns="plan")

stop = {"flag": False}


def on_sigint(*_):
    stop["flag"] = True


signal.signal(signal.SIGINT, on_sigint)

# ============================================================================ mission loop
with lock:
    t_start = odom_hist[-1][0]
p_est = odom_hist[-1][1].copy()
t_prev = t_start
p_prev_true = p_est.copy()
v_true = np.zeros(3)
stamps = sprayer.stamps; energy = 0.0; last_state = -1.0
A_DISC = np.pi * PROP_R ** 2
tau = 0.0
L = TANK_L0
phase = PH["PRE-FLIGHT CHECK"]; lane = -1
valve = sprayer.valve
est_hist = collections.deque(maxlen=200)       # (t, EKF2 position, EKF2 attitude) for the camera frames' poses
v_est = np.zeros(3); R_est = np.eye(3)
persons = collections.deque(maxlen=300)        # hazards seen by YOLO: (time, ground position, class, frame time)
CONFIRM_DT, CONFIRM_R = 1.0, 1.5               # a person / animal counts once seen in 2 frames within 1 s, 1.5 m apart
LIVING = {"person", "dog", "cat", "horse", "sheep", "cow", "bear"}   # people and animals: the full people rule
obstacles = collections.deque(maxlen=50)       # obstacles in the depth image: (time, dict from depth_obstacles)
safe_view = dict(people=[], people_t=-10.0, obst=None, obst_t=-10.0, sent=-10.0)   # for the dashboard
n_stop = collections.Counter()          # safety stops by cause (YOLO class, or "obstacle" from depth only)
n_implausible = collections.Counter()   # person/animal boxes dropped as far too wide
dropped = []                            # (t, camera, class, ground width, distance) of each dropped box
safety = dict(stopped=False, s=1.0, clear_t=None, n=0, hold_s=0.0, hazard=None, tau_break=0.0, tgt=0.0, why="",
              d=0.0, h=0.0, spray=True, t_stop=0.0, sd=0.0, clear_need=SAFE_CLEAR_S, t_resume=-100.0)
last_safe_det = -100.0                         # last forward-camera YOLO result (even an empty one)
n_yolo = 0; last_yolo = -10.0; d_person_min = np.inf; d_person_spray = np.inf
touchdown_t = None; end_t = None
last_phase = -1; last_wrench = -10.0; last_trail = -10.0
ncrop = nweed = 0
cov_runs = [None] * 6; cov_id = 1000; cov_last = np.zeros(6)
BAND_C = np.empty(6)                           # centre of each nozzle's sixth of the swath, across the track
BAND_C[np.argsort(NOZZLE_POS[:, 1])] = -info["spacing"] / 2 + (np.arange(6) + 0.5) * info["spacing"] / 6
trail = []
xt = 0.0; flow = 0.0
LOG = collections.defaultdict(list)
last_hud = -1.0; stamp_ptr = 0
px = dict(stage="preflight", t=0.0, sent=-10.0, offs=[], offset=None)    # companion state
i_transit = int(np.argmax(ref["phase"] == PH["TRANSIT TO FIELD"]))
print("mission start  (flight controller: PX4 SITL over ROS 2 / uXRCE-DDS)")

while not stop["flag"]:
    with lock:
        t_now, p_true, R = odom_hist[-1]
        img_new = latest_img["new"]
        if img_new:
            t_img, img = latest_img["t"], latest_img["img"]; latest_img["new"] = False
        dq = list(det_q); det_q.clear()
        ih = list(img_hist)
        depth_new = latest_depth["new"]
        if depth_new:
            t_dep, dimg = latest_depth["t"], latest_depth["d"]; latest_depth["new"] = False
        sh = list(safety_hist)
    tm = t_now - t_start

    # ------------------------------------------------------------------ vision: YOLO boxes (gazebo/yolo/detector_node.py)
    for cam, t_d, boxes in dq:
        if not est_hist or t_d < est_hist[0][0] - 0.1:
            continue
        ts = np.array([h_[0] for h_ in est_hist]); k = int(np.argmin(np.abs(ts - t_d)))
        _, p_i, R_i = est_hist[k]                  # EKF2 pose when the frame was taken
        if cam == "crop":
            C, Rwc, K_ = p_i + R_i @ CAM_POS, R_i @ R_MOUNT @ M_GZ2CV, V.K
        else:
            C, Rwc, K_ = p_i + R_i @ SAFE_POS, R_i @ R_MOUNT_SAFE @ M_GZ2CV, K_SAFE
        pv = []
        for x, y, w, h, c, sc in boxes:            # people (and in the forward camera anything else): ground contact
            if (c == "person" or cam != "crop") and C[2] > 0.5:
                gp = ground_from_px(K_, Rwc, C, x + w / 2, y + h)
                if gp is not None and c in MAX_GROUND_W:
                    gw, gd = ground_width(K_, Rwc, C, x, y, w, h), float(np.hypot(*(gp - p_i[:2])))
                    if gd < GATE_RANGE and gw > MAX_GROUND_W[c]:   # far too wide for a person / animal: not one
                        n_implausible[c] += 1
                        if len(dropped) < 3000:
                            dropped.append((round(tm, 1), cam, c, round(gw, 2), round(gd, 1)))
                        continue
                if gp is not None and np.hypot(*(gp - p_i[:2])) < 40.0:
                    persons.append((t_now, gp, c, t_d))
                    if cam != "crop":
                        pv.append((x, y, w, h, c, float(sc), float(np.hypot(*(gp - p_i[:2])))))
        if cam != "crop":
            safe_view.update(people=pv, people_t=t_now); last_safe_det = t_now
            continue
        n_yolo += 1; last_yolo = t_now
        ncrop = sum(1 for b_ in boxes if b_[4] == "crop"); nweed = sum(1 for b_ in boxes if b_[4] == "weed")
        if C[2] > 1.0 and tm > 3.5:
            cmap.update(crop_mask(boxes), V.H_ground_to_img(Rwc, C))
        img_d = next((im_ for t_, im_ in reversed(ih) if abs(t_ - t_d) < 1e-3), None)
        if img_d is not None:
            note = f"SAFETY STOP: {safety['why'].upper()} - BOOM OFF" if safety["stopped"] else None
            vis = overlay_yolo(img_d, boxes, note)
            hud_send({"cam": vis})
            if REC:
                record_camera(t_d - t_start, vis)
    # ------------------------------------------------------------------ depth: obstacles of any kind in the path ahead
    if depth_new and est_hist and px["stage"] == "offboard" and phase in SAFE_PHASES + FLY_PHASES:
        ts = np.array([h_[0] for h_ in est_hist]); k = int(np.argmin(np.abs(ts - t_dep)))
        ob = depth_obstacles(dimg, est_hist[k][1], est_hist[k][2], min(int(tau / 0.01), len(ref["t"]) - 1))
        if ob is not None:                     # name it after an overlapping YOLO box of the forward camera
            ob["label"] = "obstacle"
            if t_now - safe_view["people_t"] < 0.6:
                bx = ob["box"]
                for x, y, w, h, c, sc, dd in safe_view["people"]:
                    if min(x + w, bx[0] + bx[2]) > max(x, bx[0]) and min(y + h, bx[1] + bx[3]) > max(y, bx[1]):
                        ob["label"] = c; break
        prev = safe_view["obst"]
        safe_view.update(obst=ob)
        if ob is not None and prev is not None and np.hypot(*(ob["xy"] - prev["xy"])) < 1.5:   # seen twice in a row
            obstacles.append((t_now, ob)); safe_view["obst_t"] = t_now
    if sh and t_now - safe_view["sent"] > 0.2 and px["stage"] in ("offboard", "land"):   # dashboard: forward view
        safe_view["sent"] = t_now
        fresh = t_now - safe_view["people_t"] < 0.6
        hud_send({"safe": dict(img=sh[-1][1], people=safe_view["people"] if fresh else [],
                               obst=safe_view["obst"] if t_now - safe_view["obst_t"] < 0.6 else None,
                               stopped=safety["stopped"], why=safety["why"], d=safety["d"], h=safety["h"],
                               spray=safety["spray"], n_stop=dict(n_stop),
                               hold=(t_now - safety["t_stop"]) if safety["stopped"] else 0.0)})
    if img_new and t_now - last_yolo > 1.5:       # no detector output: show the raw frame (the boom fails safe: sprays)
        vis = img.copy()
        cv2.putText(vis, "NO YOLO DETECTIONS", (190, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 80, 60), 2, cv2.LINE_AA)
        hud_send({"cam": vis})
        if REC:
            record_camera(t_img - t_start, vis)

    if t_now - t_prev < CTRL_DT - 1e-4:
        time.sleep(0.001)
        continue
    dt = t_now - t_prev; t_prev = t_now

    # ------------------------------------------------------------------ navigation: PX4 EKF2 (IMU + GNSS + baro + mag)
    v_true = (p_true - p_prev_true) / dt; p_prev_true = p_true.copy()
    if px["offset"] is not None:
        # EKF2 local position in the Gazebo frame, brought to the companion's time t_now (the odometry stamp) with the
        # EKF2 velocity and the sample's own timestamp: 0.1 s is 40 cm at 4 m/s.
        v_est = ned_enu(mav.lpos[3:6])
        est_age = t_now - mav.lpos_t if mav.lpos_t is not None else EST_AGE_DEFAULT
        est_age_raw = est_age
        if not -0.5 < est_age < 0.5:             # clocks not comparable: use the offset measured in the test flights
            est_age = EST_AGE_DEFAULT
        p_est = ned_enu(mav.lpos[:3]) + px["offset"] + v_est * est_age
        R_est = att_enu(mav.q_att) if mav.q_att is not None else R
    else:
        p_est, v_est, R_est = p_true.copy(), v_true.copy(), R   # pre-flight, before EKF2's frame is aligned
        est_age = est_age_raw = 0.0
    est_hist.append((t_now, p_est.copy(), R_est))
    yaw = np.arctan2(R[1, 0], R[0, 0])
    yaw_est = np.arctan2(R_est[1, 0], R_est[0, 0])
    if mav.armed and p_true[2] > 0.5:          # evaluation only: closest approach to any person (ground truth)
        d_p = float(np.min(np.linalg.norm(people_xy(t_now) - p_true[:2], axis=1)))
        d_person_min = min(d_person_min, d_p)
        if valve.any():                        # ... and while the boom is spraying
            d_person_spray = min(d_person_spray, d_p)

    # ------------------------------------------------------------------ mission state machine
    st = px["stage"]
    resend = t_now - px["sent"] > 1.0
    if st == "preflight":                      # wait for PX4's pre-arm checks; align EKF2's local frame to Gazebo
        phase = PH["PRE-FLIGHT CHECK"]
        if tm > 0.5:
            px["offs"].append(p_true - ned_enu(mav.lpos[:3]))
        ready = mav.prearm or (mav.prearm is None and tm > 10)
        if tm >= 2.0 and ready and len(px["offs"]) > 20:
            px["offset"] = np.mean(px["offs"][-50:], axis=0)
            px.update(stage="arm", t=t_now)
        elif tm > 60:
            print("PX4 pre-arm checks did not pass in 60 s"); break
    elif st == "arm":
        phase = PH["ARMING"]
        if mav.armed:
            mav.takeoff(); px.update(stage="takeoff", t=t_now, sent=t_now)
        elif resend:
            mav.arm(); px["sent"] = t_now
        if t_now - px["t"] > 30:
            print("PX4 did not arm"); break
    elif st == "takeoff":                      # PX4 take-off mode climbs to MIS_TAKEOFF_ALT
        phase = PH["TAKE-OFF"]
        if not (mav.main == P.AUTO and mav.sub in (P.TAKEOFF, P.LOITER)) and resend:
            mav.takeoff(); px["sent"] = t_now
        if p_est[2] > ref["p"][i_transit][2] - 0.25 and abs(mav.lpos[5]) < 0.3:
            tau = ref["t"][i_transit]; px.update(stage="offboard", t=t_now, sent=-10.0)
    elif st == "offboard":                     # stream the coverage trajectory; PX4 tracks it
        i = min(int(tau / 0.01), len(ref["t"]) - 1)
        pr, vr, ar, yr = ref["p"][i], ref["v"][i], ref["a"][i], ref["yaw"][i]
        phase = int(ref["phase"][i]); lane = int(ref["lane"][i])
        in_offb = mav.main == P.OFFBOARD
        if not in_offb and t_now - px["t"] > 0.5 and resend:   # setpoints streamed first, then the mode switch
            mav.set_mode(P.OFFBOARD); px["sent"] = t_now
        en = np.linalg.norm(pr - p_est)
        rate = (1.0 if en < 0.6 else max(0.25, 1.0 - (en - 0.6))) if in_offb else 0.0
        # safety (while spraying): a person or animal in the spraying path ahead shuts the boom at once; the drone
        # brakes, flies back past the point where the boom shut (further while they are closer than SAFE_R), and 2 s
        # after they are clear sprays on from there, so the stop leaves no unsprayed gap. Transit and return (no spray):
        # a person or animal within 3 m of the path ahead -> brake and hover until clear. Objects YOLO names (bench,
        # umbrella...) never stop it; the depth camera's obstacles only when they are a person / animal or tall enough
        # to hit the drone.
        hazard, behind, why, h_obst = None, False, "", 0.0
        spray_ph = phase in SAFE_PHASES
        if spray_ph or phase in FLY_PHASES or safety["stopped"]:
            fwd = vr[:2] / np.linalg.norm(vr[:2]) if np.linalg.norm(vr[:2]) > 0.2 else np.array([np.cos(yaw_est), np.sin(yaw_est)])
            recent = [q_ for q_ in persons if t_now - q_[0] <= 2.5]
            for t_p, gp, lab, t_f in recent:
                d_ = gp - p_est[:2]; along = d_ @ fwd; dist = np.hypot(*d_); living = lab in LIVING
                if along < -1.0:                 # behind: flying on takes the drone away; never back towards them
                    behind |= living and dist < SAFE_R + 2.0; hit = False
                elif not living:                 # a bench, umbrella...: shown on the dashboard, never a stop
                    hit = False
                elif spray_ph:                   # people and animals: only when they come into the spraying path
                    hit = corridor_hit(gp, i)
                else:
                    hit = corridor_hit(gp, i, PEOPLE_HALF_W_FLY)
                if hit and living:               # one-frame false positives: seen again in another frame nearby?
                    hit = any(l2 in LIVING and t2 != t_f and abs(t2 - t_f) < CONFIRM_DT and np.hypot(*(g2 - gp)) < CONFIRM_R
                              for _, g2, l2, t2 in recent)
                if along >= -1.0 and hit and (hazard is None or dist < np.hypot(*(hazard - p_est[:2]))):
                    hazard, why = gp, lab
            for t_o, ob in obstacles:            # depth camera: a person / animal, or something the drone would hit
                if t_now - t_o > 0.6 or (ob["label"] not in LIVING and ob["h"] < p_est[2] - COLLIDE_MARGIN):
                    continue
                if hazard is None or (why not in LIVING and ob["dist"] < np.hypot(*(hazard - p_est[:2]))):
                    hazard, why, h_obst = ob["xy"], ob["label"], ob["h"]
            if hazard is None and t_now - last_safe_det > SAFE_CAM_TIMEOUT:   # blind ahead: never fly on blind
                hazard, why = p_est[:2].copy(), "camera lost"
        if hazard is not None:
            safety["clear_t"] = None; dh = float(np.hypot(*(hazard - p_est[:2])))
            if why in LIVING or safety["why"] not in LIVING or not safety["stopped"]:
                safety["why"] = why
            safety.update(d=dh, h=h_obst)
            if not safety["stopped"]:
                quick = t_now - safety["t_resume"] < SAFE_RESTOP_S        # stop-go cycling: be more patient
                safety.update(stopped=True, hazard=hazard, tau_break=tau, tgt=tau - (SAFE_REWIND if spray_ph else 0.0),
                              spray=spray_ph, t_stop=t_now, why=why,
                              clear_need=min(2 * safety["clear_need"], SAFE_CLEAR_MAX) if quick else SAFE_CLEAR_S)
                safety["n"] += 1; n_stop[why] += 1
                what = why if h_obst == 0.0 else f"{why} ({h_obst:.1f} m tall, depth camera)"
                if why == "camera lost":
                    what = f"no forward-camera detections for {t_now - last_safe_det:.1f} s"
                print(f"[t={tm:6.1f}s] SAFETY STOP: {what} at ({hazard[0]:.1f}, {hazard[1]:.1f}), {dh:.1f} m away - "
                      + ("boom off, backing off" if spray_ph else "braking, hovering until clear"), flush=True)
            elif spray_ph and why in LIVING and dh < SAFE_R:      # still coming closer: back off further
                safety["tgt"] = max(safety["tau_break"] - SAFE_BACK_MAX, min(safety["tgt"], tau - 0.5))
        elif safety["stopped"]:
            safety["clear_t"] = safety["clear_t"] or t_now
            if t_now - safety["clear_t"] > safety["clear_need"] and tau <= safety["tgt"] + 0.02:
                safety["stopped"] = False; safety["t_resume"] = t_now
                print(f"[t={tm:6.1f}s] {safety['why']} clear - " + (f"spraying on from {(safety['tau_break'] - tau) * 4:.0f} m "
                      "before the stop" if safety["spray"] else "flying on"), flush=True)
        vmag = max(float(np.linalg.norm(vr)), 0.3)
        if safety["stopped"]:
            back = tau > safety["tgt"] + 0.01 and not behind
            s_d = -SAFE_BACK_V / vmag if back else 0.0; safety["hold_s"] += dt
        else:
            s_d = 1.0
        # S-curve: the rate of change of the speed scale (an acceleration) itself changes at most SAFE_JERK
        sd_des = float(np.clip((s_d - safety["s"]) / 0.4, -SAFE_DECEL / vmag, SAFE_ACCEL / vmag))
        safety["sd"] += float(np.clip(sd_des - safety["sd"], -SAFE_JERK / vmag * dt, SAFE_JERK / vmag * dt))
        safety["s"] += safety["sd"] * dt
        if safety["s"] > 1.0:                  # never faster than the plan
            safety["s"], safety["sd"] = 1.0, min(safety["sd"], 0.0)
        rate_dot = rate * safety["sd"]         # the path speed changes (braking / speeding up): d(rate)/dt
        rate *= safety["s"]
        hold = phase >= PH["LANDING"]          # end of the descent: hover over the pad, ~1 m above the skids
        if hold:
            rate = rate_dot = 0.0; vr = ar = np.zeros(3)
        # at most 0.1 s per step: if this process is held up (host overloaded), the path waits instead of jumping ahead
        tau = min(max(tau + rate * min(dt, 0.1), 0.0), T_REF)
        # acceleration feed-forward: the path's own (turns) plus the braking / speeding up along it, so PX4 follows a
        # stop without lagging behind and catching up with a jolt
        mav.setpoint(ned_enu(pr - px["offset"]), ned_enu(vr * rate), ned_enu(ar * rate * rate + vr * rate_dot), np.pi / 2 - yr)
        if hold:                               # settled over the pad centre -> PX4 Land (vertical descent)
            px["t_hold"] = px.get("t_hold") or t_now
            settled = (np.hypot(*(pr[:2] - p_est[:2])) < 0.03 and np.linalg.norm(mav.lpos[3:6]) < 0.08)
            px["t_ok"] = (px.get("t_ok") or t_now) if settled else None
            if (px["t_ok"] and t_now - px["t_ok"] > 1.0) or t_now - px["t_hold"] > 15.0:
                mav.land(); px.update(stage="land", t=t_now, sent=t_now)
                print(f"  over the pad ({np.hypot(*(p_est[:2] - HOME)) * 100:.1f} cm from its centre): "
                      "handing over to PX4 Land", flush=True)
    elif st == "land":                         # PX4 Land: vertical descent, touchdown, disarm
        if not (mav.main == P.AUTO and mav.sub == P.LAND) and mav.armed and resend:
            mav.land(); px["sent"] = t_now
        lane = -1
        if not mav.armed:
            phase = PH["LANDED - DISARMED"]
            touchdown_t = touchdown_t or t_now
            end_t = end_t or t_now + 3.0
        else:
            phase = PH["LANDING"]
            if mav.landed == 1:                # MAV_LANDED_STATE_ON_GROUND
                touchdown_t = touchdown_t or t_now
    if phase != last_phase:
        print(f"[t={tm:6.1f}s] {PHASES[phase]}" + (f"  (lane {lane + 1}/{info['n_lanes']})" if phase == PH["SPRAYING LANE"] else ""), flush=True)
        last_phase = phase

    # ------------------------------------------------------------------ sprayer (50 Hz): vision-gated nozzles
    spd = float(np.hypot(*v_est[:2]))
    i_ref = min(int(tau / 0.01), len(ref["t"]) - 1)
    lane_active = touchdown_t is None and tm > 3.5 and bool(ref["spray"][i_ref]) and L > 0.05 \
        and not safety["stopped"] and safety["s"] > 0.0          # boom shut while a person is near
    L, flow, changes, deposits = sprayer.step(t_now, tm, dt, (p_est, R_est, v_est), (p_true, R, v_true),
                                              lane_active, cmap, L)
    for n_, on in changes:
        publish_nozzle(n_, on)
        if not on and cov_runs[n_]:                # close the coverage strip of this nozzle
            cov_runs[n_] = None
    for n_, cx_, cy_, hx_, hy_ in deposits:        # coverage strip in the GUI: this nozzle's sixth of the swath
        c_imp = np.array([cx_, cy_]); hd = np.array([hx_, hy_])
        if cov_runs[n_] is None:
            cov_id += 1; cov_runs[n_] = [cov_id, []]
        pts = cov_runs[n_][1]
        if not pts or np.hypot(*(c_imp - pts[-1][:2])) > 0.2:
            half = info["spacing"] / 12
            nrm = np.array([-hd[1], hd[0]])
            # the droplets spread ~1.25 m sideways, so the six nozzles cover the whole lane: nozzle n (n-th across the
            # boom) is drawn over its sixth of the swath, the part its fan of jets lands on in the 3D view
            pts.append(np.r_[c_imp + nrm * (BAND_C[n_] - NOZZLE_POS[n_, 1]), 0.0])
            strip = []
            for pp in pts:
                strip += [np.r_[pp[:2] + nrm * half, 0.22], np.r_[pp[:2] - nrm * half, 0.22]]   # above the leaves
            if len(pts) >= 2 and t_now - cov_last[n_] > 0.2:
                cov_last[n_] = t_now
                marker(cov_runs[n_][0], Marker.TRIANGLE_STRIP, strip, (0.25, 0.6, 1.0, 0.45), ns="spray")
    if t_now - last_wrench > 1.0:
        last_wrench = t_now
        publish_liquid_weight((TANK_L0 - L) * RHO_LIQ)
    if t_now - last_trail > 0.25 and tm > 3.5:     # GUI markers: 4 batches per second
        last_trail = t_now
        if not trail or np.linalg.norm(p_true - trail[-1]) > 1.0:
            trail.append(p_true.copy())
            if len(trail) > 1:
                marker(2, Marker.LINE_STRIP, trail + [p_true], (1.0, 0.45, 0.1, 1.0), ns="trail")
        if p_true[2] > 1.0:                        # onboard camera footprint on the ground, as in the video
            fp_ = footprint(p_true, rot2quat(R))
            marker(3, Marker.LINE_STRIP, [np.r_[g_, 0.25] for g_ in np.vstack([fp_, fp_[:1]])], (1.0, 0.85, 0.2, 1.0), ns="footprint")
        else:
            marker(3, Marker.LINE_STRIP, [p_true, p_true + [0, 0, 0.01]], (1.0, 0.85, 0.2, 0.0), ns="footprint")
        flush_markers()

    # ------------------------------------------------------------------ log (every control step)
    xt = p_true[1] - info["lanes_y"][lane] if phase == PH["SPRAYING LANE"] and lane >= 0 else 0.0
    armed = mav.armed
    omega = motor["w"].copy() if armed else np.zeros(6)
    thrusts = K_T * omega ** 2                     # momentum-theory power estimate, as in sim/run.py
    pw = float(np.sum(thrusts * np.sqrt(thrusts / (2 * RHO_AIR * A_DISC))) / FM) + (150.0 if armed else 20.0)
    energy += pw * dt / 3600
    for k_, v_ in (("t", tm), ("pos", p_true.copy()), ("est", p_est.copy()), ("vel", v_true.copy()), ("yaw", yaw),
                   ("vel_est", v_est.copy()), ("est_age", est_age), ("est_age_raw", est_age_raw), ("yaw_est", yaw_est), ("quat_est", rot2quat(R_est)),
                   ("safety_stop", safety["stopped"]), ("speed_scale", safety["s"]),
                   ("quat", rot2quat(R)), ("phase", phase), ("lane", lane), ("valve", valve.copy()), ("liquid", L),
                   ("flow", flow), ("xtrack", xt), ("ncrop", ncrop), ("nweed", nweed), ("tau", tau), ("armed", armed),
                   ("omega", omega), ("power", pw), ("energy", energy), ("wind", WIND_MEAN.copy())):
        LOG[k_].append(v_)
    if t_now - last_hud > 0.1:                     # telemetry sample + new deposition events for the dashboard
        last_hud = t_now
        hud_send({"row": {k_: LOG[k_][-1] for k_ in ("t", "pos", "vel", "quat", "phase", "lane", "valve", "liquid", "flow",
                                                    "xtrack", "ncrop", "nweed", "omega", "power", "energy", "wind")},
                  "stamps": stamps[stamp_ptr:]})
        stamp_ptr = len(stamps)
    if t_now - last_state > 0.1:                   # mission state for the chase-camera recorder
        last_state = t_now
        msg_ = StringMsg(); msg_.data = f"{phase} {lane} {info['n_lanes']}"; pub_state.publish(msg_)
        mav.publish_state(phase, lane, valve)
    if int(tm / 10) != int((tm - dt) / 10):
        print(f"  t={tm:6.1f}s  pos=({p_true[0]:6.1f},{p_true[1]:6.1f},{p_true[2]:5.2f})  v={spd:4.2f} m/s  tank={L:5.2f} L  "
              f"crops in view={ncrop:3d}  nozzles on={int(valve.sum())}", flush=True)
    if end_t is not None and t_now >= end_t:
        break
    if tm > 1200:
        print("timeout"); break

# ============================================================================ shutdown + evaluation
for k in range(6):
    publish_nozzle(k, False)
if stop["flag"] and phase != PH["LANDED - DISARMED"]:
    if mav.armed:
        mav.set_mode(P.AUTO, P.LOITER)
        print("interrupted: PX4 switched to Hold (use QGroundControl or the pxh> shell: commander mode auto:rtl)")
publish_liquid_weight(0.0) if phase == PH["LANDED - DISARMED"] else None
flush_markers(); gui_q.put(None)
hud_q.put(None)
try:
    hud_proc.wait(timeout=10)                     # it saves hud_last.png
except Exception:
    pass
if REC:
    cam_q.put(None)
    try:
        rec_proc.stdin.close(); rec_proc.wait(timeout=60)
    except Exception:
        rec_proc.terminate()

LOGA = {k: np.array(v) for k, v in LOG.items()}
np.savez_compressed(os.path.join(args.out, "log.npz"), **LOGA, path=info["path"], lanes_y=info["lanes_y"],
                    spacing=info["spacing"], t_start=t_start)
np.save(os.path.join(args.out, "stamps.npy"), np.array(stamps).reshape(-1, 9))
np.save(os.path.join(args.out, "deposition.npy"), dep)
np.savez_compressed(os.path.join(args.out, "cropmap_yolo.npz"), crop=cmap.crop, seen=cmap.seen)   # 10 cm, from YOLO

plants = np.load(os.path.join(OUT, "field_plants.npz"))["plants"]
cell_ha = DEP_RES ** 2 / 1e4
crop = plants[plants[:, 5] == 0]
dose = []
for xx, yy, r in crop[:, :3]:
    i0, i1 = int((yy - r - DEP_Y0) / DEP_RES), int((yy + r - DEP_Y0) / DEP_RES) + 1
    j0, j1 = int((xx - r - DEP_X0) / DEP_RES), int((xx + r - DEP_X0) / DEP_RES) + 1
    dose.append(dep[i0:i1, j0:j1].mean() / cell_ha)
dose = np.array(dose)
Yc = DEP_Y0 + (np.arange(dep.shape[0]) + 0.5) * DEP_RES; Xc = DEP_X0 + (np.arange(dep.shape[1]) + 0.5) * DEP_RES
XX, YY = np.meshgrid(Xc, Yc)
inside = (XX >= 0) & (XX <= FIELD_W) & (YY >= 0) & (YY <= FIELD_H)
fallow = inside & (XX >= FALLOW_X[0]) & (XX <= FALLOW_X[1])
bare = np.zeros_like(inside)
for (bx, by), br in BARE_PATCHES:
    bare |= inside & (np.hypot(XX - bx, YY - by) < br - 0.5)
tot = max(dep.sum(), 1e-12)
on_lane = (LOGA["phase"] == PH["SPRAYING LANE"]) & (LOGA["pos"][:, 0] >= 0) & (LOGA["pos"][:, 0] <= FIELD_W)
xts = LOGA["xtrack"][on_lane] if on_lane.any() else np.zeros(1)
pos_end = LOGA["pos"][-1]
flown = float(np.sum(np.linalg.norm(np.diff(LOGA["pos"], axis=0), axis=1)))
blanket = RATE_LHA * FIELD_W * FIELD_H / 1e4
res = dict(
    simulator=("Gazebo Harmonic (gz-sim 8): MulticopterMotorModel x6 + PX4 SITL (EKF2, position/attitude/rate control, "
               "offboard trajectory incl. return + PX4 Land, over ROS 2 Jazzy / uXRCE-DDS, sensors via ros_gz_bridge), "
               "ogre2 camera"),
    autopilot="px4-ros2",
    completed=bool(phase == PH["LANDED - DISARMED"]),
    mission_time_s=round(float(LOGA["t"][-1]), 1), planned_path_m=round(info["length"], 1), flown_path_m=round(flown, 1),
    lanes=info["n_lanes"], lane_spacing_m=round(info["spacing"], 3), target_rate_L_ha=RATE_LHA,
    liquid_used_L=round(TANK_L0 - L, 3), blanket_volume_L=round(blanket, 3), saving_pct=round(100 * (1 - (TANK_L0 - L) / blanket), 1),
    crop_plants=int(len(dose)), dose_median_L_ha=round(float(np.median(dose)), 2),
    plants_ge_80pct=round(float((dose >= 0.8 * RATE_LHA).mean() * 100), 1), plants_lt_50pct=round(float((dose < 0.5 * RATE_LHA).mean() * 100), 2),
    on_fallow_pct=round(float(dep[fallow].sum() / tot * 100), 2), on_bare_patches_pct=round(float(dep[bare].sum() / tot * 100), 2),
    outside_field_pct=round(float(dep[~inside].sum() / tot * 100), 2),
    xtrack_rms_cm=round(float(np.sqrt(np.mean(xts ** 2)) * 100), 1), xtrack_max_cm=round(float(np.abs(xts).max() * 100), 1),
    landing_error_cm=round(float(np.hypot(pos_end[0] - HOME[0], pos_end[1] - HOME[1]) * 100), 1),
    energy_Wh=round(energy, 1),
    crop_detector="YOLO (ONNX, OpenCV DNN) on the 52 deg crop camera, crop boxes -> crop map with the EKF2 pose",
    yolo_frames=int(n_yolo), crop_plants_lt_50pct=int((dose < 0.5 * RATE_LHA).sum()),
    nav_error_rms_cm=round(float(np.sqrt(np.mean(np.sum((LOGA["est"] - LOGA["pos"]) ** 2, axis=1)[LOGA["armed"] > 0])) * 100), 1),
    safety_stops=int(safety["n"]), safety_stops_by_cause=dict(n_stop), implausible_boxes_dropped=dict(n_implausible), implausible_boxes=dropped, safety_hold_s=round(safety["hold_s"], 1),
    closest_person_m=round(d_person_min, 1) if np.isfinite(d_person_min) else None,
    closest_person_spraying_m=round(d_person_spray, 1) if np.isfinite(d_person_spray) else None,
)
json.dump(res, open(os.path.join(args.out, "result.json"), "w"), indent=1)

# top-down coverage picture: field + applied dose
map_src = cv2.resize(np.load(os.path.join(OUT, "field_tex.npy")), (int(round((TEX_X1 - TEX_X0) / 0.1)), int(round((TEX_Y1 - TEX_Y0) / 0.1))),
                     interpolation=cv2.INTER_AREA)            # field texture at 10 cm/px
fm = cv2.cvtColor(map_src, cv2.COLOR_RGB2BGR)
d = cv2.resize(dep / cell_ha, (int((FIELD_W + 2 * HEADLAND) / 0.1), int((FIELD_H + 2 * HEADLAND) / 0.1)), interpolation=cv2.INTER_AREA)[::-1]
cmapc = cv2.applyColorMap(np.clip(d / (1.5 * RATE_LHA) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
ox, oy = int((-HEADLAND - TEX_X0) / 0.1), int((TEX_Y1 - FIELD_H - HEADLAND) / 0.1)
roi = fm[oy:oy + d.shape[0], ox:ox + d.shape[1]]
a = np.clip(d / RATE_LHA, 0, 1)[..., None] * 0.65
roi[:] = (roi * (1 - a) + cmapc * a).astype(np.uint8)
tr = np.array([(int((x - TEX_X0) / 0.1), int((TEX_Y1 - y) / 0.1)) for x, y in LOGA["pos"][::10, :2]], np.int32)
cv2.polylines(fm, [tr], False, (255, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite(os.path.join(args.out, "coverage.png"), fm)
print(json.dumps(res, indent=1))
print(f"outputs in {args.out}")
