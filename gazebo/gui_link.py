"""Helper process for gazebo/mission.py: sends marker batches and the camera-follow request to the Gazebo GUI.

gz-transport service requests from Python block (and hold the interpreter) until the GUI answers, which can take
seconds while the GUI renders. They run here, in their own process, so the autopilot loop never waits on the GUI.

Input on stdin: frames of [4-byte little-endian length][serialized gz.msgs.Marker_V]. EOF ends the process.
Usage: python gui_link.py <model_name> <follow: 0|1>
"""
import sys, struct, threading, queue, time
from gz.transport13 import Node
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.marker_v_pb2 import Marker_V
from gz.msgs10.stringmsg_pb2 import StringMsg
from gz.msgs10.vector3d_pb2 import Vector3d

model, follow = sys.argv[1], sys.argv[2] == "1"
node = Node()
q = queue.Queue()


def reader():
    f = sys.stdin.buffer
    while True:
        hdr = f.read(4)
        if len(hdr) < 4:
            q.put(None); return
        n = struct.unpack("<I", hdr)[0]
        q.put(f.read(n))


threading.Thread(target=reader, daemon=True).start()
followed = not follow
last_check = 0.0
have_markers = False
while True:
    try:
        item = q.get(timeout=1.0)
    except queue.Empty:
        item = b""
    if item is None:
        break
    batch = {}                                    # if we fell behind, merge the waiting batches (newest marker wins)
    while True:
        if item:
            for m in Marker_V.FromString(item).marker:
                batch[(m.ns, m.id)] = m
        if q.empty():
            break
        item = q.get()
        if item is None:
            sys.exit(0)
    item = b""
    if batch:
        mv = Marker_V()
        for m in batch.values():
            mv.marker.add().CopyFrom(m)
        item = mv.SerializeToString()
    if time.time() - last_check > 3.0:
        last_check = time.time()
        try:
            svcs = node.service_list()
        except Exception:
            svcs = []
        have_markers = "/marker_array" in svcs
        if not followed and "/gui/follow" in svcs:
            off = Vector3d(); off.x, off.y, off.z = -9.0, -3.0, 5.0
            node.request("/gui/follow/offset", off, Vector3d, Boolean, 3000)
            s = StringMsg(); s.data = model
            ok, _ = node.request("/gui/follow", s, StringMsg, Boolean, 3000)
            if ok:
                followed = True
                print("GUI camera follows the drone (Esc in the 3D view to stop)", flush=True)
    if item and have_markers:
        try:
            node.request("/marker_array", Marker_V.FromString(item), Marker_V, Boolean, 5000)
        except Exception as e:
            print(f"marker request failed: {e}", flush=True)
