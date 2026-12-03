"""Render still images of the running world from fixed viewpoints (visual check of the scene, no GUI needed).

    gazebo/gzenv.sh .venv-gz/bin/python gazebo/tools/snapshot.py OUT_DIR "name:x,y,z:lx,ly,lz" ...

Each view is a static camera spawned into the world (1280x720, 70 deg HFOV) looking from (x, y, z) at (lx, ly, lz).
The cameras are created by a child process that subscribes to nothing (gz-transport request() deadlocks otherwise).
"""
import os, sys, time, subprocess
import numpy as np

WORLD = "agri_field"
if sys.argv[1] == "--spawn":
    from gz.transport13 import Node
    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.entity_factory_pb2 import EntityFactory
    node = Node()
    for spec in sys.argv[2:]:
        name, c, l = spec.split(":")
        c = np.array([float(v) for v in c.split(",")]); l = np.array([float(v) for v in l.split(",")])
        d = l - c; yaw = np.arctan2(d[1], d[0]); pitch = np.arctan2(-d[2], np.hypot(d[0], d[1]))
        sdf = f"""<sdf version='1.9'><model name='snap_{name}'><static>true</static><pose>{c[0]} {c[1]} {c[2]} 0 {pitch} {yaw}</pose>
<link name='link'><sensor name='cam' type='camera'><topic>snap/{name}</topic><update_rate>2</update_rate><always_on>true</always_on>
<camera><horizontal_fov>1.22</horizontal_fov><image><width>1280</width><height>720</height><format>R8G8B8</format></image>
<clip><near>0.1</near><far>800</far></clip><anti_aliasing>4</anti_aliasing></camera></sensor></link></model></sdf>"""
        req = EntityFactory(); req.sdf = sdf
        print(name, node.request(f"/world/{WORLD}/create", req, EntityFactory, Boolean, 10000), flush=True)
    sys.exit(0)

import cv2                                            # noqa: E402
from gz.transport13 import Node                       # noqa: E402
from gz.msgs10.image_pb2 import Image                 # noqa: E402

out = sys.argv[1]; specs = sys.argv[2:]
os.makedirs(out, exist_ok=True)
subprocess.run([sys.executable, os.path.abspath(__file__), "--spawn"] + specs, check=True)
got = {}


def cb_for(name):
    def cb(m):
        if name not in got and m.header.stamp.sec > 0:
            got[name] = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3).copy()
    return cb


node = Node()
names = [s.split(":")[0] for s in specs]
for n in names:
    node.subscribe(Image, f"/snap/{n}", cb_for(n))
t0 = time.time()
while len(got) < len(names) and time.time() - t0 < 120:
    time.sleep(0.2)
for n, img in got.items():
    cv2.imwrite(os.path.join(out, f"{n}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
print("saved", sorted(got), "missing", sorted(set(names) - set(got)))
