"""YOLO detector ROS 2 node: crops, weeds and people in the drone's two cameras.

    ros2/run.sh python gazebo/yolo/detector_node.py [--model gazebo/yolo/agri_yolo.onnx]

In:   /agri/camera          (sensor_msgs/Image)  crop camera, 52 deg down, 640x360 @ 10 Hz
      /agri/safety_camera   (sensor_msgs/Image)  forward camera, 15 deg down, 640x360 @ 10 Hz
Out:  /agri/detections         (vision_msgs/Detection2DArray)  crop / weed / person boxes in the crop camera
      /agri/safety/detections  (vision_msgs/Detection2DArray)  people, animals, vehicles and other obstacles in the
                                                               forward camera (class_id = the COCO class name)
Each output keeps the image's header (stamp + frame), so the companion can project the boxes with the drone pose at
the moment the frame was taken.

The network is a YOLO (Ultralytics, trained on images rendered in this Gazebo world: gazebo/yolo/train.py) exported
to ONNX; it runs on the CPU through OpenCV's DNN module, so the ROS 2 environment needs no PyTorch. Only the newest
frame of each camera is processed: if inference falls behind, old frames are dropped, never queued.

The forward camera also runs the COCO-pretrained YOLO11n (coco_yolo.onnx, exported from out/yolo_runs/yolo11n.pt) for
everything else that must stop the drone: animals, vehicles, bicycles, benches... Only the classes in HAZARDS count
(so crop plants seen as "broccoli" or "potted plant" never do).
"""
import os, time, argparse, threading
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["crop", "weed", "person"]
CONF = {"crop": 0.20, "weed": 0.30, "person": 0.35}   # low for crops: a doubtful crop is sprayed, never skipped


COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]
HAZARDS = {"person", "bicycle", "car", "motorcycle", "bus", "truck", "cat", "dog", "horse", "sheep", "cow", "bear",
           "bench", "chair", "suitcase", "backpack", "umbrella", "fire hydrant", "stop sign"}
COCO_CONF = 0.40


class Yolo:
    def __init__(self, path, imgsz=(384, 640), names=None, conf=None):
        self.net = cv2.dnn.readNetFromONNX(path)
        self.h, self.w = imgsz
        self.names = names or NAMES
        self.conf = np.array([(conf or CONF).get(n, 1.01) for n in self.names])

    def __call__(self, img_rgb, iou=0.5, max_det=300):
        H, W = img_rgb.shape[:2]
        s = min(self.w / W, self.h / H); nw, nh = int(round(W * s)), int(round(H * s))
        px, py = (self.w - nw) // 2, (self.h - nh) // 2
        canvas = np.full((self.h, self.w, 3), 114, np.uint8)
        canvas[py:py + nh, px:px + nw] = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=False)     # the network was trained on RGB
        self.net.setInput(blob)
        out = self.net.forward()[0]                       # (4 + nc, N): cx, cy, w, h, class scores
        out = out.T if out.shape[0] < out.shape[1] else out
        cls = out[:, 4:].argmax(1); score = out[:, 4:].max(1)
        thr = self.conf[cls]
        k = score >= thr
        if not k.any():
            return []
        b, cls, score = out[k, :4], cls[k], score[k]
        x0 = (b[:, 0] - b[:, 2] / 2 - px) / s; y0 = (b[:, 1] - b[:, 3] / 2 - py) / s
        bw, bh = b[:, 2] / s, b[:, 3] / s
        boxes = np.stack([x0, y0, bw, bh], 1)
        keep = cv2.dnn.NMSBoxesBatched(boxes.tolist(), score.tolist(), cls.tolist(), 0.0, iou)
        keep = np.array(keep).reshape(-1)[:max_det]
        return [(float(boxes[i, 0]), float(boxes[i, 1]), float(boxes[i, 2]), float(boxes[i, 3]),
                 self.names[int(cls[i])], float(score[i])) for i in keep]


def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1]); x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    i = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "agri_yolo.onnx"))
    ap.add_argument("--coco", default=os.path.join(HERE, "coco_yolo.onnx"), help="'' to run only the agri model")
    a, _ = ap.parse_known_args()
    import rclpy
    from sensor_msgs.msg import Image
    from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
    cv2.setNumThreads(4)
    yolo = Yolo(a.model)
    coco = Yolo(a.coco, names=COCO, conf={n: COCO_CONF for n in HAZARDS}) if a.coco and os.path.exists(a.coco) else None
    rclpy.init()
    node = rclpy.create_node("agri_yolo")
    pubs = {"crop": node.create_publisher(Detection2DArray, "/agri/detections", 10),
            "safety": node.create_publisher(Detection2DArray, "/agri/safety/detections", 10)}
    latest = {"crop": None, "safety": None}
    cv = threading.Condition()

    def on_image(cam):
        def cb(m):
            with cv:
                latest[cam] = m; cv.notify()
        return cb

    node.create_subscription(Image, "/agri/camera", on_image("crop"), 2)
    node.create_subscription(Image, "/agri/safety_camera", on_image("safety"), 2)
    def spin():
        try:
            rclpy.spin(node)
        except Exception:                          # the context goes away on Ctrl-C / launch shutdown: not an error
            pass
    threading.Thread(target=spin, daemon=True).start()
    node.get_logger().info(f"YOLO {os.path.basename(a.model)} ready: /agri/camera -> /agri/detections, "
                           "/agri/safety_camera -> /agri/safety/detections")
    stats = {"n": 0, "t": 0.0, "last": time.time()}
    turn = 0
    while rclpy.ok():
        with cv:
            while latest["crop"] is None and latest["safety"] is None:
                cv.wait(0.5)
                if not rclpy.ok():
                    return
            # the crop camera has priority; the forward camera is interleaved so neither starves
            order = ["crop", "safety"] if turn % 2 == 0 else ["safety", "crop"]
            cam = next(c for c in order if latest[c] is not None)
            m = latest[cam]; latest[cam] = None
        turn += 1
        img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)
        t0 = time.perf_counter()
        dets = yolo(img)
        if cam == "safety" and coco is not None:              # + anything else in the way (COCO classes)
            dets = [d_ for d_ in dets if d_[4] == "person"] + [d_ for d_ in coco(img) if d_[4] != "person" or
                                                               not any(_iou(d_, e_) > 0.4 for e_ in dets)]
        stats["t"] += time.perf_counter() - t0; stats["n"] += 1
        arr = Detection2DArray(); arr.header = m.header
        for x, y, w, h, name, sc in dets:
            if cam == "safety" and name not in HAZARDS:
                continue
            d = Detection2D(); d.header = m.header
            d.bbox.center.position.x = x + w / 2; d.bbox.center.position.y = y + h / 2
            d.bbox.size_x = w; d.bbox.size_y = h
            hyp = ObjectHypothesisWithPose(); hyp.hypothesis.class_id = name; hyp.hypothesis.score = sc
            d.results.append(hyp); arr.detections.append(d)
        pubs[cam].publish(arr)
        if time.time() - stats["last"] > 30:
            node.get_logger().info(f"{stats['n'] / (time.time() - stats['last']):.1f} frames/s, "
                                   f"{stats['t'] / max(stats['n'], 1) * 1000:.0f} ms per frame")
            stats.update(n=0, t=0.0, last=time.time())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:                      # stopped by the launch file at the end of the mission
        pass
