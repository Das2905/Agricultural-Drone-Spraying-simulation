"""Train the crop / weed / person YOLO on the images rendered in the Gazebo world, and export it to ONNX.

    .venv-yolo/bin/python gazebo/yolo/train.py [--data out/yolo_dataset/data.yaml] [--epochs 60]

Dataset: gazebo/yolo/capture_dataset.py (auto-labelled from the world's plant list and people poses).
Writes gazebo/yolo/agri_yolo.onnx (input 384x640, what detector_node.py loads) and the validation metrics.
"""
import os, json, shutil, argparse
import torch
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(ROOT, "out/yolo_dataset/data.yaml"))
ap.add_argument("--model", default=os.path.join(ROOT, "out/yolo_runs/yolo11n.pt"), help="COCO-pretrained start weights")
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--batch", type=int, default=8)
a = ap.parse_args()

dev = "mps" if torch.backends.mps.is_available() else "cpu"
model = YOLO(a.model)
model.train(data=a.data, epochs=a.epochs, imgsz=640, rect=False, batch=a.batch, device=dev, workers=2,
            project=os.path.join(ROOT, "out/yolo_runs"), name="agri", exist_ok=True, max_det=300,
            # the scene is rendered from known heights: mild scale changes, no vertical flips, colour jitter for light
            degrees=0.0, flipud=0.0, fliplr=0.5, scale=0.3, translate=0.1, mosaic=1.0, close_mosaic=10,
            hsv_h=0.015, hsv_s=0.5, hsv_v=0.35, patience=20, plots=True, verbose=False)
best = os.path.join(ROOT, "out/yolo_runs/agri/weights/best.pt")
m = YOLO(best)
r = m.val(data=a.data, imgsz=640, device=dev, max_det=300, plots=False, verbose=False)
names = r.names
metrics = {"mAP50": float(r.box.map50), "mAP50_95": float(r.box.map),
           "per_class": {names[i]: {"precision": float(r.box.p[k]), "recall": float(r.box.r[k]),
                                    "mAP50": float(r.box.ap50[k])} for k, i in enumerate(r.box.ap_class_index)}}
print(json.dumps(metrics, indent=1))
onnx = m.export(format="onnx", imgsz=[384, 640], opset=17, simplify=True, dynamic=False)
shutil.copy(onnx, os.path.join(HERE, "agri_yolo.onnx"))
json.dump(metrics, open(os.path.join(HERE, "agri_yolo_metrics.json"), "w"), indent=1)
print("exported", os.path.join(HERE, "agri_yolo.onnx"))
