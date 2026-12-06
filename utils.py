"""Helper functions for the Road Damage app.

Loads the trained models, runs predictions, draws boxes and reads result files.
Everything runs on the CPU, so no NVIDIA GPU is needed.
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from torchvision import models

ROOT = Path(__file__).parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
SAMPLES_DIR = ROOT / "sample_images"

# Class order = alphabetical folder order used when the classifiers were trained.
CLASSES = ["damage_0", "damage_1", "damage_2", "damage_3", "damage_4", "normal"]

# Names shown in the app. Change these ONLY after you have checked what each
# class ID really looks like in the dataset (the dataset gave no class list).
DISPLAY_NAMES = {
    "damage_0": "damage_0",
    "damage_1": "damage_1",
    "damage_2": "damage_2",
    "damage_3": "damage_3",
    "damage_4": "damage_4",
    "normal": "normal",
}

# (display name) -> (architecture key, weight file)
CLS_MODELS = {
    "ResNet18": ("resnet18", "cls_resnet18.pth"),
    "MobileNetV2": ("mobilenet_v2", "cls_mobilenet_v2.pth"),
    "Simple CNN": ("simple_cnn", "cls_simple_cnn.pth"),
}
YOLO_FILE = "best.pt"
SSD_FILE = "det_ssdlite_best.pth"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PALETTE = [(230, 57, 70), (29, 161, 242), (46, 160, 90), (230, 160, 0),
           (155, 89, 182), (110, 120, 125)]


def label_name(cls_name):
    return DISPLAY_NAMES.get(cls_name, cls_name)


# ---------------------------------------------------------------- classifiers
class SimpleCNN(nn.Module):
    """Same small CNN that was trained in Colab (4 conv blocks + classifier)."""

    def __init__(self, n):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.3), nn.Linear(256, n))

    def forward(self, x):
        return self.head(self.features(x))


def _build_classifier(arch):
    n = len(CLASSES)
    if arch == "simple_cnn":
        return SimpleCNN(n)
    if arch == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, n)
        return m
    if arch == "mobilenet_v2":
        m = models.mobilenet_v2(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
        return m
    raise ValueError(arch)


def available_classifiers():
    return [k for k, (_, f) in CLS_MODELS.items() if (MODELS_DIR / f).exists()]


def load_classifier(display_name):
    arch, fname = CLS_MODELS[display_name]
    model = _build_classifier(arch)
    model.load_state_dict(torch.load(MODELS_DIR / fname, map_location="cpu", weights_only=True))
    return model.eval()


def preprocess(rgb):
    """Same steps as training: squash to 224x224, scale to 0-1, ImageNet normalise."""
    img = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    return torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0)


def classify(model, pil_img):
    x = preprocess(np.array(pil_img.convert("RGB")))
    t0 = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].numpy()
    return probs, (time.perf_counter() - t0) * 1000


# ------------------------------------------------------------------ detectors
def available_detectors():
    out = []
    if (MODELS_DIR / YOLO_FILE).exists():
        out.append("YOLOv8n")
    if (MODELS_DIR / SSD_FILE).exists():
        out.append("SSDLite (MobileNetV3)")
    return out


def load_yolo():
    from ultralytics import YOLO  # imported here so the other pages work without it
    return YOLO(str(MODELS_DIR / YOLO_FILE))


def load_ssd():
    from torchvision.models import MobileNet_V3_Large_Weights
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large
    # Must be built exactly like in training. With weights_backbone=None torchvision
    # builds a smaller backbone and the saved weights would not fit. The backbone
    # weights downloaded here (about 20 MB, once) are replaced by our own right after.
    m = ssdlite320_mobilenet_v3_large(weights=None,
                                      weights_backbone=MobileNet_V3_Large_Weights.DEFAULT,
                                      num_classes=6)
    m.load_state_dict(torch.load(MODELS_DIR / SSD_FILE, map_location="cpu", weights_only=True))
    return m.eval()


def detect_yolo(model, pil_img, conf):
    bgr = np.ascontiguousarray(np.array(pil_img.convert("RGB"))[:, :, ::-1])
    t0 = time.perf_counter()
    r = model.predict(bgr, imgsz=640, conf=conf, iou=0.6, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000
    return (r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int),
            r.boxes.conf.cpu().numpy(), ms)


def detect_ssd(model, pil_img, conf):
    model.score_thresh, model.nms_thresh = conf, 0.6
    t = TF.to_tensor(pil_img.convert("RGB"))
    t0 = time.perf_counter()
    with torch.no_grad():
        o = model([t])[0]
    ms = (time.perf_counter() - t0) * 1000
    # SSD labels are 1..5 (0 = background), our class IDs are 0..4
    return o["boxes"].numpy(), o["labels"].numpy().astype(int) - 1, o["scores"].numpy(), ms


def draw_boxes(rgb, boxes, class_ids, scores=None):
    """Draw boxes and labels (with confidence if given) on an RGB image."""
    img = rgb.copy()
    h, w = img.shape[:2]
    thick = max(2, w // 300)
    scale = max(0.5, w / 1200)
    for i, (b, c) in enumerate(zip(boxes, class_ids)):
        x1, y1, x2, y2 = [int(v) for v in b]
        col = PALETTE[int(c) % len(PALETTE)]
        text = label_name(CLASSES[int(c)])
        if scores is not None:
            text += f" {float(scores[i]):.2f}"
        cv2.rectangle(img, (x1, y1), (x2, y2), col, thick)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        top = max(y1 - th - 8, 0)
        cv2.rectangle(img, (x1, top), (x1 + tw + 6, top + th + 8), col, -1)
        cv2.putText(img, text, (x1 + 3, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (255, 255, 255), max(1, thick - 1), cv2.LINE_AA)
    return img


def detections_table(class_ids, scores):
    if len(class_ids) == 0:
        return pd.DataFrame(columns=["class", "confidence"])
    return pd.DataFrame({"class": [label_name(CLASSES[int(c)]) for c in class_ids],
                         "confidence": np.round(scores, 3)})


def read_yolo_labels(txt_path, width, height):
    """Read a YOLO label file -> pixel boxes and class IDs (the true boxes)."""
    boxes, ids = [], []
    if txt_path.exists():
        for line in txt_path.read_text().splitlines():
            p = line.split()
            if len(p) == 5:
                c, cx, cy, w, h = int(p[0]), *map(float, p[1:])
                boxes.append([(cx - w / 2) * width, (cy - h / 2) * height,
                              (cx + w / 2) * width, (cy + h / 2) * height])
                ids.append(c)
    return boxes, ids


def list_samples():
    if not SAMPLES_DIR.exists():
        return []
    return sorted(p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


# -------------------------------------------------------------------- results
def read_json(name):
    p = RESULTS_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


def read_csv(name):
    p = RESULTS_DIR / name
    return pd.read_csv(p) if p.exists() else None
