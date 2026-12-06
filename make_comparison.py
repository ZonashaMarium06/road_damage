"""Section 7 - Model comparison tables and charts for the report.

Reads the saved result files in results/ and writes CSV tables and PNG charts to
results/comparison/. Needs no GPU. Run with:  python make_comparison.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent
RES = ROOT / "results"
OUT = RES / "comparison"
OUT.mkdir(exist_ok=True)


def read_json(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def bar(df, cols, title, ylabel, fname):
    ax = df[cols].plot(kind="bar", figsize=(8, 4.5))
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    plt.xticks(rotation=0)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8, padding=2)
    plt.tight_layout()
    plt.savefig(OUT / fname, dpi=150)
    plt.close()


# ---------------------------------------------------------------- classification
cls = pd.read_csv(RES / "classification_summary.csv").set_index("model")
cls.round(3).to_csv(OUT / "classification_table.csv")
print("\nCLASSIFICATION (test set)")
print(cls.round(3).to_string())

bar(cls, ["test_accuracy", "precision_macro", "recall_macro", "f1_macro"],
    "Classification quality on the test set", "score", "cls_quality.png")

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, col, title in zip(axes, ["model_size_mb", "inference_ms_per_image", "train_time_sec"],
                          ["Model size (MB)", "Inference (ms/image, T4 GPU)", "Training time (s)"]):
    cls[col].plot(kind="bar", ax=ax, color="#4c78a8")
    ax.set_title(title)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
    ax.bar_label(ax.containers[0], fmt="%.1f", fontsize=8, padding=2)
plt.tight_layout()
plt.savefig(OUT / "cls_size_speed_time.png", dpi=150)
plt.close()

# all training curves on one chart
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for m in cls.index:
    h = read_json(f"cls_{m}_history.json")
    if h:
        ep = range(1, len(h["val_acc"]) + 1)
        axes[0].plot(ep, h["val_loss"], label=m)
        axes[1].plot(ep, h["val_acc"], label=m)
axes[0].set_title("Validation loss")
axes[1].set_title("Validation accuracy")
for a in axes:
    a.set_xlabel("epoch")
    a.legend()
plt.tight_layout()
plt.savefig(OUT / "cls_validation_curves.png", dpi=150)
plt.close()

rows = []
for m in cls.index:
    r = read_json(f"cls_{m}_results.json")
    if r:
        for c, v in r["per_country_acc"].items():
            rows.append({"model": m, "country": c, "acc_6class": v,
                         "acc_normal_vs_damage": r["per_country_normal_vs_damage"][c]})
pc = pd.DataFrame(rows)
pc.to_csv(OUT / "classification_per_country.csv", index=False)
print("\nPER-COUNTRY ACCURACY")
print(pc.to_string(index=False))

# ------------------------------------------------------------------- detection
yolo_u = read_json("det_yolov8n_unified.json")
ssd = read_json("det_ssdlite_results.json")
yolo = read_json("det_yolov8n_results.json")
print("\nDETECTION")
if yolo_u and ssd:
    keys = ["mAP50", "mAP50_95", "precision_at_0.25", "recall_at_0.25", "f1_at_0.25",
            "mean_IoU_of_matches", "inference_ms_per_image", "model_size_mb", "params_millions", "device"]
    det = pd.DataFrame([yolo_u, ssd]).set_index("model")[keys]
    det.round(3).to_csv(OUT / "detection_table.csv")
    print(det.round(3).T.to_string())
    bar(det, ["mAP50", "mAP50_95", "precision_at_0.25", "recall_at_0.25"],
        "Detection quality on the test set (same scoring code)", "score", "det_quality.png")
    pcls = pd.DataFrame({"yolov8n": yolo_u["per_class_mAP50_95"], "ssdlite": ssd["per_class_mAP50_95"]})
    pcls.to_csv(OUT / "detection_per_class_map5095.csv")
    bar(pcls, list(pcls.columns), "Per-class mAP@50-95 (test)", "mAP50-95", "det_per_class.png")
else:
    print("SSD results not found. Writing the YOLOv8n table only (Ultralytics scoring).")
    det = pd.DataFrame([yolo]).set_index("model")
    det.round(3).to_csv(OUT / "detection_table.csv")
    print(det.round(3).T.to_string())
    pcls = pd.read_csv(RES / "det_yolov8n_per_class.csv").set_index("class")
    bar(pcls, ["mAP50", "mAP50-95"], "YOLOv8n per-class results (test)", "score", "det_per_class.png")

print("\nSaved tables and charts to:", OUT)
