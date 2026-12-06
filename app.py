"""Road Damage AI - Streamlit app.   Run with:  streamlit run app.py"""
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import utils as U

st.set_page_config(page_title="Road Damage AI", page_icon="🛣️", layout="wide")

ACCENT, NAVY = "#F59E0B", "#0F172A"
CHART_COLORS = [ACCENT, NAVY, "#14B8A6", "#94A3B8"]
NICE = {"resnet18": "ResNet18", "mobilenet_v2": "MobileNetV2", "simple_cnn": "Simple CNN",
        "yolov8n": "YOLOv8n", "ssdlite320_mobilenetv3": "SSDLite"}

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"], .stMarkdown {font-family: 'Inter', sans-serif;}
    .block-container {padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1250px;}
    #MainMenu, footer {visibility: hidden;}

    .hero {background: linear-gradient(120deg, #0F172A 0%, #1E293B 55%, #334155 100%);
           border-left: 6px solid #F59E0B; border-radius: 16px; padding: 26px 32px; margin-bottom: 24px;}
    .hero-title {color: #FFFFFF; font-size: 1.85rem; font-weight: 700; line-height: 1.2;}
    .hero-sub {color: #CBD5E1; font-size: 0.97rem; margin-top: 6px;}

    .kpi {background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 18px 20px;
          box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06); height: 100%;}
    .kpi .l {color: #64748B; font-size: 0.74rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em;}
    .kpi .v {color: #0F172A; font-size: 2.05rem; font-weight: 700; line-height: 1.25;}
    .kpi .s {color: #94A3B8; font-size: 0.82rem;}

    .sec {color: #0F172A; font-size: 1.08rem; font-weight: 600; margin: 26px 0 10px 0;}

    .pred {background: #0F172A; border-radius: 14px; padding: 20px 24px; margin-bottom: 10px;}
    .pred .l {color: #94A3B8; font-size: 0.74rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em;}
    .pred .v {color: #FFFFFF; font-size: 2rem; font-weight: 700; line-height: 1.3;}
    .pred .c {color: #F59E0B; font-size: 0.95rem; font-weight: 500;}

    .chip {display: inline-block; color: #FFFFFF; font-size: 0.85rem; font-weight: 600;
           border-radius: 999px; padding: 4px 14px; margin: 0 8px 8px 0;}
    .brand {font-size: 1.35rem; font-weight: 700; color: #0F172A; margin-bottom: 2px;}
    .brand-sub {font-size: 0.8rem; color: #64748B; margin-bottom: 18px;}
    button[data-baseweb="tab"] {font-weight: 600;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------- UI helpers
def hero(title, sub=""):
    st.markdown(f'<div class="hero"><div class="hero-title">{title}</div>'
                f'<div class="hero-sub">{sub}</div></div>', unsafe_allow_html=True)


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub or "&nbsp;"}</div></div>', unsafe_allow_html=True)


def section(title):
    st.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)


def hex_color(idx):
    return "#%02x%02x%02x" % U.PALETTE[int(idx) % len(U.PALETTE)]


def show_table(df, higher=(), lower=(), fmt="{:.3f}"):
    """Show a table with the best value in each column highlighted."""
    try:
        sty = df.style.format(fmt, na_rep="-")
        if higher:
            sty = sty.highlight_max(subset=list(higher), color="#FDE68A")
        if lower:
            sty = sty.highlight_min(subset=list(lower), color="#FDE68A")
        st.dataframe(sty, width="stretch")
    except Exception:
        st.dataframe(df, width="stretch")


# ------------------------------------------------------------ cached loaders
@st.cache_resource(show_spinner="Loading model...")
def get_classifier(name):
    return U.load_classifier(name)


@st.cache_resource(show_spinner="Loading YOLO...")
def get_yolo():
    return U.load_yolo()


@st.cache_resource(show_spinner="Loading SSD (first time downloads ~20 MB)...")
def get_ssd():
    return U.load_ssd()


def pick_image(key):
    """Photo upload, or one of the images in sample_images/."""
    samples = U.list_samples()
    options = ["Upload", "Sample"] if samples else ["Upload"]
    mode = st.radio("Image source", options, horizontal=True, key=f"mode_{key}")
    if mode == "Upload":
        f = st.file_uploader("Road photo", type=["jpg", "jpeg", "png"], key=f"up_{key}",
                             label_visibility="collapsed")
        if f is None:
            return None, None
        return ImageOps.exif_transpose(Image.open(f)).convert("RGB"), f.name
    name = st.selectbox("Sample image", [p.name for p in samples], key=f"sm_{key}",
                        label_visibility="collapsed")
    return Image.open(U.SAMPLES_DIR / name).convert("RGB"), name


# ------------------------------------------------------------------ dashboard
def page_dashboard():
    hero("Road Damage Detection & Classification",
         "RDD2022 road images  ·  PyTorch  ·  Ultralytics YOLO  ·  Streamlit")

    cls = U.read_csv("classification_summary.csv")
    yolo = U.read_json("det_yolov8n_unified.json") or U.read_json("det_yolov8n_results.json")
    ssd = U.read_json("det_ssdlite_results.json")

    c1, c2, c3, c4 = st.columns(4)
    if cls is not None and len(cls):
        b = cls.sort_values("f1_macro", ascending=False).iloc[0]
        kpi(c1, "Classification accuracy", f"{b['test_accuracy']:.1%}",
            f"{NICE.get(b['model'], b['model'])} · macro-F1 {b['f1_macro']:.3f}")
    else:
        kpi(c1, "Classification accuracy", "n/a")
    kpi(c2, "Detection mAP@50", f"{yolo['mAP50']:.3f}" if yolo else "n/a", "YOLOv8n · test set")
    kpi(c3, "Detection mAP@50-95", f"{yolo['mAP50_95']:.3f}" if yolo else "n/a", "YOLOv8n · test set")
    kpi(c4, "Dataset", "38,384", "images · 5 damage classes")

    section("Model results on the test set")
    a, b = st.columns(2)
    with a:
        st.markdown("**Classifiers · macro-F1**")
        if cls is not None:
            d = cls.assign(model=cls["model"].map(NICE)).set_index("model")[["f1_macro"]]
            st.bar_chart(d, color=ACCENT, height=300)
    with b:
        st.markdown("**Detectors · mAP@50**")
        rows = {NICE.get(r["model"], r["model"]): r["mAP50"] for r in (yolo, ssd) if r}
        if rows:
            st.bar_chart(pd.Series(rows, name="mAP50").to_frame(), color=NAVY, height=300)


# ------------------------------------------------------------ dataset & images
def page_dataset():
    hero("Dataset Explorer", "RDD2022 · YOLO-format labels · pre-split into train, validation and test")
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Images after cleaning", "38,384", "1 duplicate removed")
    kpi(c2, "Damage classes", "5", "IDs 0 to 4")
    kpi(c3, "Countries", "7", "Japan, Norway, India, US, Czech, China x2")
    kpi(c4, "Train / Val / Test", "26,868 / 5,758 / 5,758")

    t1, t2, t3 = st.tabs(["Overview", "Class balance", "Browse images"])
    with t1:
        a, b = st.columns(2)
        with a:
            section("Images by content")
            split = pd.DataFrame({"Normal": [8097, 1837, 1790], "One damage type": [10770, 2269, 2305],
                                  "Several types": [8001, 1652, 1663]}, index=["train", "val", "test"])
            split["Total"] = split.sum(axis=1)
            st.dataframe(split, width="stretch")
            section("Images by country")
            st.dataframe(pd.DataFrame({
                "Country": ["Japan", "Norway", "India", "United_States", "Czech", "China_Drone", "China_MotorBike"],
                "Images": [10506, 8161, 7706, 4805, 2829, 2401, 1977]}), hide_index=True,
                width="stretch")
        with b:
            section("Detection subset (YOLO, SSD)")
            st.dataframe(pd.DataFrame({"Images": [6000, 1499, 1500],
                                       "Without boxes": [1794, 490, 469]},
                                      index=["train", "val", "test"]), width="stretch")
            section("Classification subset (224 x 224)")
            st.dataframe(pd.DataFrame(
                {"damage_0": [1856, 385, 422], "damage_1": [313, 79, 53], "damage_2": [707, 167, 140],
                 "damage_3": [627, 128, 141], "damage_4": [602, 131, 127], "normal": [4105, 890, 883]},
                index=["train", "val", "test"]), width="stretch")
            st.caption("Class IDs are shown as in the dataset, which gives no class names.")

    with t2:
        counts = pd.DataFrame({"train": [18201, 8386, 7527, 7554, 4628],
                               "val": [3890, 1769, 1553, 1564, 965],
                               "test": [3925, 1675, 1537, 1587, 951]},
                              index=[f"damage_{i}" for i in range(5)])
        st.bar_chart(counts, color=CHART_COLORS[:3], height=380)
        with st.expander("Show numbers"):
            st.dataframe(counts, width="stretch")

    with t3:
        samples = U.list_samples()
        if not samples:
            st.info("Add images to the sample_images folder (with their .txt label files) to browse them here.")
        else:
            name = st.selectbox("Image", [p.name for p in samples], key="explore",
                                label_visibility="collapsed")
            path = U.SAMPLES_DIR / name
            img = np.array(Image.open(path).convert("RGB"))
            boxes, ids = U.read_yolo_labels(path.with_suffix(".txt"), img.shape[1], img.shape[0])
            a, b = st.columns(2)
            a.image(img, caption="Original", width="stretch")
            if path.with_suffix(".txt").exists():
                b.image(U.draw_boxes(img, boxes, ids) if boxes else img,
                        caption=f"True boxes: {len(boxes)}" if boxes else "No damage annotated",
                        width="stretch")


# ------------------------------------------------------------- classification
def page_classification():
    hero("Image Classification", "Normal road or one of five damage types")
    avail = U.available_classifiers()
    if not avail:
        st.error("No classifier weights found in the models folder.")
        return

    with st.container(border=True):
        model_name = st.selectbox("Model", avail)
        img, name = pick_image("cls")
    if img is None:
        st.info("Upload a photo or choose a sample to classify.")
        return

    probs, ms = U.classify(get_classifier(model_name), img)
    order = np.argsort(probs)[::-1]
    conf = float(probs[order[0]])

    a, b = st.columns(2)
    a.image(img, width="stretch")
    with b:
        st.markdown(f'<div class="pred"><div class="l">Predicted class</div>'
                    f'<div class="v">{U.label_name(U.CLASSES[order[0]])}</div>'
                    f'<div class="c">{conf:.1%} confidence · {ms:.0f} ms on this CPU</div></div>',
                    unsafe_allow_html=True)
        st.progress(conf)
        st.bar_chart(pd.DataFrame({"probability": probs}, index=[U.label_name(c) for c in U.CLASSES]),
                     color=ACCENT, height=250)
        if conf < 0.5:
            st.warning("Low confidence: the top choice is under 50%.")

    with st.expander("Compare all models on this image"):
        rows = []
        for m in avail:
            p, t = U.classify(get_classifier(m), img)
            i = int(np.argmax(p))
            rows.append({"Model": m, "Prediction": U.label_name(U.CLASSES[i]),
                         "Confidence": f"{p[i]:.1%}", "Time (ms)": round(t)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    with st.expander("About these models"):
        st.write("Trained on 224 x 224 images with a single damage type or none, from Czech Republic, "
                 "India, Japan and Norway. Other cameras, other countries, or roads with several damage "
                 "types are outside what they learned.")


# ------------------------------------------------------------------ detection
def page_detection():
    hero("Damage Detection", "Boxes, class labels and confidence scores")
    avail = U.available_detectors()
    if not avail:
        st.error("No detector weights found in the models folder.")
        return

    with st.container(border=True):
        c0, c1 = st.columns(2)
        model_name = c0.selectbox("Model", avail,
                                  help="SSDLite uses the best checkpoint saved during training and "
                                       "works at 320 px, so thin cracks are harder for it.")
        conf = c1.slider("Confidence threshold", 0.05, 0.90, 0.25, 0.05,
                         help="Boxes scoring lower than this are hidden.")
        img, name = pick_image("det")
    if img is None:
        st.info("Upload a photo or choose a sample to run detection.")
        return

    with st.spinner("Detecting..."):
        if model_name == "YOLOv8n":
            boxes, ids, scores, ms = U.detect_yolo(get_yolo(), img, conf)
        else:
            boxes, ids, scores, ms = U.detect_ssd(get_ssd(), img, conf)
    out = U.draw_boxes(np.array(img), boxes, ids, scores)

    a, b = st.columns([2, 1])
    a.image(out, width="stretch")
    with b:
        kpi(st, "Detections", str(len(ids)), f"{ms:.0f} ms on this CPU")
        section("By class")
        if len(ids):
            chips = "".join(f'<span class="chip" style="background:{hex_color(c)}">'
                            f'{U.label_name(U.CLASSES[c])} · {n}</span>'
                            for c, n in sorted(Counter(ids.tolist()).items()))
            st.markdown(chips, unsafe_allow_html=True)
        else:
            st.success("Nothing detected at this threshold.")
    if len(ids):
        with st.expander("All detections"):
            st.dataframe(U.detections_table(ids, scores).sort_values("confidence", ascending=False),
                         hide_index=True, width="stretch")


# ----------------------------------------------------------------- comparison
def page_comparison():
    hero("Model Comparison", "Test-set results from the real training runs")
    t1, t2 = st.tabs(["Classification", "Detection"])

    with t1:
        cls = U.read_csv("classification_summary.csv")
        if cls is None:
            st.warning("classification_summary.csv not found in the results folder.")
        else:
            cls = cls.assign(model=cls["model"].map(lambda m: NICE.get(m, m))).set_index("model")
            table = cls.rename(columns={
                "test_accuracy": "Accuracy", "precision_macro": "Precision", "recall_macro": "Recall",
                "f1_macro": "F1 (macro)", "f1_weighted": "F1 (weighted)", "train_time_sec": "Train time (s)",
                "best_epoch": "Best epoch", "inference_ms_per_image": "Speed (ms)",
                "model_size_mb": "Size (MB)", "params_millions": "Params (M)"})
            show_table(table, higher=["Accuracy", "Precision", "Recall", "F1 (macro)", "F1 (weighted)"],
                       lower=["Train time (s)", "Speed (ms)", "Size (MB)", "Params (M)"])
            st.caption("Best value per column is highlighted. Speed was measured on a Colab T4 GPU, one image at a time.")

            section("Quality")
            st.bar_chart(table[["Accuracy", "Precision", "Recall", "F1 (macro)"]],
                         color=CHART_COLORS, height=320)
            a, b, c = st.columns(3)
            for col, key, title in [(a, "Size (MB)", "Model size (MB)"), (b, "Speed (ms)", "Speed (ms / image)"),
                                    (c, "Train time (s)", "Training time (s)")]:
                col.markdown(f"**{title}**")
                col.bar_chart(table[[key]], color=NAVY, height=220)

            rows = []
            for key in ["simple_cnn", "resnet18", "mobilenet_v2"]:
                r = U.read_json(f"cls_{key}_results.json")
                if r:
                    for country, v in r["per_country_acc"].items():
                        rows.append({"Model": NICE[key], "Country": country, "6-class": v,
                                     "Normal vs damage": r["per_country_normal_vs_damage"][country]})
            if rows:
                section("Accuracy by country")
                pc = pd.DataFrame(rows)
                x, y = st.columns(2)
                x.markdown("**6-class**")
                x.dataframe(pc.pivot(index="Model", columns="Country", values="6-class").round(3),
                            width="stretch")
                y.markdown("**Normal vs damage** (chance = 0.50)")
                y.dataframe(pc.pivot(index="Model", columns="Country", values="Normal vs damage").round(3),
                            width="stretch")

            section("Training curves and confusion matrix")
            inv = {v: k for k, v in NICE.items()}
            sel = st.radio("Model", list(cls.index), horizontal=True, label_visibility="collapsed")
            p1, p2 = st.columns(2)
            for col, suffix in [(p1, "curves"), (p2, "confusion")]:
                p = U.RESULTS_DIR / f"cls_{inv[sel]}_{suffix}.png"
                if p.exists():
                    col.image(str(p), width="stretch")

    with t2:
        yolo_u = U.read_json("det_yolov8n_unified.json")
        ssd = U.read_json("det_ssdlite_results.json")
        yolo_old = U.read_json("det_yolov8n_results.json")
        if yolo_u and ssd:
            rows = {"mAP@50": "mAP50", "mAP@50-95": "mAP50_95", "Precision": "precision_at_0.25",
                    "Recall": "recall_at_0.25", "F1": "f1_at_0.25", "Mean IoU (matches)": "mean_IoU_of_matches",
                    "Speed (ms)": "inference_ms_per_image", "Params (M)": "params_millions"}
            tab = pd.DataFrame({NICE[r["model"]]: {k: r[v] for k, v in rows.items()} for r in (yolo_u, ssd)})
            lower = {"Speed (ms)", "Params (M)"}

            def hl(row):
                best = row.idxmin() if row.name in lower else row.idxmax()
                return ["background-color: #FDE68A; font-weight: 600" if c == best else "" for c in row.index]
            try:
                st.dataframe(tab.style.apply(hl, axis=1).format("{:.3f}"), width="stretch")
            except Exception:
                st.dataframe(tab, width="stretch")
            st.caption("Same test images and same scoring code for both. Precision, recall and IoU at "
                       "confidence 0.25 and IoU 0.5. Speed: one image on a Colab CPU, file to final boxes.")

            section("Quality")
            st.bar_chart(tab.loc[["mAP@50", "mAP@50-95", "Precision", "Recall"]],
                         color=[ACCENT, NAVY], height=320)

            section("mAP@50-95 by class")
            pcls = pd.DataFrame({NICE[r["model"]]: r["per_class_mAP50_95"] for r in (yolo_u, ssd)})
            st.bar_chart(pcls, color=[ACCENT, NAVY], height=300)
        elif yolo_old:
            st.dataframe(pd.DataFrame([yolo_old]).set_index("model").round(3), width="stretch")
            st.info("SSD results are not in the results folder yet.")
        for fname, title in [("det_ssdlite_examples.png", "SSDLite example detections"),
                             ("det_yolov8n_examples.png", "YOLOv8n example detections")]:
            p = U.RESULTS_DIR / fname
            if p.exists():
                with st.expander(title):
                    st.image(str(p), width="stretch")


# ----------------------------------------------------------------------- main
PAGES = {"Dashboard": page_dashboard, "Dataset Explorer": page_dataset,
         "Classification": page_classification, "Detection": page_detection,
         "Model Comparison": page_comparison}

st.sidebar.markdown('<div class="brand">🛣️ Road Damage AI</div>'
                    '<div class="brand-sub">Computer Vision Project</div>', unsafe_allow_html=True)
choice = st.sidebar.radio("Navigate", list(PAGES), label_visibility="collapsed")
PAGES[choice]()
