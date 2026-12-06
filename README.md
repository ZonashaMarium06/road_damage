# Road Damage Detection and Classification

Folder layout:

    road_damage_gui/
    ├── app.py                 Streamlit app
    ├── utils.py               model loading, prediction, drawing
    ├── make_comparison.py     builds comparison tables and charts (no GPU)
    ├── requirements.txt
    ├── models/                trained weights from Colab (best.pt, cls_*.pth, det_ssdlite_best.pth)
    ├── results/               result JSON/CSV/PNG files from Colab
    └── sample_images/         a few test images (+ matching .txt label files)

Run:

    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    python make_comparison.py
    streamlit run app.py
