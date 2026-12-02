"""Method, dataset, model settings, measured results, and limitations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st

from src.classes import class_names, mapping_config
from src.utils import load_config, project_path

st.set_page_config(page_title="About the Model · STREET LITTER AI", page_icon="🧠", layout="wide")
st.markdown(f"<style>{project_path('src/style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
config = load_config()

st.title("About the model")
st.markdown(
    """
    ### Method
    The project starts from the lightweight pretrained **YOLO26n** object detector,
    then fine-tunes it on TACO boxes converted from COCO coordinates. A fixed random
    seed splits source images into 70% training, 20% validation, and 10% testing.
    Live video uses the trained checkpoint and ByteTrack for short-term associations.
    """
)

st.markdown("### Dataset and class mapping")
st.write(
    "TACO is a real-world litter dataset with contextual images and COCO annotations. "
    "The editable map below uses exact source category names; uncertain material names "
    "are excluded rather than assigned by guesswork."
)
for item in mapping_config()["classes"]:
    with st.expander(item["name"]):
        st.write(", ".join(item.get("taco_categories", [])))

statistics_path = project_path(config["paths"]["dataset"]) / "statistics.json"
if statistics_path.is_file():
    stats = json.loads(statistics_path.read_text(encoding="utf-8"))
    st.markdown("#### Prepared dataset statistics")
    st.json(
        {
            "Source images": stats["source_images"],
            "Source annotations": stats["source_annotations"],
            "Mapped valid annotations": stats["mapped_valid_annotations"],
            "Ignored unmapped annotations": stats["ignored_unmapped_annotations"],
            "Invalid boxes": stats["invalid_boxes"],
            "Missing/invalid image files": stats["missing_or_invalid_image_files"],
            "Images in train/validation/test": stats["split"],
            "Mapped objects per class": stats["objects_per_target_class"],
        }
    )
else:
    st.info("Dataset statistics will appear after running scripts/prepare_taco.py.")

st.markdown("### Training configuration")
st.json(
    {
        "Architecture": config["training"]["pretrained_model"],
        "Requested epochs": config["training"]["epochs"],
        "Image size": config["training"]["imgsz"],
        "Initial confidence threshold": config["inference"]["confidence"],
        "Classes": class_names(),
        "Device": "CUDA when available; otherwise CPU",
    }
)

report_path = project_path(config["paths"]["reports"]) / "evaluation.json"
st.markdown("### Held-out test evaluation")
if report_path.is_file():
    report = json.loads(report_path.read_text(encoding="utf-8"))
    st.write(f"Evaluated on {report['test_images']} test images using {report['model']}.")
    metrics = st.columns(4)
    for column, (label, key) in zip(
        metrics,
        [
            ("Precision", "precision"),
            ("Recall", "recall"),
            ("mAP50", "map50"),
            ("mAP50–95", "map50_95"),
        ],
    ):
        column.metric(label, f"{report[key]:.3f}")
    st.dataframe(
        [
            {"Class": name, **values}
            for name, values in report["per_class"].items()
        ],
        hide_index=True,
        width="stretch",
    )
else:
    st.info("No test metrics are published here yet. Run python evaluate.py after training; no scores are prefilled.")

st.markdown("### Limitations")
st.markdown(
    """
    - TACO is relatively small, and some classes are rare or imbalanced.
    - The target grouping is an educational mapping; inspect the editable YAML before using results.
    - TACO camera views may not match a particular street or local waste stream.
    - Tracker IDs can change after occlusion or leave the frame. Session unique totals are estimates.
    - The model predicts visible appearance, not material composition or whether an object is actually litter.
    - No automatic GPS is used. A location appears only when manually provided while saving a session or camera capture.
    - Live video is not recorded. An annotated camera still is saved only after the explicit capture action; uploaded demo images remain in memory.
    """
)

