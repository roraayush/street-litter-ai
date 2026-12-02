"""Live webcam inference and explicit session reporting."""

from __future__ import annotations

import hashlib
import sys
import uuid
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
from streamlit_webrtc import webrtc_streamer

from src.classes import class_names
from src.capture_store import save_frame_capture
from src.database import save_session
from src.utils import load_config, project_path
from src.video_processor import LitterVideoProcessor

st.set_page_config(page_title="Live Detection · STREET LITTER AI", page_icon="📷", layout="wide")
css = project_path("src/style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
config = load_config()

st.title("Live litter detection")
st.caption(
    "Run the trained model in your browser camera. Frames are not recorded; a still is saved only when you choose Capture and Save Frame."
)
model_path = project_path(config["inference"]["model"])
if not model_path.is_file():
    st.error(
        f"Custom model weights are missing at {model_path}. Train the TACO model first. "
        "This page will not substitute a generic COCO detector."
    )
    st.code("python scripts/download_dataset.py\npython scripts/prepare_taco.py\npython train.py --epochs 80 --imgsz 640")
    st.stop()

controls = st.columns([1, 1, 1.4])
with controls[0]:
    confidence = st.slider(
        "Confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(config["inference"]["confidence"]),
        step=0.05,
    )
with controls[1]:
    image_size = st.select_slider(
        "Inference image size",
        options=[320, 416, 512, 640, 768],
        value=int(config["inference"]["imgsz"]),
    )
with controls[2]:
    enabled = st.checkbox("Enable browser camera", key="enable_live_camera")

if enabled and not st.session_state.get("_live_camera_enabled", False):
    st.session_state["live_processor"] = None
    st.session_state["live_saved_session"] = None
    st.session_state["_live_camera_session_key"] = str(uuid.uuid4())
st.session_state["_live_camera_enabled"] = enabled

ctx = None
if enabled:
    st.info(
        "Choose the camera allowed by your browser when prompted. Camera device access is "
        "controlled by the browser and operating system."
    )
    ctx = webrtc_streamer(
        key="street-litter-live",
        video_processor_factory=lambda: LitterVideoProcessor(
            confidence=confidence,
            image_size=int(image_size),
        ),
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )
    if ctx.video_processor is not None:
        st.session_state["live_processor"] = ctx.video_processor
        ctx.video_processor.set_settings(confidence, int(image_size))

@st.fragment(run_every="1s" if enabled else None)
def render_live_statistics():
    processor = st.session_state.get("live_processor")
    snapshot = processor.snapshot() if processor is not None else None
    is_playing = bool(ctx is not None and ctx.state.playing)
    if not snapshot:
        st.markdown(
            '<div class="soft-panel"><b>Ready when you are</b><br>'
            '<span class="section-note">Enable the browser camera, then use the Start button in the camera panel. '
            'Use its Stop button before saving a report.</span></div>',
            unsafe_allow_html=True,
        )
        return
    if snapshot.get("error"):
        st.error(snapshot["error"])
    stats = st.columns(5)
    live_metrics = [
        ("Live FPS", f"{snapshot['fps']:.1f}"),
        ("Inference", f"{snapshot['inference_ms']:.1f} ms"),
        ("Current frame", str(snapshot["current_frame_count"])),
        ("Session tracked", str(snapshot["total_unique_tracks"])),
        ("Average confidence", f"{snapshot['average_confidence']:.1%}"),
    ]
    for column, (label, value) in zip(stats, live_metrics):
        column.markdown(
            f'<div class="card"><div class="card-label">{label}</div>'
            f'<div class="card-value">{value}</div></div>',
            unsafe_allow_html=True,
        )
    st.write("")
    current, unique = st.columns(2, gap="large")
    current_counts = snapshot["current_frame_categories"]
    if snapshot["current_frame_count"] == 0:
        current.info("No litter detected in the current frame.")
    current.markdown("#### Current frame category count")
    current.dataframe(
        pd.DataFrame(
            [{"Category": name, "Objects": current_counts.get(name, 0)} for name in class_names()]
        ),
        hide_index=True,
        width="stretch",
    )
    unique.markdown("#### Session unique track count")
    unique.dataframe(
        pd.DataFrame(
            [{"Category": name, "Tracked IDs": snapshot["category_counts"].get(name, 0)} for name in class_names()]
        ),
        hide_index=True,
        width="stretch",
    )
    st.markdown(
        "Session unique counts use tracker IDs. Occlusion or ID changes can cause duplicate "
        "or missed tracks, so they are estimates rather than guaranteed physical-object counts."
    )
    if processor is not None and snapshot["has_frames"]:
        st.markdown("#### Capture and save a frame")
        st.caption(
            "This saves one annotated JPG and its detection summary locally. Location is optional and entered manually; coordinates are stored with the capture record, not embedded in the JPG. Video is not saved."
        )
        with st.form("save_live_frame_capture"):
            add_capture_location = st.checkbox(
                "Attach manually supplied coordinates", key="capture_add_location"
            )
            capture_coord_cols = st.columns(2)
            capture_latitude_text = capture_coord_cols[0].text_input(
                "Capture latitude",
                value="",
                placeholder="e.g. 12.9716",
                disabled=not add_capture_location,
                key="capture_latitude",
            )
            capture_longitude_text = capture_coord_cols[1].text_input(
                "Capture longitude",
                value="",
                placeholder="e.g. 77.5946",
                disabled=not add_capture_location,
                key="capture_longitude",
            )
            capture_clicked = st.form_submit_button(
                "Capture and Save Frame", type="primary"
            )
        if capture_clicked:
            try:
                capture_latitude = capture_longitude = None
                if add_capture_location:
                    if not capture_latitude_text.strip() or not capture_longitude_text.strip():
                        raise ValueError("Enter both coordinates or turn off the location option.")
                    capture_latitude = float(capture_latitude_text)
                    capture_longitude = float(capture_longitude_text)
                capture_data = processor.capture_frame()
                if capture_data is None:
                    raise ValueError("Wait for the camera to process a frame, then try again.")
                capture_id = save_frame_capture(
                    capture_data["image"],
                    session_id=capture_data["session_id"],
                    captured_at=capture_data["captured_at"],
                    category_counts=capture_data["category_counts"],
                    average_confidence=capture_data["average_confidence"],
                    inference_ms=capture_data["inference_ms"],
                    latitude=capture_latitude,
                    longitude=capture_longitude,
                )
                st.session_state["last_saved_frame_capture"] = capture_id
                st.success(
                    f"Frame saved as {capture_id}. Open Saved Captures to view or download it."
                )
            except Exception as exc:
                st.error(f"Could not save the camera frame: {exc}")
    if not snapshot["has_frames"]:
        st.info("Start the camera and let it process frames before saving a session report.")
    elif not is_playing:
        st.markdown("#### Save session report")
        st.caption("Only aggregate counts, timing, confidence, and optional coordinates are saved.")
        with st.form("save_live_session"):
            add_location = st.checkbox("Add manually supplied coordinates")
            coord_cols = st.columns(2)
            latitude_text = coord_cols[0].text_input(
                "Latitude", value="", placeholder="e.g. 12.9716", disabled=not add_location
            )
            longitude_text = coord_cols[1].text_input(
                "Longitude", value="", placeholder="e.g. 77.5946", disabled=not add_location
            )
            save_clicked = st.form_submit_button(
                "Save Session Report",
                type="primary",
                disabled=st.session_state.get("live_saved_session") is not None,
            )
        if save_clicked:
            try:
                latitude = longitude = None
                if add_location:
                    if not latitude_text.strip() or not longitude_text.strip():
                        raise ValueError("Enter both coordinates or turn off the location option.")
                    latitude = float(latitude_text)
                    longitude = float(longitude_text)
                session_id = save_session(
                    snapshot,
                    snapshot["category_counts"],
                    latitude if add_location else None,
                    longitude if add_location else None,
                )
                st.session_state["live_saved_session"] = session_id
                st.success(f"Session report saved: {session_id}")
            except Exception as exc:
                st.error(f"Could not save the session report: {exc}")
        saved = st.session_state.get("live_saved_session")
        if saved:
            st.success(f"Saved session {saved}")


render_live_statistics()

st.divider()
st.subheader("Try a single image")
st.caption(
    "Use this mode for a quick demo without a webcam. The image is processed in memory and is not saved."
)
uploaded_image = st.file_uploader(
    "Choose a litter image",
    type=["jpg", "jpeg", "png", "webp"],
    max_upload_size=20,
    key="single_image_demo_upload",
)
if uploaded_image is not None:
    try:
        import cv2
        import numpy as np
        from PIL import Image

        image_bytes = uploaded_image.getvalue()
        cache_key = hashlib.sha256(
            image_bytes + f"|{confidence}|{int(image_size)}".encode("utf-8")
        ).hexdigest()
        demo_result = st.session_state.get("single_image_demo_result")
        if not demo_result or demo_result.get("key") != cache_key:
            rgb_image = np.asarray(Image.open(uploaded_image).convert("RGB"))
            bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
            from src.detector import LitterDetector

            demo_detector = st.session_state.get("single_image_demo_detector")
            if demo_detector is None:
                demo_detector = LitterDetector(model_path=model_path)
                st.session_state["single_image_demo_detector"] = demo_detector
            with st.spinner("Running the trained litter detector…"):
                detections, annotated_bgr, inference_ms = demo_detector.predict(
                    bgr_image,
                    confidence=confidence,
                    image_size=int(image_size),
                )
            demo_result = {
                "key": cache_key,
                "annotated_rgb": cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB),
                "detections": detections,
                "inference_ms": inference_ms,
            }
            st.session_state["single_image_demo_result"] = demo_result

        detections = demo_result["detections"]
        image_col, count_col = st.columns([1.5, 1], gap="large")
        image_col.image(
            demo_result["annotated_rgb"],
            caption="Model predictions (class and confidence)",
            width="stretch",
        )
        count_col.metric("Detected objects", len(detections))
        count_col.metric("Inference", f"{demo_result['inference_ms']:.1f} ms")
        category_counts = Counter(item.class_name for item in detections)
        count_col.dataframe(
            pd.DataFrame(
                [{"Category": name, "Detections": category_counts.get(name, 0)} for name in class_names()]
            ),
            hide_index=True,
            width="stretch",
        )
        if detections:
            st.markdown("#### Detection details")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Category": item.class_name,
                            "Confidence": f"{item.confidence:.1%}",
                            "Box (left, top, right, bottom)": ", ".join(
                                f"{coordinate:.0f}" for coordinate in item.bbox_xyxy
                            ),
                        }
                        for item in detections
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("No litter was found above the selected confidence threshold.")
    except Exception as exc:
        st.error(f"Could not process that image: {exc}")

