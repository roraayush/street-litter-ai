# College Project Report — STREET LITTER AI

## Abstract

This project builds a computer vision pipeline for detecting visible litter in street and public-area images. It converts Trash Annotations in Context (TACO) COCO labels into a six-class YOLO dataset, fine-tunes YOLO26n, evaluates the checkpoint on a held-out test split, and demonstrates live webcam and single-image inference. A Streamlit application reports predictions, stores aggregate session summaries, and saves annotated camera stills only after explicit user actions. Optional map markers use manually supplied coordinates. Evaluation values below were measured from the completed run.

## Problem statement

Street-cleaning teams and community groups may need repeatable observations of visible litter. Manual counting is time-consuming, while unstructured camera footage is difficult to summarize. An object-detection system can support observation by identifying visible waste items, assigning broad categories, and saving session-level counts for review.

## Objectives

1. Build a reproducible COCO-to-YOLO data pipeline.
2. Map source TACO classes transparently into six litter categories.
3. Train and evaluate a custom YOLO26 detector.
4. Track objects across live frames and estimate session unique counts.
5. Store aggregate session reports and explicitly captured stills without recording video.
6. Display actual saved statistics, captures, and optional manually supplied locations.

## Literature review outline

- **Object detection:** Review one-stage detection and grid-based localization, then compare detection precision, recall, and mAP as evaluation measures.
- **YOLO family:** Review the Ultralytics YOLO framework and the YOLO26 model card and training interface.
- **Litter datasets:** Review TACO's contextual images, COCO annotations, hierarchical taxonomy, and class imbalance.
- **Object tracking:** Review ByteTrack's association of detections between frames and how track IDs support short-term counting.
- **Data leakage:** Explain why image-level splitting keeps all annotations from one source image in a single split.
- **Responsible deployment:** Discuss location privacy, limitations of manually entered GPS, and the risk of treating model counts as ground truth.

## System requirements

### Hardware

- Windows 10 or later, or a compatible Linux system.
- 8 GB RAM recommended; additional memory improves dataset preparation and CPU training.
- NVIDIA GPU with compatible PyTorch/CUDA build recommended. CPU mode is supported.
- Webcam for live demonstration; the single-image demo works without one.
- Free disk space for the raw TACO images, prepared copies, checkpoints, and run outputs.

### Software

- Python 3.12 with the pinned project dependencies.
- PyTorch and Ultralytics YOLO26.
- OpenCV, NumPy, Pandas, Pillow.
- Streamlit, Streamlit-WebRTC, Plotly, Folium, Streamlit-Folium.
- SQLite (included with Python), PyYAML, pytest.

## Functional requirements

- Download official TACO annotations and source image URLs.
- Map exact TACO categories to six target classes.
- Validate and normalize bounding boxes.
- Split by image into 70% train, 20% validation, 10% test with fixed seed.
- Fine-tune YOLO26n, save best and final weights, and allow resume.
- Evaluate the test split and generate measured metrics and plots.
- Run browser or local webcam inference using custom-trained weights.
- Upload one image for an annotated single-image demonstration without storing it.
- Capture and save one annotated live-camera still with current-frame counts and optional manual coordinates.
- Display bounding boxes, class, confidence, frame counts, track totals, inference time, and FPS.
- Store only explicitly saved session summaries and optional manually entered coordinates.
- Search, review, delete with confirmation, and export session records.

## Non-functional requirements

- Missing model weights produce an understandable error and never trigger generic-model fallback.
- Invalid annotations and failed image downloads are logged and counted.
- Database writes use SQL parameters and referential constraints.
- Streamlit methods are not called inside the WebRTC frame callback.
- Camera video is never recorded; still images are saved only after an explicit capture action.
- Uploaded single-image demo files are processed in memory and are not persisted.
- Analytics use actual SQLite values and show an empty state before any session is saved.
- Project paths are resolved relative to the project root for Windows compatibility.

## Proposed solution and methodology

1. Fetch the official TACO COCO annotation file and source image files.
2. Read the exact category mapping from **config/class_mapping.yaml**.
3. Skip unrecognized categories without guessing; report ignored annotation counts.
4. Validate source image readability and COCO boxes; clip partial boxes to image bounds and reject degenerate boxes.
5. Keep only images with at least one valid mapped object.
6. Shuffle source image IDs with seed 42 and assign each original image to exactly one split.
7. Write normalized YOLO labels and **data.yaml**; save class counts and image attribution records.
8. Fine-tune YOLO26n with configurable image size, batch, device, workers, augmentation, and resumable checkpoints.
9. Run test evaluation on the held-out test images; save precision, recall, mAP, per-class values, timing, and plots.
10. Use the trained checkpoint for live inference. ByteTrack IDs are accumulated in memory for session-level estimated counts.
11. Save session aggregates only after user action. Query SQLite records for charts, history, CSV exports, and optional mapping.

## System architecture

~~~mermaid
flowchart TD
    A[TACO annotations and images] --> B[Download and validate]
    B --> C[Exact six-class mapping]
    C --> D[COCO to YOLO conversion]
    D --> E[Image-level train val test split]
    E --> F[YOLO26n training]
    F --> G[Custom best.pt]
    G --> H[Live webcam inference]
    H --> I[ByteTrack associations]
    I --> J[Current-frame and session counts]
    J -->|User chooses capture| K[Annotated still + SQLite metadata]
    K --> L[Capture gallery and optional map]
    J -->|User chooses save report| M[SQLite session summary]
    M --> N[Analytics, history, CSV, optional map]
    E --> M[Held-out test evaluation]
~~~

## Use-case diagram description

**Actor: Project operator**

- Prepare data: download TACO, inspect counts, and build the YOLO split.
- Train model: configure epochs, image size, batch, device, and resume behavior.
- Evaluate model: read test-level and per-class metrics.
- Detect litter: start and stop a browser or local camera, tune confidence and image size, inspect frame counts.
- Save a still: explicitly capture one annotated live frame, optionally enter coordinates, and review or delete it in the capture gallery.
- Save report: explicitly store a session aggregate and optional coordinates.
- Review history: search by date/session/location, inspect category counts, export CSV, or confirm deletion.
- Explore hotspots: view markers for sessions with manually entered coordinates.

## Data-flow diagram description

The data-preparation flow reads TACO's COCO JSON and source images, validates mapped labels and image files, and emits YOLO image/label folders plus statistics and a source attribution manifest. Training consumes only the train/validation folders and writes model checkpoints and plots. Evaluation consumes the test split and writes measured metrics. Live inference reads camera frames in memory, runs the custom model and tracker, and keeps one replaceable annotated frame for the explicit capture action. After the operator chooses **Capture and Save Frame**, an annotated JPG is written to the local captures folder and its counts, optional manual coordinates, time, and session ID go into SQLite. No continuous video is saved. A separate database insert stores aggregate session statistics only after **Save Session Report**.

## Database design

### detection_sessions

session_id (primary key), start_time, end_time, duration, total_unique_tracks, average_confidence, latitude, and longitude.

### category_statistics

id (primary key), session_id (foreign key with cascade delete), category_name, and object_count. A unique constraint prevents duplicate category rows in one session.

### frame_captures

capture_id (primary key), live session ID, capture time, relative image path, category-count JSON, total detections, average confidence, inference time, and optional manually supplied latitude and longitude. The annotated image is a local JPG under **captures/**; deleting a capture removes both its metadata and image.

## Test cases

| Case | Input/action | Expected result |
|---|---|---|
| Exact class mapping | Mapped and unknown TACO category names | Exact configured match; unknown category returns no class |
| Box conversion | Valid COCO [x,y,w,h] box | Normalized YOLO center and size values |
| Edge clipping | Box crossing image bounds | Box is clipped to image extent |
| Invalid box | Zero size, non-finite, or out-of-image box | Rejected and counted during preparation |
| Image split | Fixed image ID set and seed | Reproducible disjoint 70/20/10 split |
| Confidence threshold | Detections above and below threshold | Only detections meeting threshold remain |
| Track deduplication | Same ByteTrack ID across frames | Session unique total increments once |
| Database insertion | Valid summary and category counts | Session and category rows can be retrieved |
| Coordinate validation | Incomplete or out-of-range coordinates | Save is rejected with a validation error |
| Cascading delete | Delete a stored session | Session and category rows are removed |
| Empty analytics | No saved reports | Dashboard shows an empty state, not sample data |
| Missing model | No models/best.pt | Clear message; no alternate detector is loaded |
| Webcam permission | Deny browser camera permission | Camera does not start; user can change browser permission and retry |
| Single-image demo | Upload a prepared test image | Annotated prediction and counts appear; file is not written to disk |
| Live still capture | Submit Capture and Save Frame with optional coordinates | One annotated JPG and its metadata are stored; no video is recorded |

Automated tests are in **tests/** and can run with python -m pytest -q.

## Results

The completed training run used the 1,470 prepared images (1,029 train, 294 validation, and 147 test) and 4,583 mapped boxes. Training requested 80 epochs and stopped at epoch 64 under the configured early-stopping patience. The best checkpoint is saved as **models/best.pt**.

Held-out test results from **reports/evaluation.json**:

| Measure | Result |
|---|---:|
| Test images / annotations | 147 / 434 |
| Precision | 0.307 |
| Recall | 0.262 |
| mAP50 | 0.205 |
| mAP50–95 | 0.135 |
| GPU inference per image | 9.7 ms |
| Approximate full-pipeline rate | 71.7 FPS |

| Class | Test boxes | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|
| Plastic | 170 | 0.377 | 0.447 | 0.357 | 0.261 |
| Paper and Cardboard | 53 | 0.378 | 0.415 | 0.333 | 0.260 |
| Metal | 70 | 0.342 | 0.257 | 0.212 | 0.132 |
| Glass | 11 | 0.172 | 0.182 | 0.103 | 0.057 |
| Cigarette Waste | 73 | 0.190 | 0.151 | 0.118 | 0.046 |
| Other Litter | 57 | 0.382 | 0.123 | 0.107 | 0.057 |

These are prototype results, with low overall recall and weak results for several classes. Glass has only 11 test boxes, so its score is particularly uncertain. The model is suitable for demonstrating the pipeline and reviewing predictions; it should not be used as ground truth for cleanup decisions. Class imbalance, source-image quality, lighting, object size, occlusion, and differences between TACO photos and a demonstration camera can affect performance. All app pages and single-image inference were exercised successfully. The capture button, image-store round trip, metadata, and delete path passed tests using a synthetic frame. A local webcam could not be opened through OpenCV in this environment, so browser camera permission and device selection should be checked on the presentation computer.

## Limitations

- A small dataset and sparse target categories can make scores unstable.
- The class map is an educational grouping of a hierarchical source taxonomy.
- TACO images may not represent local litter or camera placement.
- ByteTrack IDs may switch after occlusion, loss, or re-entry; unique counts are estimates.
- Object appearance does not prove that an item is discarded or identify its material with certainty.
- Browser location is not read automatically; map records depend on manual coordinates.
- Live webcam operation should be tested in the target browser and local network.

## Conclusion

The project provides a reproducible route from contextual litter annotations to a trained object detector and a working live-session reporting app. Camera video is never recorded; the operator can explicitly save an annotated still and optional coordinates, or separately save aggregate session counts. Its usefulness depends on the dataset mapping, class support, and evaluation results from the trained checkpoint.

## Future enhancements

- Collect additional locally labeled street images for underrepresented categories.
- Compare YOLO26n with larger model sizes and report compute/latency trade-offs.
- Add annotation review and class-balance summaries before training.
- Evaluate by location, lighting, season, and camera distance.
- Add temporal aggregation tools and exportable field reports.
- Add optional browser camera device enumeration if a secure device-selection component is adopted.

## References

1. Proença, P. F., and Simões, P. “TACO: Trash Annotations in Context for Litter Detection.” [arXiv:2003.06975](https://arxiv.org/abs/2003.06975).
2. Ultralytics. [YOLO26 model documentation](https://docs.ultralytics.com/models/yolo26/).
3. Zhang, Y. et al. “ByteTrack: Multi-Object Tracking by Associating Every Detection Box.” [arXiv:2110.06864](https://arxiv.org/abs/2110.06864).
4. PyTorch. [Local installation and CUDA selector](https://pytorch.org/get-started/locally/).
5. Streamlit. [Application documentation](https://docs.streamlit.io/).

