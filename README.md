# STREET LITTER AI

**Street Litter Detection and Monitoring System Using Deep Learning**

An end-to-end educational computer vision project that prepares the official TACO litter dataset, fine-tunes YOLO26n, evaluates a held-out test split, runs live webcam detection with ByteTrack IDs, and stores user-approved aggregate session reports in SQLite.

The app never silently falls back to generic COCO weights. It never records camera video. Uploaded demo images stay in memory; a live annotated still and its detection summary are stored locally only when you choose **Capture and Save Frame**. Analytics are empty until real session reports are saved.

## Project overview

### Problem statement

Street litter is often recorded inconsistently, which makes it difficult to compare cleanup locations and monitor observed waste. Manual inspection takes time and produces counts that are difficult to reproduce. This project explores object detection as an assistive way to identify visible litter and summarize camera observations.

### Objectives

- Map real TACO taxonomy labels into six transparent litter groups.
- Convert COCO boxes to normalized YOLO labels and create reproducible image-level data splits.
- Fine-tune the YOLO26n detector and report held-out test metrics.
- Detect and track litter from a browser camera or local webcam.
- Save session-level aggregates to SQLite only after the user requests a report.
- Explore actual saved counts and manually supplied locations in an interactive dashboard.

### Technologies

Python 3.12 (the pinned dependency set was installed and exercised on Python 3.12), PyTorch, Ultralytics YOLO26, OpenCV, NumPy, Pandas, Pillow, Streamlit, Streamlit-WebRTC, Plotly, Folium, SQLite, PyYAML, and pytest.

## Architecture

~~~text
Official TACO COCO annotations + source images
                 │
       scripts/download_dataset.py
                 │
       scripts/prepare_taco.py
       ├── exact editable class map
       ├── image-level 70/20/10 split
       └── normalized YOLO labels + statistics
                 │
       train.py ──► YOLO26n fine-tuning
                 │         └── models/best.pt
       evaluate.py         └── held-out test report
                 │
    Streamlit-WebRTC / local OpenCV webcam
       ├── custom YOLO26 inference
       ├── ByteTrack IDs and per-frame counts
       ├── explicit still capture → captures/ + SQLite metadata
       └── explicit session summary
                 │
          SQLite database
       ├── analytics and history
       ├── CSV download
       └── manually supplied map locations
~~~

## Dataset and class mapping

TACO (Trash Annotations in Context) is a real-world litter dataset with COCO-format annotations. The official repository describes its original downloader as python3 download.py; the included downloader follows the same source annotation flickr_url fields, with retries, resume support, and a failure report. Read the [official TACO repository](https://github.com/pedropro/TACO) and cite the [TACO paper](https://arxiv.org/abs/2003.06975) in project work.

The editable mapping is in **config/class_mapping.yaml**. It maps exact TACO names into:

1. Plastic
2. Paper and Cardboard
3. Metal
4. Glass
5. Cigarette Waste
6. Other Litter

Categories with unclear material or item type are intentionally not guessed into another group. The mapping includes TACO's explicit Unlabeled litter group under Other Litter because those annotations identify litter but do not assign a more specific taxonomy class. Run python scripts/dataset_statistics.py to see annotation counts before downloading all image files. Preparation prints the final valid count for each class and warns below the configured 100-example threshold.

The TACO annotation file used in the project currently has no licenses array. Preparation keeps each source image's URL and any per-image license field in **datasets/taco_yolo/taco_attribution.json**; that manifest does not grant redistribution rights. Check the original source and current dataset terms before sharing dataset images. Do not redistribute source images unless their license permits it.

## Setup on Windows

Open PowerShell in the project folder:

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
~~~

If the py launcher is unavailable, install Python 3.12 from [python.org](https://www.python.org/downloads/windows/) and enable the launcher, or use the full interpreter path in place of py -3.12. Other Python versions may need a matching PyTorch wheel and are not covered by this tested dependency set.

This project uses the GUI-enabled opencv-python wheel for the optional local OpenCV webcam window. Do not install it alongside OpenCV headless or contrib wheels; if one is already installed in this virtual environment, remove the OpenCV wheel variants first:

~~~powershell
python -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
~~~

### PyTorch CPU

The general requirements file installs PyTorch. To explicitly install the CPU build first, use the current command shown by the [official PyTorch selector](https://pytorch.org/get-started/locally/) for Windows, Pip, and CPU, then install the rest:

~~~powershell
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
~~~

### NVIDIA GPU

Install the NVIDIA driver, then use the [official PyTorch selector](https://pytorch.org/get-started/locally/) for Windows, Pip, and the CUDA build suited to your driver. The CUDA toolkit does not usually need to be installed separately for the prebuilt PyTorch wheel. Then install the rest of this project's requirements:

~~~powershell
$torchIndex = "https://download.pytorch.org/whl/cu130"
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url $torchIndex
python -m pip install -r requirements.txt
~~~

Choose the index URL from the PyTorch selector for your current driver/runtime; cu130 above is an example. Confirm access with:

~~~powershell
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
~~~

If CUDA reports False, training and inference run on CPU. A low-memory GPU may need --batch 4 or --batch 2.

## Prepare the TACO dataset

The full download can take time and disk space. The downloader resumes files already present, retries unavailable original links using TACO's provided VGA URL, and records failures plus the source URL used in the raw dataset folder.

~~~powershell
python scripts/download_dataset.py
python scripts/dataset_statistics.py
python scripts/prepare_taco.py
~~~

For a small pipeline smoke run, download a subset:

~~~powershell
python scripts/download_dataset.py --limit 120 --workers 4
python scripts/prepare_taco.py --no-download
~~~

The subset is not suitable for a meaningful six-class evaluation. Dataset outputs are created under **datasets/taco_yolo/**:

~~~text
images/train|val|test/
labels/train|val|test/
data.yaml
statistics.json
taco_attribution.json
~~~

The split is by original image, with seed 42 by default. Images without any valid mapped litter annotation are excluded and counted. Unmapped annotations, invalid boxes, malformed annotations, and missing or unreadable images are reported in **statistics.json**. The generated **data.yaml** records the preparation machine's absolute dataset path; rerun preparation after moving the project to another folder.

## Train YOLO26n

The default target is 80 epochs at 640 pixels. auto selects CUDA when PyTorch can access it and otherwise uses CPU.

~~~powershell
python train.py --epochs 80 --imgsz 640
~~~

Useful options:

~~~powershell
python train.py --epochs 80 --imgsz 640 --batch 4 --device 0
python train.py --epochs 80 --imgsz 640 --device cpu
python train.py --resume
~~~

The run is written to **runs/detect/street_litter/**, including **weights/best.pt**, **weights/last.pt**, **results.csv**, and Ultralytics training plots. The best checkpoint is copied to **models/best.pt** for inference. If the process is interrupted, rerun python train.py --resume.

Training can stop early when validation does not improve for the configured patience window. The requested maximum epoch count and the completed epoch count are recorded by the run logs.

## Evaluate the held-out test split

~~~powershell
python evaluate.py
~~~

The evaluation uses the separate test split, reports precision, recall, mAP at IoU 0.50 and 0.50–0.95, per-class scores, inference timing, and approximate FPS. It writes measured results to **reports/evaluation.json** and charts to **reports/**. Results are not present until this command has completed. Read rare-class metrics alongside the actual class counts in the dataset statistics.

## Run live detection

### Streamlit browser camera

~~~powershell
streamlit run app.py
~~~

Open **Live Detection**, adjust confidence (default 0.35) and image size, enable the browser camera, grant camera permission, then press **Start** in the video panel. Use **Stop** before saving a report. The browser and operating system control which camera is selected; camera device IDs are not read by the app.

For a presentation without webcam access, use **Try a single image** on the same page. Upload a JPG, PNG, or WebP image up to 20 MB to show the model's annotated prediction, per-class counts, confidence, and box coordinates. The uploaded image is processed in memory and is not saved.

On the prepared Windows workspace, double-click **run_demo.bat** to start the app. The script uses the workspace's Python runtime when available, or the project's `.venv` if you created one. The portable setup instructions below remain available for other machines.

The video callback runs inference and tracking only. It does not call Streamlit UI methods. It keeps one replaceable annotated frame in memory for the capture action; no video is recorded. Choose **Capture and Save Frame** to save that still as a local JPG with the current-frame counts and optional manually entered coordinates. The saved image appears in **Saved Captures**, and captures with coordinates appear on the location map. A live session aggregate is stored separately only after you choose **Save Session Report**. Coordinates are manual; the app does not read photo EXIF or browser GPS.

### Local OpenCV webcam

~~~powershell
python run_webcam.py --camera 0 --conf 0.35 --imgsz 640
~~~

Press Q or Escape to stop. Try --camera 1 if the first camera index is unavailable. The OpenCV window requires a desktop session.

### Camera manual checks

1. Start the app on localhost or an HTTPS host and grant browser camera permission.
2. Confirm the live feed, bounding boxes, categories, and confidence labels appear.
3. Show one or more visible litter items; compare current-frame counts with the boxes.
4. Hold one item in view across frames and observe that its tracked ID is counted once.
5. Cover or remove the item and observe the current-frame count update.
6. Choose **Capture and Save Frame**, optionally enter coordinates, then confirm the annotated JPG and metadata appear in **Saved Captures** and the map.
7. Stop the camera, save a session report, and confirm it appears in History, Analytics, and the optional map.
8. Deny camera permission once and confirm the browser reports the permission issue; allow it and retry.

Tracker IDs can change after occlusion or when an object leaves and re-enters. Session unique counts are estimates.

## Web application pages

- **Home:** project overview and recorded database metrics.
- **Live Detection:** browser camera or single-image upload, labeled boxes, counts, timing, explicit still capture, and session saving.
- **Saved Captures:** browse, download, or confirmed-delete annotated live camera stills saved by an explicit action.
- **Analytics:** charts from saved SQLite records only.
- **History:** search, date filtering, details, CSV download, and confirmed session deletion.
- **Location Map:** markers only for manually supplied saved coordinates.
- **About the Model:** mapping, dataset statistics, actual evaluation results when available, and limitations.

## Database

The SQLite file is **database/street_litter.db**. detection_sessions stores session times, duration, tracked-object total, average confidence, and optional latitude/longitude. category_statistics stores the six per-session tracked counts and cascades on session deletion. frame_captures stores metadata for individual stills; annotated JPGs are saved under **captures/**. Manually supplied capture coordinates are stored with the metadata, not embedded in the JPG. Deleting a capture from **Saved Captures** removes its image and metadata. SQL values use parameters. Video is never recorded, and uploaded demo images are not persisted.

## Tests

~~~powershell
python -m pytest -q
~~~

The tests cover exact class mapping, COCO-to-YOLO box conversion and clipping, confidence thresholding, tracker ID de-duplication, SQLite insertion/retrieval/CSV/deletion, and coordinate validation. Browser camera behavior still requires the manual checks above.

## Google Colab alternative

1. Upload or clone the project folder into Google Drive, then open a Colab notebook with a GPU runtime.
2. Mount Drive and enter the project folder:

~~~python
from google.colab import drive
drive.mount("/content/drive")
%cd /content/drive/MyDrive/Street_Litter_Detection
~~~

3. Check that the runtime reports a GPU, then run the data and training commands:

~~~python
!nvidia-smi
!pip install -r requirements.txt
!python scripts/download_dataset.py
!python scripts/prepare_taco.py
!python train.py --epochs 80 --imgsz 640 --device 0
!python evaluate.py --device 0
~~~

4. Copy **models/best.pt**, **reports/evaluation.json**, and the run artifacts to Drive before the Colab session ends. Colab does not provide this local laptop's webcam to Streamlit automatically; use the laptop browser app for live webcam demonstration after downloading the trained checkpoint.

## College project write-up

See **PROJECT_REPORT.md** for the abstract, problem statement, literature review outline, system requirements, methodology, UML use-case description, architecture and data-flow diagrams, test cases, conclusion, and future enhancements. It contains no fabricated performance values.

## Limitations and future work

TACO is small relative to modern detection datasets, and target classes are imbalanced. Camera domain shift, occlusion, small distant objects, and lighting can lower performance. Labels identify visible taxonomy classes, not whether an object is actively discarded. Future work can collect locally labeled data, compare model sizes, improve class balance, add annotation review, and evaluate performance across streets, seasons, and camera positions.

## References

- [TACO dataset repository and download instructions](https://github.com/pedropro/TACO)
- [TACO paper](https://arxiv.org/abs/2003.06975)
- [Ultralytics YOLO26 models and training docs](https://docs.ultralytics.com/models/yolo26/)
- [Ultralytics detection task documentation](https://docs.ultralytics.com/tasks/detect/)
- [PyTorch local installation selector](https://pytorch.org/get-started/locally/)
- [Streamlit documentation](https://docs.streamlit.io/)
- [Streamlit-WebRTC repository](https://github.com/whitphx/streamlit-webrtc)

## License

Project source code is prepared for educational and research use. Review the Ultralytics license terms and each TACO source image's applicable license before redistribution or commercial use. This repository does not include TACO source images or trained weights.

