

# Number Plate Recognition

A vehicle tracking, license-plate detection, and OCR pipeline with a
watch-list alerting system and a real-time **web dashboard**.

The system detects vehicles in video (file or live camera), locates the
license plate inside each vehicle crop, reads the plate text with OCR, tracks
vehicles across frames with [SORT](https://github.com/abewley/sort), and
persists everything to a SQLite database. A web dashboard streams the
annotated video feed to the browser, shows detected plates, and raises alerts
when any plate on the **watch list** is matched (bounding box turns red).



## ✨ Features

- **Vehicle detection** with YOLOv8 (`yolov8n.pt`)
- **Plate detection** with a custom-trained YOLOv8 plate model
- **OCR** via EasyOCR / PaddleOCR / fast-plate-ocr (pluggable, falls back
  gracefully)
- **Plate preprocessing** — upscale, CLAHE, adaptive threshold, deskew
- **Character correction** for common OCR confusions (O↔0, I↔1, S↔5, ...)
- **Multi-object tracking** with SORT (IoU-based Kalman filter tracker)
- **One-shot OCR** — each track's plate text is read once and persisted so
  it does not flicker frame-to-frame
- **SQLite database** storing vehicles, plate detections, and per-frame
  detection events
- **Watch list** — flag plates of interest; on match the vehicle box turns
  red and an alert is raised
- **Web dashboard** — live MJPEG video feed, detected-plates panel, watch-list
  management, and an alerts log, all in the browser
- **Upload & go** — drop a `.mp4`/`.avi`/`.mov`/`.mkv` file into the dashboard
  and processing starts automatically

---

## 🗂️ Project structure

Number Plate/
├── dashboard.py                  # Web dashboard (Flask app + reader/processor threads)
├── plate_system.py               # Full CLI pipeline: track -> detect plate -> OCR -> DB
├── predict.py                    # Simpler CLI pipeline (no DB)
├── database.py                   # SQLite helpers (init, upsert, query)
├── sort.py / sort_copy.py        # SORT tracker
├── main1.py                      # Train a fresh YOLOv8 plate model
├── templates/dashboard.html      # Dashboard frontend
├── static/                       # Plate/vehicle crop captures served to the UI
├── uploads/                      # Uploaded videos (created on demand)
├── outputs/                      # Annotated output videos
├── v1/                           # Iteration 1: dataset prep + SORT visualizer
├── v2/                           # Iteration 2: predict + train scripts
├── v3/                           # Iteration 3: FastAPI + WebSocket prototype
├── watch_list.json               # Persisted watch list
├── plate_data.db                 # SQLite database (auto-created)
├── yolov8n.pt                    # COCO vehicle model
├── runs/detect/train-5/weights/best.pt   # Trained plate model
├── License Plate Recognition.v4-...yolov8/  # Training dataset
├── 2103099-uhd_3840_2160_30fps.mp4        # Sample input video
└── requirements.txt              # Python dependencies

```
---

## 🚀 Quick start

### 1. Create & activate a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

For GPU acceleration install the CUDA build of PyTorch (vastly faster):

```powershell
# Example for CUDA 12.4
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### 3. Run the web dashboard

```powershell
python dashboard.py
```

Then open **http://localhost:5000** in your browser.

- Upload a video (or use the bundled sample) — processing begins automatically
- The left panel shows the **annotated live feed**
- The right panel lists **detected plates** with confidence
- Add a plate to the **watch list**; when it is detected the box turns **red**
  and an alert appears in the alerts log

### 4. (Optional) Run the CLI pipeline instead

```powershell
# Full pipeline with database persistence
python plate_system.py --input "2103099-uhd_3840_2160_30fps.mp4"

# Query stored results
python plate_system.py --query
```

---

## 🧠 How it works

```
Frame ──► YOLOv8 vehicle detect ──► crop each vehicle
                                          │
                                          ▼
                            YOLOv8 plate detect (in crop)
                                          │
                                          ▼
                              Preprocess (upscale + CLAHE + deskew)
                                          │
                                          ▼
                              OCR (EasyOCR / PaddleOCR / fast-plate-ocr)
                                          │
                                          ▼
                        Clean + character-correct plate text
                                          │
                                          ▼
                   SORT tracker -> persistent plate text per track ID
                                          │
                                          ▼
                 Match against watch_list.json -> red box + alert if hit
                                          │
                                          ▼
                    SQLite (vehicles, plate_detections, events)
```

### Watch list

The watch list is a simple JSON file at the project root:

```json
[
  "EX61MBG",
  "NA13NRU"
]
```

Plates are compared after uppercasing and character correction. Add or remove
entries from the dashboard UI, or edit `watch_list.json` directly.

---

## 🌐 Web API reference

| Method | Endpoint                  | Description                              |
|--------|---------------------------|------------------------------------------|
| GET    | `/`                       | Dashboard UI                              |
| GET    | `/video_feed`             | MJPEG stream of annotated frames         |
| GET    | `/video_frame`            | Latest single JPEG frame                 |
| POST   | `/upload`                 | Upload a video file to start processing  |
| GET    | `/api/status`             | Processing state (frame/total/done)      |
| GET    | `/api/plates`             | All detected plates                      |
| GET    | `/api/alerts`             | Watch-list alert history                 |
| GET    | `/api/watch-list`         | List watched plates                      |
| POST   | `/api/watch-list`         | Add a plate `{ "plate": "ABC123" }`     |
| DELETE | `/api/watch-list/` | Remove a plate from the watch list       |

---

## ⚙️ Configuration

Key tuning constants live at the top of `plate_system.py` / `dashboard.py`:

| Constant            | Default | Purpose                                 |
|---------------------|---------|-----------------------------------------|
| `YOLO_CONF`         | 0.40    | Vehicle detection confidence threshold  |
| `PLATE_CONF`        | 0.35    | Plate detection confidence threshold    |
| `SORT_MAX_AGE`      | 20–30   | Frames a track survives without a match |
| `OCR_CONF`          | 0.4     | Minimum OCR confidence to accept text   |
| `MIN_PLATE_LENGTH`  | 4       | Minimum characters for a valid plate    |
| `OCR_UPSCALE`       | 3.0     | Plate crop upscale factor before OCR    |
| `JPEG_QUALITY`      | 60–70   | Stream image quality (lower = faster)   |
| `STREAM_WIDTH`      | 1280    | Resized width for the dashboard stream  |

---

## 🏋️ Training your own plate model

The `runs/detect/train-5/weights/best.pt` model was trained using
`main1.py` on the bundled Roboflow dataset
(`License Plate Recognition.v4-resized640_aug3x-accurate.yolov8/`).

```powershell
python main1.py
```

Adjust epochs, device, and workers in `main1.py` as needed.

---

## 📦 Dependencies

See [`requirements.txt`](requirements.txt). Highlights:

- `ultralytics` — YOLOv8 inference & training
- `torch` / `torchvision` — model backend
- `opencv-python` (`opencv-python-headless` for servers)
- `easyocr` / `paddleocr` / `fast-plate-ocr` — pluggable OCR
- `numpy`, `pillow` — image & array handling
- `flask` — web dashboard
- `filterpy` — SORT Kalman filter backend

---

## 🗒️ Notes

- On **CPU** the first frame takes a few seconds for model warm-up; expect
  roughly 1–2 FPS on 4K video. A CUDA GPU gives much higher throughput.
- The dashboard saves plate and vehicle crop images to `static/captures/`
  as plates are recognised, so the UI can display their thumbnails.
- The SQLite database (`plate_data.db`) is created automatically on first run
  with tables for `vehicles`, `plate_detections`, and `detection_events`.

---

## 📄 License

The bundled SORT tracker (`sort.py`) is licensed under the GNU General
Public License v3 (© 2016–2020 Alex Bewley). The rest of the project is
provided as-is for educational use.
