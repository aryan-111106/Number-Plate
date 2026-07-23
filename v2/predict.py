"""
Vehicle Detection + License Plate Detection + OCR (with SORT tracking)
----------------------------------------------------------------------
1. Detects vehicles with a YOLO model.
2. Tracks vehicles across frames using SORT (https://github.com/abewley/sort).
3. Detects license plates inside each vehicle crop.
4. Pre-processes each plate crop before OCR.
5. Persists recognised plate text per SORT track so it does not flicker.
6. Draws large, readable labels on the output video.

Edit the USER SETTINGS block below, then run:

    python vehicle_plate_ocr.py
"""

import re
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from test.sort_copy import Sort


# ---------------- USER SETTINGS ----------------
# Input / output
INPUT_VIDEO = "D:/Programs/Python/Computer Vision/2103099-uhd_3840_2160_30fps.mp4"
OUTPUT_VIDEO = "./output.mp4"

# YOLO model for vehicle detection.
# yolov8n.pt (Ultralytics COCO) detects cars, motorcycles, buses, trucks.
VEHICLE_MODEL_PATH = "./yolov8n.pt"

# YOLO model trained specifically to detect license/number plates.
PLATE_MODEL_PATH = "runs/detect/train-5/weights/best.pt"

# COCO class IDs to treat as vehicles: car=2, motorcycle=3, bus=5, truck=7.
# Set to None to keep every detection from the vehicle model.
VEHICLE_CLASS_IDS = [2, 3, 5, 7]

# If your plate model predicts several classes, set this to the plate class id.
# Leave as None to use every detection (best for a plate-only model).
PLATE_CLASS_ID = None

# "vehicle_crop" runs the plate model zoomed in on each vehicle (more accurate).
# "full_frame" runs the plate model once on the whole frame (faster).
PLATE_DETECTION_MODE = "vehicle_crop"
VEHICLE_CROP_MARGIN = 0.05   # extra border around each vehicle crop (5%)
PLATE_CROP_PADDING = 4       # extra pixels around a detected plate before OCR
PLATE_IMGSZ = 640           # plate model input size; try 640, 1280, or 1920
FALLBACK_FULL_FRAME = True   # if crop mode finds no plates, scan full frame

# SORT tracker settings
SORT_MAX_AGE = 20            # frames to keep a track alive without detections
SORT_MIN_HITS = 2            # min consecutive detections before track is shown
SORT_IOU_THRESHOLD = 0.3     # min IoU for a detection-to-track match

# YOLO inference options
YOLO_DEVICE = 0          # "cpu" or GPU index like 0
YOLO_CONF = 0.5
YOLO_IOU = 0.45

# OCR options: "fastplate" or "easyocr"
OCR_ENGINE = "fastplate"
OCR_GPU = True
OCR_LANG_EASYOCR = ["en"]
MIN_OCR_CONF = 0.4
OCR_PREPROCESS = True        # upscale + CLAHE + denoise before OCR
OCR_UPSCALE = 2.5            # how much to enlarge the plate crop

# Regex to clean/extract plate characters from raw OCR text.
# Set to None or "" to keep the raw output.
PLATE_REGEX = r"[A-Z0-9]+"

# Live preview window while processing
SHOW_PREVIEW = False
# -----------------------------------------------


class FastPlateOCREngine:
    def __init__(self, gpu=True):
        from fast_plate_ocr import LicensePlateRecognizer
        device = "cuda" if gpu else "cpu"
        self.model = LicensePlateRecognizer(
            hub_ocr_model="cct-xs-v2-global-model",
            device=device,
        )

    def read_text(self, image: np.ndarray) -> str:
        if image.size == 0:
            return ""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if len(image.shape) == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        pred = self.model.run_one(rgb)
        return pred.plate.strip().upper()


class EasyOCREngine:
    """Thin wrapper around EasyOCR."""

    def __init__(self, languages: list, gpu: bool):
        import easyocr
        self.reader = easyocr.Reader(languages, gpu=gpu)

    def read_text(self, image: np.ndarray) -> str:
        results = self.reader.readtext(image)
        if not results:
            return ""
        # Sort left-to-right for natural reading order.
        results = sorted(results, key=lambda r: r[0][0][0])
        pieces = [
            text
            for (_, text, conf) in results
            if conf >= MIN_OCR_CONF
        ]
        return " ".join(pieces)


def init_yolo_device(device_arg):
    """Convert device string to a value Ultralytics accepts."""
    if isinstance(device_arg, int):
        return device_arg
    if device_arg.lower() == "cpu":
        return "cpu"
    if device_arg.isdigit():
        return int(device_arg)
    return device_arg


def init_ocr():
    engines = [
        ("FastPlateOCR", lambda: FastPlateOCREngine(OCR_GPU)),
        ("EasyOCR", lambda: EasyOCREngine(OCR_LANG_EASYOCR, OCR_GPU)),
    ]
    for name, factory in engines:
        try:
            print(f"[INFO] Initialising {name}...")
            return factory()
        except Exception as exc:
            print(f"[WARN] {name} failed: {exc}")
            if name == engines[-1][0]:
                raise
            print(f"[WARN] Falling back to next engine...")
    raise RuntimeError("No OCR engine could be initialised.")


def clean_plate_text(raw_text: str, pattern: re.Pattern | None) -> str:
    """Upper-case and optionally regex-filter recognised text."""
    text = raw_text.strip().upper().replace("\n", " ")
    if pattern is not None:
        matches = pattern.findall(text)
        text = " ".join(matches) if matches else text
    return text


def preprocess_for_ocr(image: np.ndarray) -> np.ndarray:
    """
    Enlarge and enhance a plate crop before OCR.
    Returns a BGR image suitable for both PaddleOCR and EasyOCR.
    """
    if image.size == 0:
        return image

    # Convert to grayscale for enhancement.
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Upscale to give the OCR engine more pixels to work with.
    h, w = gray.shape[:2]
    new_w = max(1, int(w * OCR_UPSCALE))
    new_h = max(1, int(h * OCR_UPSCALE))
    resized = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    # Adaptive contrast enhancement (CLAHE).
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(resized)

    # Mild denoising while keeping edges sharp.
    denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)

    # Convert back to 3-channel BGR because both OCR engines expect it.
    return cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)


def detect_objects(
    model: YOLO,
    frame: np.ndarray,
    allowed_class_ids=None,
    imgsz: int = 640,
):
    """Run a YOLO model on a frame and return a list of detections."""
    results = model(
        frame,
        device=init_yolo_device(YOLO_DEVICE),
        conf=YOLO_CONF,
        iou=YOLO_IOU,
        imgsz=imgsz,
        verbose=False,
    )

    detections = []
    height, width = frame.shape[:2]

    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue

        for box in boxes:
            cls_id = int(box.cls[0].item())
            if allowed_class_ids is not None and cls_id not in allowed_class_ids:
                continue

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)

            detections.append({
                "class_id": cls_id,
                "conf": float(box.conf[0].item()),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            })

    return detections


def detect_plates_in_vehicle_crops(plate_model: YOLO, frame: np.ndarray, vehicles: list) -> list:
    """
    Run the plate detector on a zoomed crop around each vehicle.
    This makes small plates occupy more pixels and dramatically improves recall.
    """
    plates = []
    if not vehicles:
        return plates

    h, w = frame.shape[:2]

    for v in vehicles:
        vw = v["x2"] - v["x1"]
        vh = v["y2"] - v["y1"]
        margin_x = int(vw * VEHICLE_CROP_MARGIN)
        margin_y = int(vh * VEHICLE_CROP_MARGIN)

        cx1 = max(0, v["x1"] - margin_x)
        cy1 = max(0, v["y1"] - margin_y)
        cx2 = min(w, v["x2"] + margin_x)
        cy2 = min(h, v["y2"] + margin_y)

        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue

        crop_plates = detect_objects(
            plate_model,
            crop,
            [PLATE_CLASS_ID] if PLATE_CLASS_ID is not None else None,
            imgsz=PLATE_IMGSZ,
        )

        # Map coordinates back to the original frame.
        for p in crop_plates:
            p["x1"] += cx1
            p["y1"] += cy1
            p["x2"] += cx1
            p["y2"] += cy1

        # Keep the strongest detections per vehicle (usually one plate).
        crop_plates.sort(key=lambda x: x["conf"], reverse=True)
        plates.extend(crop_plates[:2])

    return plates


def assign_plates_to_vehicles(vehicles: list, plates: list) -> list:
    """
    Assign each plate to the vehicle that contains its centre point.
    Returns a list (one entry per vehicle) of lists of plates.
    """
    assignments = [[] for _ in vehicles]

    for plate in plates:
        cx = (plate["x1"] + plate["x2"]) // 2
        cy = (plate["y1"] + plate["y2"]) // 2

        best_idx = -1
        best_area = 0
        for i, v in enumerate(vehicles):
            if v["x1"] <= cx <= v["x2"] and v["y1"] <= cy <= v["y2"]:
                area = (v["x2"] - v["x1"]) * (v["y2"] - v["y1"])
                if area > best_area:
                    best_area = area
                    best_idx = i

        if best_idx >= 0:
            assignments[best_idx].append(plate)

    return assignments


def prepare_plate_crop(frame: np.ndarray, plate: dict) -> np.ndarray:
    """Extract and optionally pre-process a plate crop for OCR."""
    h, w = frame.shape[:2]
    x1 = max(0, plate["x1"] - PLATE_CROP_PADDING)
    y1 = max(0, plate["y1"] - PLATE_CROP_PADDING)
    x2 = min(w, plate["x2"] + PLATE_CROP_PADDING)
    y2 = min(h, plate["y2"] + PLATE_CROP_PADDING)

    crop = frame[y1:y2, x1:x2]
    if OCR_PREPROCESS:
        crop = preprocess_for_ocr(crop)
    return crop


def iou(box_a: list, box_b: list) -> float:
    """Intersection over Union of two bounding boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def draw_box_label(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    label: str,
    color: tuple,
) -> np.ndarray:
    """Draw a bounding box and a large, readable label above/below it."""
    thickness = 2
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    if not label:
        return frame

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0
    text_thickness = 2
    (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, text_thickness)

    # Prefer above the box; if too close to the top, place below.
    if y1 - text_h - 14 > 0:
        bg_y1 = y1 - text_h - 14
        bg_y2 = y1
        text_y = y1 - 5
    else:
        bg_y1 = y2
        bg_y2 = y2 + text_h + 14
        text_y = y2 + text_h + 5

    cv2.rectangle(frame, (x1, bg_y1), (x1 + text_w + 14, bg_y2), color, -1)
    cv2.putText(
        frame,
        label,
        (x1 + 7, text_y),
        font,
        font_scale,
        (255, 255, 255),
        text_thickness,
        cv2.LINE_AA,
    )
    return frame


def main() -> int:
    input_path = Path(INPUT_VIDEO)
    if not input_path.is_file():
        print(f"[ERROR] Input video not found: {input_path}", file=sys.stderr)
        return 1

    vehicle_model_path = Path(VEHICLE_MODEL_PATH)
    if not vehicle_model_path.is_file():
        print(f"[ERROR] Vehicle model not found: {vehicle_model_path}", file=sys.stderr)
        return 1

    plate_model_path = Path(PLATE_MODEL_PATH)
    if not plate_model_path.is_file():
        print(f"[ERROR] Plate model not found: {plate_model_path}", file=sys.stderr)
        return 1

    plate_regex = None
    if PLATE_REGEX:
        try:
            plate_regex = re.compile(PLATE_REGEX)
        except re.error as exc:
            print(f"[ERROR] Invalid plate regex: {exc}", file=sys.stderr)
            return 1

    # Open input video
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {input_path}", file=sys.stderr)
        return 1

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Open output video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))
    if not out.isOpened():
        print(f"[ERROR] Could not open output writer: {OUTPUT_VIDEO}", file=sys.stderr)
        return 1

    # Load models
    print("[INFO] Loading vehicle detection model...")
    vehicle_model = YOLO(str(vehicle_model_path))
    vehicle_names = vehicle_model.names

    print("[INFO] Loading plate detection model...")
    plate_model = YOLO(str(plate_model_path))

    ocr = init_ocr()

    # Initialise SORT tracker
    mot_tracker = Sort(
        max_age=SORT_MAX_AGE,
        min_hits=SORT_MIN_HITS,
        iou_threshold=SORT_IOU_THRESHOLD,
    )
    active_tracks = {}

    print(f"[INFO] Plate detection mode: {PLATE_DETECTION_MODE} (imgsz={PLATE_IMGSZ})")
    print(f"[INFO] SORT: max_age={SORT_MAX_AGE}, min_hits={SORT_MIN_HITS}")
    print("[INFO] Processing video...")

    frame_idx = 0
    show_preview = SHOW_PREVIEW

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Detect vehicles
        detections = detect_objects(vehicle_model, frame, VEHICLE_CLASS_IDS, imgsz=640)

        # 2. Detect plates once for all current detections
        plates = []
        if detections:
            if PLATE_DETECTION_MODE == "vehicle_crop":
                plates = detect_plates_in_vehicle_crops(plate_model, frame, detections)
                if not plates and FALLBACK_FULL_FRAME:
                    plates = detect_objects(
                        plate_model,
                        frame,
                        [PLATE_CLASS_ID] if PLATE_CLASS_ID is not None else None,
                        imgsz=PLATE_IMGSZ,
                    )
            else:
                plates = detect_objects(
                    plate_model,
                    frame,
                    [PLATE_CLASS_ID] if PLATE_CLASS_ID is not None else None,
                    imgsz=PLATE_IMGSZ,
                )

        # 3. Assign plates to detections and run OCR
        assigned_plates = assign_plates_to_vehicles(detections, plates)
        detection_texts = []
        for d_idx, det in enumerate(detections):
            text = ""
            if assigned_plates[d_idx]:
                best_plate = max(assigned_plates[d_idx], key=lambda p: p["conf"])
                crop = prepare_plate_crop(frame, best_plate)
                if crop.size > 0:
                    raw_text = ocr.read_text(crop)
                    text = clean_plate_text(raw_text, plate_regex)
            detection_texts.append(text)

        # 4. Update SORT tracker
        if detections:
            dets_np = np.array([[d["x1"], d["y1"], d["x2"], d["y2"], d["conf"]] for d in detections])
        else:
            dets_np = np.empty((0, 5))

        tracks = mot_tracker.update(dets_np)

        # 5. Associate SORT tracks back to detections to inherit class/plate info
        current_ids = set()
        for trk in tracks:
            x1, y1, x2, y2, tid = trk
            tid = int(tid)
            current_ids.add(tid)
            track_box = [int(x1), int(y1), int(x2), int(y2)]

            state = active_tracks.get(tid)
            if state is None:
                state = {
                    "id": tid,
                    "box": track_box,
                    "class_name": "vehicle",
                    "conf": 0.0,
                    "plate_text": "",
                    "plate_box": None,
                }
                active_tracks[tid] = state
            else:
                # Move the persisted plate box along with the vehicle.
                if state["box"] is not None and state["plate_box"] is not None:
                    old_cx = (state["box"][0] + state["box"][2]) / 2
                    old_cy = (state["box"][1] + state["box"][3]) / 2
                    new_cx = (track_box[0] + track_box[2]) / 2
                    new_cy = (track_box[1] + track_box[3]) / 2
                    dx = new_cx - old_cx
                    dy = new_cy - old_cy
                    state["plate_box"] = [int(v + d) for v, d in zip(state["plate_box"], [dx, dy, dx, dy])]
                state["box"] = track_box

            # Match this track to the nearest detection.
            best_iou = 0.0
            best_det_idx = -1
            for d_idx, det in enumerate(detections):
                iou_val = iou(track_box, [det["x1"], det["y1"], det["x2"], det["y2"]])
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_det_idx = d_idx

            if best_det_idx >= 0 and best_iou >= SORT_IOU_THRESHOLD:
                det = detections[best_det_idx]
                state["class_name"] = vehicle_names.get(det["class_id"], "vehicle")
                state["conf"] = det["conf"]

                text = detection_texts[best_det_idx]
                if text and assigned_plates[best_det_idx]:
                    best_plate = max(assigned_plates[best_det_idx], key=lambda p: p["conf"])
                    state["plate_text"] = text
                    state["plate_box"] = [best_plate["x1"], best_plate["y1"], best_plate["x2"], best_plate["y2"]]

        # 6. Remove dead tracks
        active_tracks = {tid: s for tid, s in active_tracks.items() if tid in current_ids}

        # 7. Draw all active tracks
        annotated = frame.copy()
        for state in active_tracks.values():
            v_label = f"{state['class_name']} {state['conf']:.2f}"
            annotated = draw_box_label(
                annotated,
                state["box"][0],
                state["box"][1],
                state["box"][2],
                state["box"][3],
                v_label,
                color=(0, 200, 255),  # bright cyan
            )

            if state["plate_text"] and state["plate_box"]:
                pb = [
                    max(0, state["plate_box"][0]),
                    max(0, state["plate_box"][1]),
                    min(width, state["plate_box"][2]),
                    min(height, state["plate_box"][3]),
                ]
                annotated = draw_box_label(
                    annotated,
                    pb[0],
                    pb[1],
                    pb[2],
                    pb[3],
                    state["plate_text"],
                    color=(34, 197, 94),  # green
                )

        out.write(annotated)

        if show_preview:
            try:
                cv2.imshow("Vehicle + Plate + OCR", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[INFO] Interrupted by user.")
                    break
            except cv2.error:
                show_preview = False

        frame_idx += 1
        if frame_idx % 30 == 0 or frame_idx == total_frames:
            progress = f"{frame_idx}/{total_frames} frames" if total_frames > 0 else f"{frame_idx} frames"
            print(f"[INFO] Processed {progress}")

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Annotated video saved to: {Path(OUTPUT_VIDEO).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
