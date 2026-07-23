"""
Vehicle Tracking + Number Plate Detection + OCR -> SQL Database
"""

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from sort import Sort
from database import init_db, close_db, upsert_vehicle, upsert_plate, insert_event, query_all_plates, query_summary

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
INPUT_VIDEO = r"D:\Programs\Python\Computer Vision\Number Plate\2103099-uhd_3840_2160_30fps.mp4"
VEHICLE_MODEL = Path(__file__).parent / "yolov8n.pt"
PLATE_MODEL   = Path(__file__).parent / "runs/detect/train-5/weights/best.pt"
VEHICLE_CLASSES = [2, 3, 5, 7]
PLATE_CLASS_ID  = None

OCR_ENGINE = "fastplate"
OCR_CONF   = 0.4
PLATE_REGEX = r"[A-Z0-9]+"
OCR_UPSCALE = 3.0
OCR_ONCE_CONF = 0.75
MIN_PLATE_LENGTH = 4

# Character confusion maps for plate correction
# Position-sensitive: letters at start, digits in middle for 7-char UK plates
CHAR_TO_DIGIT = {'O': '0', 'I': '1', 'J': '3', 'A': '4', 'G': '6', 'S': '5', 'B': '8', 'Z': '2', 'D': '0', 'L': '4'}
DIGIT_TO_CHAR = {'0': 'O', '1': 'I', '3': 'J', '4': 'A', '6': 'G', '5': 'S', '8': 'B', '2': 'Z', 'D': '0'}

SORT_MAX_AGE  = 20
SORT_MIN_HITS = 2
SORT_IOU      = 0.3

YOLO_CONF    = 0.40
YOLO_IOU     = 0.45
YOLO_DEVICE  = 0
YOLO_IMGSZ   = 640
PLATE_CONF   = 0.35
PLATE_IMGSZ  = 640
VEHICLE_CROP_MARGIN = 0.05

SHOW_PREVIEW = False

# ---------------------------------------------------------------------------
# OCR engines
# ---------------------------------------------------------------------------
class FastPlateOCREngine:
    def __init__(self, gpu=True):
        from fast_plate_ocr import LicensePlateRecognizer
        device = "cuda" if gpu else "cpu"
        self.model = LicensePlateRecognizer(
            hub_ocr_model="cct-xs-v2-global-model",
            device=device,
        )

    def read_text(self, image: np.ndarray) -> tuple[str, float]:
        import numpy as np
        if image.size == 0:
            return "", 0.0
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if len(image.shape) == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        pred = self.model.run_one(rgb, return_confidence=True)
        text = pred.plate.strip().upper()
        conf = float(np.mean(pred.char_probs)) if pred.char_probs is not None and len(pred.char_probs) > 0 else 0.0
        return text, conf


class EasyOCREngine:
    def __init__(self, gpu=True):
        import easyocr
        self.reader = easyocr.Reader(["en"], gpu=gpu)

    def read_text(self, image: np.ndarray) -> tuple[str, float]:
        results = self.reader.readtext(
            image,
            allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ',
        )
        if not results:
            return "", 0.0
        results = sorted(results, key=lambda r: r[0][0][0])
        best_text, best_conf = "", 0.0
        for _, text, conf in results:
            if conf >= OCR_CONF and conf > best_conf:
                best_text, best_conf = str(text), conf
        return best_text, best_conf


def init_ocr():
    engines = [
        ("FastPlateOCR", FastPlateOCREngine),
        ("EasyOCR", EasyOCREngine),
    ]
    for name, cls in engines:
        try:
            print(f"[INFO] Initialising {name}...")
            return cls(YOLO_DEVICE != "cpu")
        except Exception as exc:
            print(f"[WARN] {name} failed: {exc}")
            if name == engines[-1][0]:
                raise
            print(f"[WARN] Falling back to next engine...")
    raise RuntimeError("No OCR engine could be initialised.")


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------
def _order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    d = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(d)]
    rect[3] = pts[np.argmax(d)]
    return rect


def deskew_plate(image: np.ndarray) -> np.ndarray:
    if image.size == 0 or min(image.shape[:2]) < 20:
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image
    largest = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.02 * peri, True)
    if len(approx) != 4:
        return image
    pts = approx.reshape(4, 2).astype("float32")
    rect = _order_points(pts)
    (tl, tr, br, bl) = rect
    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = max(int(width_a), int(width_b))
    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = max(int(height_a), int(height_b))
    dst = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1],
    ], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (max_width, max_height))


def preprocess_adaptive(image: np.ndarray) -> np.ndarray:
    if image.size == 0:
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    h, w = gray.shape[:2]
    new_w = max(1, int(w * OCR_UPSCALE))
    new_h = max(1, int(h * OCR_UPSCALE))
    resized = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(resized)
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 3)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    return cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)


def preprocess_clahe(image: np.ndarray) -> np.ndarray:
    if image.size == 0:
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    h, w = gray.shape[:2]
    new_w = max(1, int(w * OCR_UPSCALE))
    new_h = max(1, int(h * OCR_UPSCALE))
    resized = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(resized)
    denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)
    return cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)


def preprocess_variants(image: np.ndarray) -> list[np.ndarray]:
    return [preprocess_adaptive(image), preprocess_clahe(image)]


def ocr_with_best_preprocess(ocr_engine, crop: np.ndarray) -> tuple[str, float]:
    deskewed = deskew_plate(crop)
    best_text, best_conf = "", 0.0
    for variant in preprocess_variants(deskewed):
        text, conf = ocr_engine.read_text(variant)
        if text and conf > best_conf:
            best_text, best_conf = text, conf
    return best_text, best_conf


def clean_plate_text(raw_text: str) -> str:
    text = raw_text.strip().upper().replace("\n", " ")
    if PLATE_REGEX:
        matches = re.findall(PLATE_REGEX, text)
        text = " ".join(matches) if matches else text
    return text


def correct_plate_text(text: str) -> str:
    if not text or len(text) < MIN_PLATE_LENGTH:
        return text
    result = list(text)
    length = len(result)
    # UK plates: positions 2,3 are digits; others are letters
    if length == 7:
        for i, ch in enumerate(result):
            if i in (2, 3):
                result[i] = CHAR_TO_DIGIT.get(ch, ch)
            else:
                result[i] = DIGIT_TO_CHAR.get(ch, ch)
    else:
        for i, ch in enumerate(result):
            result[i] = DIGIT_TO_CHAR.get(ch, CHAR_TO_DIGIT.get(ch, ch))
    return "".join(result)


def iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def draw_box_label(frame, x1, y1, x2, y2, label, color):
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    if not label:
        return frame
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0
    text_thickness = 2
    (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, text_thickness)
    if y1 - text_h - 14 > 0:
        bg_y1, bg_y2 = y1 - text_h - 14, y1
        text_y = y1 - 5
    else:
        bg_y1, bg_y2 = y2, y2 + text_h + 14
        text_y = y2 + text_h + 5
    cv2.rectangle(frame, (x1, bg_y1), (x1 + text_w + 14, bg_y2), color, -1)
    cv2.putText(frame, label, (x1 + 7, text_y), font, font_scale, (255, 255, 255), text_thickness, cv2.LINE_AA)
    return frame


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------
def detect_objects(model, frame, allowed_cls=None, imgsz=640, conf=None):
    if conf is None:
        conf = YOLO_CONF
    results = model(frame, device=YOLO_DEVICE, conf=conf, iou=YOLO_IOU, imgsz=imgsz, verbose=False)
    h, w = frame.shape[:2]
    out = []
    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            cid = int(box.cls[0])
            if allowed_cls is not None and cid not in allowed_cls:
                continue
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            out.append({
                "class_id": cid, "conf": float(box.conf[0]),
                "x1": max(0, x1), "y1": max(0, y1),
                "x2": min(w, x2), "y2": min(h, y2),
            })
    return out


def detect_plates_in_crops(plate_model, frame, vehicles):
    plates = []
    if not vehicles:
        return plates
    h, w = frame.shape[:2]
    for v in vehicles:
        vw = v["x2"] - v["x1"]
        vh = v["y2"] - v["y1"]
        mx = int(vw * VEHICLE_CROP_MARGIN)
        my = int(vh * VEHICLE_CROP_MARGIN)
        cx1 = max(0, v["x1"] - mx)
        cy1 = max(0, v["y1"] - my)
        cx2 = min(w, v["x2"] + mx)
        cy2 = min(h, v["y2"] + my)
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue
        crop_plates = detect_objects(plate_model, crop, [PLATE_CLASS_ID] if PLATE_CLASS_ID is not None else None, imgsz=PLATE_IMGSZ, conf=PLATE_CONF)
        for p in crop_plates:
            p["x1"] += cx1
            p["y1"] += cy1
            p["x2"] += cx1
            p["y2"] += cy1
        crop_plates.sort(key=lambda x: x["conf"], reverse=True)
        plates.extend(crop_plates[:2])
    return plates


def assign_plates(vehicles, plates):
    assigned = [[] for _ in vehicles]
    for p in plates:
        cx, cy = (p["x1"] + p["x2"]) // 2, (p["y1"] + p["y2"]) // 2
        best, area = -1, 0
        for i, v in enumerate(vehicles):
            if v["x1"] <= cx <= v["x2"] and v["y1"] <= cy <= v["y2"]:
                a = (v["x2"] - v["x1"]) * (v["y2"] - v["y1"])
                if a > area:
                    area, best = a, i
        if best >= 0:
            assigned[best].append(p)
    return assigned


def prepare_plate_crop(frame, plate, padding=8):
    h, w = frame.shape[:2]
    x1 = max(0, plate["x1"] - padding)
    y1 = max(0, plate["y1"] - padding)
    x2 = min(w, plate["x2"] + padding)
    y2 = min(h, plate["y2"] + padding)
    return frame[y1:y2, x1:x2]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def process_video(input_path: str, ocr_engine):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open {input_path}")
        return

    print("[INFO] Loading models...")
    vehicle_model = YOLO(str(VEHICLE_MODEL))
    plate_model = YOLO(str(PLATE_MODEL))
    names = vehicle_model.names

    tracker = Sort(max_age=SORT_MAX_AGE, min_hits=SORT_MIN_HITS, iou_threshold=SORT_IOU)
    tracks = {}

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(Path(__file__).parent / "output_db.mp4"), fourcc, fps, (width, height))

    init_db()
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Detect vehicles
        vehicles = detect_objects(vehicle_model, frame, VEHICLE_CLASSES, imgsz=YOLO_IMGSZ)

        # 2. Detect plates in vehicle crops
        plates = detect_plates_in_crops(plate_model, frame, vehicles) if vehicles else []
        assigned = assign_plates(vehicles, plates)

        # 3. Update SORT
        dets_np = np.array([[v["x1"], v["y1"], v["x2"], v["y2"], v["conf"]] for v in vehicles]) if vehicles else np.empty((0, 5))
        sort_tracks = tracker.update(dets_np)
        current_ids = set()

        for trk in sort_tracks:
            x1, y1, x2, y2, tid = int(trk[0]), int(trk[1]), int(trk[2]), int(trk[3]), int(trk[4])
            tid = int(tid)
            current_ids.add(tid)
            track_box = [x1, y1, x2, y2]

            if tid not in tracks:
                tracks[tid] = {
                    "id": tid, "class_name": "vehicle",
                    "plate_text": "", "plate_conf": 0.0,
                    "plate_box": None, "box": track_box, "vid": None,
                }

            state = tracks[tid]

            # Translate plate box along with the vehicle movement
            if state["box"] is not None and state["plate_box"] is not None:
                old_cx = (state["box"][0] + state["box"][2]) / 2
                old_cy = (state["box"][1] + state["box"][3]) / 2
                new_cx = (track_box[0] + track_box[2]) / 2
                new_cy = (track_box[1] + track_box[3]) / 2
                dx = new_cx - old_cx
                dy = new_cy - old_cy
                state["plate_box"] = [
                    int(v + d) for v, d in zip(state["plate_box"], [dx, dy, dx, dy])
                ]
            state["box"] = track_box

            # Match to nearest detection
            best_iou, best_det = 0.0, -1
            for di, det in enumerate(vehicles):
                iou_val = iou(track_box, [det["x1"], det["y1"], det["x2"], det["y2"]])
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_det = di

            if best_det >= 0 and best_iou >= SORT_IOU:
                det = vehicles[best_det]
                state["class_name"] = names.get(det["class_id"], "vehicle")

                # Update plate box from detection (always)
                if best_det < len(assigned) and assigned[best_det]:
                    best_plate = max(assigned[best_det], key=lambda p: p["conf"])
                    state["plate_box"] = [best_plate["x1"], best_plate["y1"], best_plate["x2"], best_plate["y2"]]

                    # One-shot OCR: only run if we don't already have good text
                    should_ocr = not state["plate_text"] or state["plate_conf"] < OCR_ONCE_CONF
                    if should_ocr:
                        crop = prepare_plate_crop(frame, best_plate)
                        if crop.size > 0:
                            raw_text, raw_conf = ocr_with_best_preprocess(ocr_engine, crop)
                            text = clean_plate_text(raw_text)
                            if text and len(text) >= MIN_PLATE_LENGTH and raw_conf > state["plate_conf"]:
                                state["plate_text"] = correct_plate_text(text)
                                state["plate_conf"] = raw_conf

            # Persist to DB
            vid = upsert_vehicle(tid, state["class_name"])
            state["vid"] = vid
            pid = None
            if state["plate_text"]:
                pid = upsert_plate(vid, state["plate_text"], state["plate_conf"])
            insert_event(vid, frame_idx, track_box, pid, state["plate_box"])

        # 4. Clean dead tracks
        tracks = {tid: s for tid, s in tracks.items() if tid in current_ids}

        # 5. Draw
        annotated = frame.copy()
        for s in tracks.values():
            bx1, by1, bx2, by2 = s["box"]
            v_label = f"{s['class_name']} ID:{s['id']}"
            draw_box_label(annotated, bx1, by1, bx2, by2, v_label, (0, 200, 255))
            if s["plate_text"] and s["plate_box"]:
                pb = s["plate_box"]
                pb_clamped = [max(0, pb[0]), max(0, pb[1]), min(width, pb[2]), min(height, pb[3])]
                draw_box_label(annotated, pb_clamped[0], pb_clamped[1], pb_clamped[2], pb_clamped[3], s["plate_text"], (34, 197, 94))

        out.write(annotated)
        frame_idx += 1

        if frame_idx % 30 == 0 or frame_idx == total:
            print(f"[INFO] Frame {frame_idx}/{total}  Tracks:{len(tracks)}")

        if SHOW_PREVIEW:
            cv2.imshow("Plate System", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    close_db()
    print(f"[INFO] Output video saved.")
    s = query_summary()
    print(f"[INFO] DB summary: {s['vehicles']} vehicles, {s['plates_detected']} plates, {s['events']} events")


def show_results():
    plates = query_all_plates()
    s = query_summary()
    print(f"\n{'=' * 60}")
    print(f"  DATABASE SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Vehicles tracked:     {s['vehicles']}")
    print(f"  Plates detected:      {s['plates_detected']}")
    print(f"  Total detection events: {s['events']}")
    print(f"{'=' * 60}\n")
    if plates:
        print(f"{'Track ID':<10} {'Class':<12} {'Plate':<15} {'Conf':<8} {'Count':<6} {'First Seen'}")
        print("-" * 80)
        for p in plates:
            print(f"{p['vehicle_track_id']:<10} {p['class_name']:<12} {p['plate_text']:<15} {p['confidence']:<8.2f} {p['detection_count']:<6} {p['first_seen']}")
    else:
        print("  No plates found in database.")


def main():
    parser = argparse.ArgumentParser(description="Vehicle tracking + plate recognition -> SQL DB")
    parser.add_argument("--input", default=str(INPUT_VIDEO), help="Input video path")
    parser.add_argument("--query", action="store_true", help="Show stored results and exit")
    args = parser.parse_args()

    if args.query:
        show_results()
        return

    for p in [args.input, VEHICLE_MODEL, PLATE_MODEL]:
        if not Path(p).is_file():
            print(f"[ERROR] Not found: {p}")
            return

    ocr = init_ocr()
    process_video(args.input, ocr)


if __name__ == "__main__":
    main()
