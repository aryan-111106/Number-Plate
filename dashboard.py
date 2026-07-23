"""
Dashboard: Two-thread Number Plate Recognition Web Server.

Usage:
    python dashboard.py
    # then open http://localhost:5000
"""

import json
import os
import re
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, Response, jsonify, render_template, request
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))

from sort import Sort
from plate_system import (
    init_ocr, detect_objects, detect_plates_in_crops, assign_plates,
    prepare_plate_crop, ocr_with_best_preprocess, clean_plate_text,
    correct_plate_text, draw_box_label, iou, VEHICLE_CLASSES
)
from database import init_db, upsert_vehicle, upsert_plate, insert_event

# ---------------------------------------------------------------------------
# Paths & Config
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).parent
VEHICLE_MODEL_PATH = str(PROJECT_DIR / "yolov8n.pt")
PLATE_MODEL_PATH   = str(PROJECT_DIR / "runs/detect/train-5/weights/best.pt")
WATCH_LIST_PATH    = PROJECT_DIR / "watch_list.json"
CAPTURE_DIR        = PROJECT_DIR / "static" / "captures"
PLATE_CAPTURE_DIR  = CAPTURE_DIR / "plates"
VEHICLE_CAPTURE_DIR = CAPTURE_DIR / "vehicles"

YOLO_CONF       = 0.40
PLATE_CONF      = 0.35
SORT_MAX_AGE    = 30
SORT_MIN_HITS   = 2
SORT_IOU_THRESH = 0.3
JPEG_QUALITY    = 60
STREAM_WIDTH    = 1280
STREAM_HEIGHT   = 720
ROI_FALLBACK_N  = 10
MIN_PLATE_LEN   = 4
OCR_ONCE_CONF   = 0.75
ALERT_COOLDOWN  = 10  # seconds

for p in [CAPTURE_DIR, PLATE_CAPTURE_DIR, VEHICLE_CAPTURE_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Display draw helper (adapted for 720p canvas)
# ---------------------------------------------------------------------------
def draw_box_label_small(frame, x1, y1, x2, y2, label, color):
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
    if not label:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    text_thickness = 1
    (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, text_thickness)
    pad = 4
    if y1 - text_h - pad - 2 > 0:
        bg_y1, bg_y2 = y1 - text_h - pad - 2, y1
        text_y = y1 - 2
    else:
        bg_y1, bg_y2 = y2, y2 + text_h + pad + 2
        text_y = y2 + text_h + 2
    cv2.rectangle(frame, (x1, bg_y1), (x1 + text_w + pad * 2, bg_y2), color, -1)
    cv2.putText(frame, label, (x1 + pad, text_y), font, font_scale, (255, 255, 255), text_thickness, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Watch-list helpers
# ---------------------------------------------------------------------------
def load_watch_list():
    if WATCH_LIST_PATH.exists():
        try:
            with open(WATCH_LIST_PATH) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return []
    return []

def save_watch_list(plates):
    with open(WATCH_LIST_PATH, "w") as f:
        json.dump(plates, f, indent=2)

# ---------------------------------------------------------------------------
# Module-level models (loaded once)
# ---------------------------------------------------------------------------
print("[INFO] Loading vehicle model ...")
vehicle_model = YOLO(VEHICLE_MODEL_PATH)
print("[INFO] Loading plate model ...")
plate_model = YOLO(PLATE_MODEL_PATH)
print("[INFO] Initialising OCR ...")
ocr = init_ocr()
print("[INFO] All models loaded.")

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------
frame_queue: deque = deque(maxlen=8)
frame_queue_lock = threading.Lock()

display_frame_jpeg = None
display_frame_lock = threading.Lock()

latest_track_states: dict = {}
track_states_lock = threading.Lock()

# Global counters / flags
state_lock = threading.Lock()
state = {
    "frame": 0,
    "total": 0,
    "tracks": 0,
    "done": False,
    "active": False,
}

plates_list: list = []
plates_lock = threading.Lock()
plate_id_counter = 0
plate_ids: dict = {}  # plate_text -> int ID

alerts_list: list = []
alerts_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Reader thread
# ---------------------------------------------------------------------------
def reader_loop(video_path: str):
    """Reads video frames and pushes them to the processor queue."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        with state_lock:
            state["done"] = True
            state["active"] = False
        return

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    with state_lock:
        state["total"] = total
        state["frame"] = 0
        state["active"] = True
        state["done"] = False

    proc_frame = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ---- push original frame to processor ----
        with frame_queue_lock:
            frame_queue.append(frame)

        # ---- throttle to processor speed ----
        time.sleep(0.07)

        # ---- status update ----
        proc_frame += 1
        with state_lock:
            state["frame"] = proc_frame

    cap.release()
    with state_lock:
        state["done"] = True
        state["active"] = False
    print(f"[INFO] Reader finished. Processed {proc_frame} frames.")

# ---------------------------------------------------------------------------
# Processor thread (YOLO + SORT + OCR)
# ---------------------------------------------------------------------------
def processor_loop():
    """Pops frames from queue, runs detection / tracking / OCR, updates state."""
    global latest_track_states, display_frame_jpeg

    tracker = Sort(max_age=SORT_MAX_AGE, min_hits=SORT_MIN_HITS,
                   iou_threshold=SORT_IOU_THRESH)
    tracks: dict = {}
    last_alert_time: dict = {}
    latest_plate_imgs: dict = {}
    watch_list = load_watch_list()
    proc_frame = 0

    while True:
        with state_lock:
            done = state["done"]
        if done and not frame_queue:
            break

        frame = None
        with frame_queue_lock:
            if frame_queue:
                frame = frame_queue.popleft()

        if frame is None:
            time.sleep(0.005)
            continue

        proc_frame += 1

        # 1. Detect vehicles
        vehicles = detect_objects(vehicle_model, frame, VEHICLE_CLASSES,
                                  conf=YOLO_CONF)

        # 2. Detect plates in vehicle crops
        plates = detect_plates_in_crops(plate_model, frame, vehicles) if vehicles else []
        assigned = assign_plates(vehicles, plates)

        # 3. Update SORT tracker
        if vehicles:
            dets_np = np.array([[v["x1"], v["y1"], v["x2"], v["y2"], v["conf"]]
                                for v in vehicles])
        else:
            dets_np = np.empty((0, 5))

        sort_tracks = tracker.update(dets_np)
        current_ids = set()

        for trk in sort_tracks:
            x1, y1, x2, y2, tid = (int(trk[0]), int(trk[1]),
                                    int(trk[2]), int(trk[3]),
                                    int(trk[4]))
            tid = int(tid)
            current_ids.add(tid)
            track_box = [x1, y1, x2, y2]

            if tid not in tracks:
                tracks[tid] = {
                    "id": tid,
                    "class_name": "vehicle",
                    "plate_text": "",
                    "plate_conf": 0.0,
                    "plate_box": None,
                    "box": track_box,
                    "watched": False,
                }

            tstate = tracks[tid]

            # Translate plate box with vehicle motion
            if tstate["box"] and tstate["plate_box"]:
                old_cx = (tstate["box"][0] + tstate["box"][2]) / 2
                old_cy = (tstate["box"][1] + tstate["box"][3]) / 2
                new_cx = (track_box[0] + track_box[2]) / 2
                new_cy = (track_box[1] + track_box[3]) / 2
                dx = new_cx - old_cx
                dy = new_cy - old_cy
                tstate["plate_box"] = [
                    int(v + d) for v, d in zip(tstate["plate_box"],
                                                [dx, dy, dx, dy])
                ]
            tstate["box"] = track_box

            # Match to nearest detection
            best_iou_val, best_det = 0.0, -1
            for di, det in enumerate(vehicles):
                iou_val = iou(track_box,
                              [det["x1"], det["y1"], det["x2"], det["y2"]])
                if iou_val > best_iou_val:
                    best_iou_val = iou_val
                    best_det = di

            if best_det >= 0 and best_iou_val >= SORT_IOU_THRESH:
                det = vehicles[best_det]
                tstate["class_name"] = vehicle_model.names.get(det["class_id"], "vehicle")
                if best_det < len(assigned) and assigned[best_det]:
                    best_plate = max(assigned[best_det],
                                     key=lambda p: p["conf"])
                    tstate["plate_box"] = [
                        best_plate["x1"], best_plate["y1"],
                        best_plate["x2"], best_plate["y2"],
                    ]

                    # One-shot OCR
                    if not tstate["plate_text"] or tstate["plate_conf"] < OCR_ONCE_CONF:
                        crop = prepare_plate_crop(frame, best_plate)
                        if crop.size > 0:
                            raw_text, raw_conf = ocr_with_best_preprocess(ocr, crop)
                            text = clean_plate_text(raw_text)
                            if text and len(text) >= MIN_PLATE_LEN and raw_conf > tstate["plate_conf"]:
                                tstate["plate_text"] = correct_plate_text(text)
                                tstate["plate_conf"] = raw_conf

                                # Save plate crop
                                save_text = tstate["plate_text"]
                                plate_img_path = PLATE_CAPTURE_DIR / f"{save_text}_{tid}_{proc_frame}.jpg"
                                cv2.imwrite(str(plate_img_path), crop)
                                latest_plate_imgs[save_text] = f"/static/captures/plates/{plate_img_path.name}"

                                # Save vehicle crop
                                vcrop = frame[max(0, track_box[1]):min(frame.shape[0], track_box[3]),
                                              max(0, track_box[0]):min(frame.shape[1], track_box[2])]
                                if vcrop.size > 0:
                                    vimg_path = VEHICLE_CAPTURE_DIR / f"{save_text}_{tid}_{proc_frame}.jpg"
                                    cv2.imwrite(str(vimg_path), vcrop)

            # Watch-list alert
            tstate["watched"] = tstate["plate_text"] in watch_list
            if tstate["watched"]:
                now = time.time()
                ptext = tstate["plate_text"]
                if ptext not in last_alert_time or (now - last_alert_time[ptext]) > ALERT_COOLDOWN:
                    with alerts_lock:
                        alerts_list.append({
                            "plate": ptext,
                            "time": time.strftime("%H:%M:%S"),
                        })
                    last_alert_time[ptext] = now

        # Prune dead tracks
        tracks = {tid: s for tid, s in tracks.items() if tid in current_ids}

        # Refresh watch list periodically
        watch_list = load_watch_list()

        # Publish track states for reader
        with track_states_lock:
            latest_track_states.clear()
            latest_track_states.update(tracks)

        # Build plates list for API
        global plate_id_counter
        seen = set()
        new_plates = []
        for s in tracks.values():
            pt = s["plate_text"]
            if pt and pt not in seen:
                seen.add(pt)
                if pt not in plate_ids:
                    plate_id_counter += 1
                    plate_ids[pt] = plate_id_counter
                new_plates.append({
                    "id": plate_ids[pt],
                    "text": pt,
                    "conf": round(s["plate_conf"], 2),
                    "vehicle_class": s.get("class_name", "vehicle"),
                    "watched": pt in watch_list,
                    "plate_image": latest_plate_imgs.get(pt, ""),
                })
        with plates_lock:
            for pl in new_plates:
                if not any(p["text"] == pl["text"] for p in plates_list):
                    plates_list.append(pl)

        # Update status track count
        with state_lock:
            state["tracks"] = len(tracks)

        # ---- draw display frame (alignment guaranteed: same frame) ----
        h, w = frame.shape[:2]
        scale_x = STREAM_WIDTH / w
        scale_y = STREAM_HEIGHT / h
        small = cv2.resize(frame, (STREAM_WIDTH, STREAM_HEIGHT),
                           interpolation=cv2.INTER_LINEAR)

        if tracks:
            for tid, trk in tracks.items():
                bx = trk.get("box")
                if bx:
                    sx1 = int(bx[0] * scale_x)
                    sy1 = int(bx[1] * scale_y)
                    sx2 = int(bx[2] * scale_x)
                    sy2 = int(bx[3] * scale_y)
                    is_watched = trk.get("watched", False)
                    v_color = (0, 0, 255) if is_watched else (0, 200, 255)
                    v_label = f"ID:{tid} {trk.get('class_name', 'vehicle')}"
                    if is_watched:
                        v_label += " [WATCHED]"
                    draw_box_label_small(small, sx1, sy1, sx2, sy2, v_label, v_color)

                pb = trk.get("plate_box")
                if pb:
                    psx1 = int(pb[0] * scale_x)
                    psy1 = int(pb[1] * scale_y)
                    psx2 = int(pb[2] * scale_x)
                    psy2 = int(pb[3] * scale_y)
                    is_watched = trk.get("watched", False)
                    p_color = (0, 0, 255) if is_watched else (34, 197, 94)
                    draw_box_label_small(small, psx1, psy1, psx2, psy2,
                                         trk.get("plate_text", ""), p_color)
        else:
            cv2.putText(small, "Detection initializing...", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1, cv2.LINE_AA)

        ret_jpeg, jpeg = cv2.imencode(".jpg", small,
                                      [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ret_jpeg:
            with display_frame_lock:
                display_frame_jpeg = jpeg.tobytes()

    print("[INFO] Processor finished.")

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["SECRET_KEY"] = "plate-dashboard-secret"
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("dashboard.html")

@app.route("/video_frame")
def video_frame():
    """Return the latest single JPEG frame."""
    with display_frame_lock:
        jpeg = display_frame_jpeg
    if jpeg is None:
        # Return a blank frame
        blank = np.zeros((STREAM_HEIGHT, STREAM_WIDTH, 3), dtype=np.uint8)
        ret, buf = cv2.imencode(".jpg", blank,
                                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        jpeg = buf.tobytes()
    return Response(jpeg, mimetype="image/jpeg")

@app.route("/video_feed")
def video_feed():
    """MJPEG stream of the latest frame."""
    def generate():
        while True:
            with display_frame_lock:
                jpeg = display_frame_jpeg
            if jpeg is not None:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
            else:
                # Send a minimal blank frame so the browser doesn't stall
                blank = np.zeros((STREAM_HEIGHT, STREAM_WIDTH, 3),
                                 dtype=np.uint8)
                ret, buf = cv2.imencode(".jpg", blank,
                                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
            time.sleep(0.03)
    return Response(generate(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/upload", methods=["POST"])
def upload_video():
    """Accept a video file upload and start processing threads."""
    file = request.files.get("video") or request.files.get("file")
    if not file or not file.filename:
        return jsonify({"error": "No file provided"}), 400

    ext = Path(file.filename).suffix
    if ext.lower() not in (".mp4", ".avi", ".mov", ".mkv"):
        return jsonify({"error": "Unsupported format. Use .mp4, .avi, .mov, or .mkv"}), 400
    # Save uploaded file
    upload_dir = PROJECT_DIR / "uploads"
    upload_dir.mkdir(exist_ok=True)
    save_path = upload_dir / f"upload_{uuid.uuid4().hex}{ext}"
    file.save(str(save_path))

    print(f"[INFO] Video uploaded: {save_path}")

    # Start threads
    reader_thread = threading.Thread(target=reader_loop,
                                     args=(str(save_path),),
                                     daemon=True)
    processor_thread = threading.Thread(target=processor_loop,
                                        daemon=True)
    reader_thread.start()
    processor_thread.start()

    return jsonify({"status": "started", "path": str(save_path)})

@app.route("/api/status")
def api_status():
    with state_lock:
        s = dict(state)
    return jsonify({
        "frame": s["frame"],
        "total": s["total"],
        "tracks": s["tracks"],
        "done": s["done"],
        "active": s["active"],
    })

@app.route("/api/plates")
def api_plates():
    with plates_lock:
        return jsonify(list(plates_list))

@app.route("/api/alerts")
def api_alerts():
    with alerts_lock:
        return jsonify(list(alerts_list))

# Watch-list CRUD ------------------------------------------------------------
@app.route("/api/watch-list", methods=["GET"])
def get_watch_list():
    return jsonify(load_watch_list())

@app.route("/api/watch-list", methods=["POST"])
def add_watch_plate():
    data = request.get_json()
    plate = data.get("plate", "").strip().upper()
    if not plate:
        return jsonify({"error": "No plate provided"}), 400
    plates = load_watch_list()
    if plate not in plates:
        plates.append(plate)
        save_watch_list(plates)
    return jsonify(plates)

@app.route("/api/watch-list/<plate>", methods=["DELETE"])
def remove_watch_plate(plate):
    plates = load_watch_list()
    plates = [p for p in plates if p != plate.upper()]
    save_watch_list(plates)
    return jsonify(plates)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    init_db()
    print(f"[INFO] Starting server at http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
