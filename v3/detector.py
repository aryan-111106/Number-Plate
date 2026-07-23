#!/usr/bin/env python3
"""
Core vehicle + plate detection module for the AI Vehicle Intelligence dashboard.

This module wraps YOLO detection, SORT tracking, OCR, and watchlist checking
into a reusable class that can be driven frame-by-frame from a web backend.
"""

import base64
import re
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from sort import Sort

# Default COCO class IDs that are vehicles.
VEHICLE_CLASS_IDS = {2, 3, 5, 7}  # car, motorcycle, bus, truck


class EasyOCREngine:
    """Thin wrapper around EasyOCR."""

    def __init__(self, languages=None, gpu=False):
        if languages is None:
            languages = ["en"]
        import easyocr

        self.reader = easyocr.Reader(languages, gpu=gpu)

    def read_text(self, image: np.ndarray, min_conf: float = 0.4) -> str:
        results = self.reader.readtext(image)
        if not results:
            return ""
        results = sorted(results, key=lambda r: r[0][0][0])
        pieces = [text for (_, text, conf) in results if conf >= min_conf]
        return " ".join(pieces)


class PaddleOCREngine:
    """Thin wrapper around PaddleOCR with robust constructor fallbacks."""

    def __init__(self, lang="en", gpu=False):
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise RuntimeError(
                "PaddleOCR is not installed. Run 'pip install paddleocr paddlepaddle' "
                "or use OCR_ENGINE='easyocr'."
            ) from exc

        device = "gpu" if gpu else "cpu"
        errors = []
        attempts = [
            {"use_angle_cls": True, "lang": lang, "use_gpu": gpu, "show_log": False},
            {"use_angle_cls": True, "lang": lang, "use_gpu": gpu},
            {"use_angle_cls": True, "lang": lang, "device": device, "show_log": False},
            {"use_angle_cls": True, "lang": lang, "device": device},
            {"lang": lang, "device": device},
        ]
        for kwargs in attempts:
            try:
                self.ocr = PaddleOCR(**kwargs)
                return
            except TypeError as exc:
                errors.append(str(exc))
                continue
        raise RuntimeError("Could not initialise PaddleOCR.\n" + "\n".join(errors))

    def read_text(self, image: np.ndarray, min_conf: float = 0.4) -> str:
        result = self.ocr.ocr(image, cls=True)
        if not result or result[0] is None:
            return ""
        pieces = []
        for line in result[0]:
            _, (text, conf) = line
            if conf >= min_conf:
                pieces.append(str(text))
        return " ".join(pieces)


def init_ocr(engine: str, lang: str, gpu: bool):
    engine = engine.lower()
    if engine == "paddleocr":
        return PaddleOCREngine(lang=lang, gpu=gpu)
    return EasyOCREngine(languages=[lang], gpu=gpu)


def preprocess_for_ocr(image: np.ndarray, upscale: float = 2.5) -> np.ndarray:
    """Upscale + CLAHE + bilateral filter to improve OCR accuracy."""
    if image.size == 0:
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    h, w = gray.shape[:2]
    resized = cv2.resize(
        gray,
        (max(1, int(w * upscale)), max(1, int(h * upscale))),
        interpolation=cv2.INTER_CUBIC,
    )
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(resized)
    denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)
    return cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)


def clean_plate_text(raw_text: str, pattern: re.Pattern | None) -> str:
    text = raw_text.strip().upper().replace("\n", " ")
    if pattern is not None:
        matches = pattern.findall(text)
        text = " ".join(matches) if matches else text
    return text


def iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / (area_a + area_b - inter + 1e-6)


class PlateDetector:
    """
    Stateful detector that processes frames sequentially.

    It keeps a SORT tracker so plate text persists across frames and does not
    flicker. Call `process_frame()` for every frame of a video stream.
    """

    def __init__(
        self,
        vehicle_model_path: str,
        plate_model_path: str,
        ocr_engine: str = "easyocr",
        ocr_lang: str = "en",
        ocr_gpu: bool = False,
        yolo_device: str = "cpu",
        yolo_conf: float = 0.5,
        yolo_iou: float = 0.45,
        plate_imgsz: int = 1280,
        vehicle_crop_margin: float = 0.05,
        plate_crop_padding: int = 4,
        sort_max_age: int = 20,
        sort_min_hits: int = 2,
        sort_iou_threshold: float = 0.3,
        plate_regex: str = r"[A-Z0-9]+",
        min_ocr_conf: float = 0.4,
        ocr_upscale: float = 2.5,
        allowed_vehicle_classes=None,
    ):
        self.vehicle_model = YOLO(vehicle_model_path)
        self.plate_model = YOLO(plate_model_path)
        self.vehicle_names = self.vehicle_model.names

        self.ocr = init_ocr(ocr_engine, ocr_lang, ocr_gpu)

        self.yolo_device = self._normalise_device(yolo_device)
        self.yolo_conf = yolo_conf
        self.yolo_iou = yolo_iou
        self.plate_imgsz = plate_imgsz
        self.vehicle_crop_margin = vehicle_crop_margin
        self.plate_crop_padding = plate_crop_padding
        self.min_ocr_conf = min_ocr_conf
        self.ocr_upscale = ocr_upscale
        self.plate_regex = re.compile(plate_regex) if plate_regex else None
        self.allowed_vehicle_classes = (
            set(allowed_vehicle_classes)
            if allowed_vehicle_classes
            else VEHICLE_CLASS_IDS
        )

        self.tracker = Sort(
            max_age=sort_max_age,
            min_hits=sort_min_hits,
            iou_threshold=sort_iou_threshold,
        )
        # tid -> state dict
        self.active_tracks = {}

    @staticmethod
    def _normalise_device(device_arg):
        if isinstance(device_arg, int):
            return device_arg
        if device_arg.lower() == "cpu":
            return "cpu"
        if device_arg.isdigit():
            return int(device_arg)
        return device_arg

    def _detect_objects(
        self, model: YOLO, frame: np.ndarray, allowed_classes=None, imgsz: int = 640
    ):
        height, width = frame.shape[:2]
        results = model(
            frame,
            device=self.yolo_device,
            conf=self.yolo_conf,
            iou=self.yolo_iou,
            imgsz=imgsz,
            verbose=False,
        )
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls[0].item())
                if allowed_classes is not None and cls_id not in allowed_classes:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width, x2), min(height, y2)
                detections.append(
                    {
                        "class_id": cls_id,
                        "conf": float(box.conf[0].item()),
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                    }
                )
        return detections

    def _detect_plates_in_vehicle_crops(
        self, frame: np.ndarray, vehicles: list
    ) -> list:
        plates = []
        if not vehicles:
            return plates
        h, w = frame.shape[:2]
        for v in vehicles:
            vw = v["x2"] - v["x1"]
            vh = v["y2"] - v["y1"]
            margin_x = int(vw * self.vehicle_crop_margin)
            margin_y = int(vh * self.vehicle_crop_margin)
            cx1 = max(0, v["x1"] - margin_x)
            cy1 = max(0, v["y1"] - margin_y)
            cx2 = min(w, v["x2"] + margin_x)
            cy2 = min(h, v["y2"] + margin_y)
            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue
            crop_plates = self._detect_objects(
                self.plate_model, crop, None, imgsz=self.plate_imgsz
            )
            for p in crop_plates:
                p["x1"] += cx1
                p["y1"] += cy1
                p["x2"] += cx1
                p["y2"] += cy1
            crop_plates.sort(key=lambda x: x["conf"], reverse=True)
            plates.extend(crop_plates[:2])
        return plates

    def _assign_plates_to_vehicles(self, vehicles: list, plates: list) -> list:
        assignments = [[] for _ in vehicles]
        for plate in plates:
            cx = (plate["x1"] + plate["x2"]) // 2
            cy = (plate["y1"] + plate["y2"]) // 2
            best_idx, best_area = -1, 0
            for i, v in enumerate(vehicles):
                if v["x1"] <= cx <= v["x2"] and v["y1"] <= cy <= v["y2"]:
                    area = (v["x2"] - v["x1"]) * (v["y2"] - v["y1"])
                    if area > best_area:
                        best_area = area
                        best_idx = i
            if best_idx >= 0:
                assignments[best_idx].append(plate)
        return assignments

    def _prepare_plate_crop(self, frame: np.ndarray, plate: dict) -> np.ndarray:
        h, w = frame.shape[:2]
        x1 = max(0, plate["x1"] - self.plate_crop_padding)
        y1 = max(0, plate["y1"] - self.plate_crop_padding)
        x2 = min(w, plate["x2"] + self.plate_crop_padding)
        y2 = min(h, plate["y2"] + self.plate_crop_padding)
        crop = frame[y1:y2, x1:x2]
        if crop.size > 0:
            crop = preprocess_for_ocr(crop, self.ocr_upscale)
        return crop

    def _draw_label(self, frame: np.ndarray, x1, y1, x2, y2, label: str, color):
        thickness = 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        if not label:
            return frame
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.0
        text_thickness = 2
        (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, text_thickness)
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

    def process_frame(
        self, frame: np.ndarray, frame_idx: int, watchlist: set | None = None
    ):
        """
        Process a single frame.

        Returns:
            annotated_frame (np.ndarray)
            detections (list): current-frame vehicle/plate metadata
            new_plates (list): newly read plates with cropped images (base64)
            alerts (list): watchlist matches
        """
        if watchlist is None:
            watchlist = set()

        # 1. Detect vehicles
        vehicles = self._detect_objects(
            self.vehicle_model, frame, self.allowed_vehicle_classes, imgsz=640
        )

        # 2. Detect plates (zoomed crop around each vehicle + optional full-frame fallback)
        plates = []
        if vehicles:
            plates = self._detect_plates_in_vehicle_crops(frame, vehicles)
            if not plates:
                plates = self._detect_objects(
                    self.plate_model, frame, None, imgsz=self.plate_imgsz
                )
        else:
            plates = self._detect_objects(
                self.plate_model, frame, None, imgsz=self.plate_imgsz
            )

        # 3. Run OCR on plates assigned to vehicles
        assigned_plates = self._assign_plates_to_vehicles(vehicles, plates)
        detection_texts = []
        for d_idx, _ in enumerate(vehicles):
            text = ""
            if assigned_plates[d_idx]:
                best_plate = max(assigned_plates[d_idx], key=lambda p: p["conf"])
                crop = self._prepare_plate_crop(frame, best_plate)
                if crop.size > 0:
                    raw_text = self.ocr.read_text(crop, min_conf=self.min_ocr_conf)
                    text = clean_plate_text(raw_text, self.plate_regex)
            detection_texts.append(text)

        # 4. Update SORT tracker
        if vehicles:
            dets_np = np.array(
                [[d["x1"], d["y1"], d["x2"], d["y2"], d["conf"]] for d in vehicles]
            )
        else:
            dets_np = np.empty((0, 5))
        tracks = self.tracker.update(dets_np)

        # 5. Associate SORT tracks back to detections to inherit class/plate
        current_ids = set()
        for trk in tracks:
            x1, y1, x2, y2, tid = trk
            tid = int(tid)
            current_ids.add(tid)
            track_box = [int(x1), int(y1), int(x2), int(y2)]

            state = self.active_tracks.get(tid)
            if state is None:
                state = {
                    "track_id": tid,
                    "box": track_box,
                    "class_name": "vehicle",
                    "conf": 0.0,
                    "plate_text": "",
                    "plate_box": None,
                    "watchlist_match": False,
                }
                self.active_tracks[tid] = state
            else:
                # Move persisted plate box along with the vehicle.
                if state["box"] and state["plate_box"]:
                    old_cx = (state["box"][0] + state["box"][2]) / 2
                    old_cy = (state["box"][1] + state["box"][3]) / 2
                    new_cx = (track_box[0] + track_box[2]) / 2
                    new_cy = (track_box[1] + track_box[3]) / 2
                    dx, dy = new_cx - old_cx, new_cy - old_cy
                    state["plate_box"] = [
                        int(v + d) for v, d in zip(state["plate_box"], [dx, dy, dx, dy])
                    ]
                state["box"] = track_box

            best_iou, best_det_idx = 0.0, -1
            for d_idx, det in enumerate(vehicles):
                iou_val = iou(track_box, [det["x1"], det["y1"], det["x2"], det["y2"]])
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_det_idx = d_idx

            if best_det_idx >= 0 and best_iou >= 0.3:
                det = vehicles[best_det_idx]
                state["class_name"] = self.vehicle_names.get(det["class_id"], "vehicle")
                state["conf"] = det["conf"]
                text = detection_texts[best_det_idx]
                if text and assigned_plates[best_det_idx]:
                    best_plate = max(
                        assigned_plates[best_det_idx], key=lambda p: p["conf"]
                    )
                    state["plate_text"] = text
                    state["plate_box"] = [
                        best_plate["x1"],
                        best_plate["y1"],
                        best_plate["x2"],
                        best_plate["y2"],
                    ]
                    state["watchlist_match"] = text in watchlist

        # Remove dead tracks
        self.active_tracks = {
            tid: s for tid, s in self.active_tracks.items() if tid in current_ids
        }

        # 6. Build output frame + metadata
        annotated = frame.copy()
        h, w = annotated.shape[:2]
        detections_meta = []
        new_plates = []
        alerts = []

        for state in self.active_tracks.values():
            is_alert = state.get("watchlist_match", False)
            v_color = (0, 0, 255) if is_alert else (0, 200, 255)
            v_label = f"{state['class_name']} {state['conf']:.2f}"
            self._draw_label(
                annotated,
                state["box"][0],
                state["box"][1],
                state["box"][2],
                state["box"][3],
                v_label,
                v_color,
            )

            detections_meta.append(
                {
                    "track_id": state["track_id"],
                    "type": "vehicle",
                    "label": v_label,
                    "box": state["box"],
                    "alert": is_alert,
                }
            )

            if state["plate_text"] and state["plate_box"]:
                pb = [
                    max(0, state["plate_box"][0]),
                    max(0, state["plate_box"][1]),
                    min(w, state["plate_box"][2]),
                    min(h, state["plate_box"][3]),
                ]
                self._draw_label(
                    annotated,
                    pb[0],
                    pb[1],
                    pb[2],
                    pb[3],
                    state["plate_text"],
                    (34, 197, 94),
                )
                detections_meta.append(
                    {
                        "track_id": state["track_id"],
                        "type": "plate",
                        "label": state["plate_text"],
                        "box": pb,
                        "alert": is_alert,
                    }
                )

                # Emit a plate crop + OCR result (throttle by only emitting when text is new/non-empty)
                crop = frame[pb[1] : pb[3], pb[0] : pb[2]]
                if crop.size > 0:
                    _, buf = cv2.imencode(".jpg", crop)
                    plate_b64 = "data:image/jpeg;base64," + base64.b64encode(
                        buf
                    ).decode("utf-8")
                    new_plates.append(
                        {
                            "track_id": state["track_id"],
                            "plate_text": state["plate_text"],
                            "frame_idx": frame_idx,
                            "image": plate_b64,
                            "alert": is_alert,
                        }
                    )
                    if is_alert:
                        alerts.append(
                            {
                                "track_id": state["track_id"],
                                "plate_text": state["plate_text"],
                                "frame_idx": frame_idx,
                            }
                        )

        return annotated, detections_meta, new_plates, alerts
