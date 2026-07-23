"""
FastAPI backend for the AI Vehicle Intelligence dashboard.
Provides:
- Video upload
- Real-time WebSocket streaming of annotated frames
- SQLite persistence of detected plates
- Watchlist management
- Alert notifications for watchlist matches
Performance options:
- PREVIEW_FRAME_SKIP: only send every Nth frame to the browser
- PREVIEW_JPEG_QUALITY: lower quality for faster streaming
- PREVIEW_MAX_FPS: throttle how fast frames are pushed
"""
import asyncio
import base64
import json
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from detector import PlateDetector
# ---------------- CONFIGURATION ----------------
DB_PATH = Path("D:/Programs/Python/Computer Vision/Number Plate/plate_data.db")
UPLOAD_DIR = Path("D:/Programs/Python/Computer Vision/Number Plate/uploads")
OUTPUT_DIR = Path("D:/Programs/Python/Computer Vision/Number Plate/outputs")
STATIC_DIR = Path("d:/Programs/Python/Computer Vision/Number Plate/static")
PLATE_DIR = STATIC_DIR / "plates"
VEHICLE_MODEL = "D:/Programs/Python/Computer Vision/Number Plate/yolov8n.pt"
PLATE_MODEL = "D:/Programs/Python/Computer Vision/Number Plate/runs/detect/train-5/weights/best.pt"
# Device: "auto" picks GPU if CUDA is available, else CPU. Or set "cpu", "0", "0,1", etc.
YOLO_DEVICE = "auto"
# OCR engine: "fast-plate-ocr" (fastest), "easyocr", or "paddleocr"
OCR_ENGINE = "fast-plate-ocr"
OCR_LANG = "en"
FAST_PLATE_OCR_MODEL = "cct-s-v2-global-model"  # or "cct-xs-v1-global-model"
# Playback / streaming performance
PREVIEW_FRAME_SKIP = 2       # send 1 preview frame every N processed frames
PREVIEW_JPEG_QUALITY = 65    # 0-100; lower = smaller messages
PREVIEW_MAX_FPS = 20.0       # cap preview streaming FPS
PREVIEW_QUEUE_SIZE = 3       # drop stale frames if frontend can't keep up
for d in [UPLOAD_DIR, OUTPUT_DIR, STATIC_DIR, PLATE_DIR]:
    d.mkdir(parents=True, exist_ok=True)
# -----------------------------------------------
app = FastAPI(title="AI Vehicle Intelligence Dashboard")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Return all unhandled exceptions as JSON so the frontend can display them."""
    import traceback
    traceback.print_exc()
    return JSONResponse(status_code=500, content={"detail": str(exc)})
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
# ---------------- DATABASE ----------------
@contextmanager
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()
def init_db():
    with get_db() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS detected_plates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id TEXT NOT NULL,
                track_id INTEGER NOT NULL,
                plate_text TEXT NOT NULL,
                confidence REAL,
                image_path TEXT,
                frame_idx INTEGER,
                alert INTEGER DEFAULT 0,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS watchlist (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate_text TEXT UNIQUE NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_plates_video ON detected_plates(video_id);
            CREATE INDEX IF NOT EXISTS idx_plates_text ON detected_plates(plate_text);
        """)
        conn.commit()
init_db()
# ---------------- WEBSOCKET MANAGER ----------------
class NumpyJSONEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy scalar types."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)
class ConnectionManager:
    def __init__(self):
        self.active = {}  # client_id -> WebSocket
    async def connect(self, client_id: str, websocket: WebSocket):
        await websocket.accept()
        self.active[client_id] = websocket
    def disconnect(self, client_id: str):
        self.active.pop(client_id, None)
    async def send(self, client_id: str, message: dict):
        ws = self.active.get(client_id)
        if ws:
            await ws.send_text(json.dumps(message, cls=NumpyJSONEncoder))
manager = ConnectionManager()
# ---------------- HELPERS ----------------
def get_watchlist() -> set:
    with get_db() as conn:
        rows = conn.execute("SELECT plate_text FROM watchlist").fetchall()
        return {row["plate_text"] for row in rows}
def add_watchlist_item(plate_text: str):
    plate_text = plate_text.strip().upper()
    if not plate_text:
        return None
    with get_db() as conn:
        try:
            cur = conn.execute("INSERT INTO watchlist (plate_text) VALUES (?)", (plate_text,))
            conn.commit()
            return cur.lastrowid
        except sqlite3.IntegrityError:
            return None
def remove_watchlist_item(plate_text: str):
    plate_text = plate_text.strip().upper()
    with get_db() as conn:
        conn.execute("DELETE FROM watchlist WHERE plate_text = ?", (plate_text,))
        conn.commit()
def save_plate_to_db(video_id: str, track_id: int, plate_text: str, frame_idx: int, image_b64: str, alert: bool):
    if not plate_text:
        return
    filename = f"{video_id}_{track_id}_{frame_idx}_{uuid.uuid4().hex[:8]}.jpg"
    image_path = PLATE_DIR / filename
    try:
        header, data = image_b64.split(",", 1)
        image_bytes = base64.b64decode(data)
        with open(image_path, "wb") as f:
            f.write(image_bytes)
    except Exception:
        image_path = None
    with get_db() as conn:
        conn.execute(
            """INSERT INTO detected_plates
               (video_id, track_id, plate_text, frame_idx, image_path, alert)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (video_id, track_id, plate_text, frame_idx, str(image_path) if image_path else None, int(alert)),
        )
        conn.commit()
def encode_frame(frame: np.ndarray, quality: int = 75) -> str:
    """Encode an OpenCV BGR image to a base64 JPEG data URL."""
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, buf = cv2.imencode(".jpg", frame, params)
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")
# ---------------- BACKGROUND PROCESSING ----------------
async def process_video_task(client_id: str, video_id: str, video_path: Path):
    """Process a video frame-by-frame and stream results to the WebSocket."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        await manager.send(client_id, {"type": "error", "message": "Could not open video file."})
        return
    detector = PlateDetector(
        vehicle_model_path=VEHICLE_MODEL,
        plate_model_path=PLATE_MODEL,
        ocr_engine=OCR_ENGINE,
        ocr_lang=OCR_LANG,
        ocr_gpu=False,
        fast_plate_ocr_model=FAST_PLATE_OCR_MODEL,
        yolo_device=YOLO_DEVICE,
    )
    watchlist = get_watchlist()
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idx = 0
    # Queue decouples processing speed from preview streaming speed.
    preview_queue = asyncio.Queue(maxsize=PREVIEW_QUEUE_SIZE)
    stop_event = asyncio.Event()
    async def sender():
        """Consume the preview queue and send frames at a capped rate."""
        min_frame_interval = 1.0 / PREVIEW_MAX_FPS if PREVIEW_MAX_FPS > 0 else 0
        last_send = 0
        while not stop_event.is_set() or not preview_queue.empty():
            try:
                msg = await asyncio.wait_for(preview_queue.get(), timeout=0.1)
            except asyncio.TimeoutError:
                continue
            now = asyncio.get_event_loop().time()
            elapsed = now - last_send
            if elapsed < min_frame_interval:
                await asyncio.sleep(min_frame_interval - elapsed)
            await manager.send(client_id, msg)
            last_send = asyncio.get_event_loop().time()
    sender_task = asyncio.create_task(sender())
    await manager.send(client_id, {
        "type": "started",
        "video_id": video_id,
        "total_frames": total_frames,
        "fps": fps,
    })
    loop = asyncio.get_event_loop()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # Run heavy CV work in a thread so the event loop stays alive.
            annotated, detections, plates, alerts = await loop.run_in_executor(
                None, detector.process_frame, frame, frame_idx, watchlist
            )
            # Send preview frames at a reduced rate to keep the UI responsive.
            if frame_idx % PREVIEW_FRAME_SKIP == 0:
                frame_b64 = encode_frame(annotated, quality=PREVIEW_JPEG_QUALITY)
                msg = {
                    "type": "frame",
                    "frame_idx": frame_idx,
                    "image": frame_b64,
                    "detections": detections,
                }
                # If the queue is full, drop the oldest frame so we don't lag behind.
                if preview_queue.full():
                    try:
                        preview_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                preview_queue.put_nowait(msg)
            for plate in plates:
                await manager.send(client_id, {"type": "plate", **plate})
                save_plate_to_db(
                    video_id=video_id,
                    track_id=plate["track_id"],
                    plate_text=plate["plate_text"],
                    frame_idx=plate["frame_idx"],
                    image_b64=plate["image"],
                    alert=plate["alert"],
                )
            for alert in alerts:
                await manager.send(client_id, {"type": "alert", **alert})
            frame_idx += 1
    except Exception as exc:
        await manager.send(client_id, {"type": "error", "message": str(exc)})
    finally:
        cap.release()
        stop_event.set()
        await sender_task
        await manager.send(client_id, {"type": "complete", "frames_processed": frame_idx})
# ---------------- API ENDPOINTS ----------------
@app.get("/")
def serve_dashboard():
    dashboard_path = Path(__file__).resolve().parent / "index.html"
    if not dashboard_path.is_file():
        return JSONResponse(
            status_code=404,
            content={"detail": f"Dashboard file not found at {dashboard_path}"},
        )
    return FileResponse(str(dashboard_path))
@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    video_id = uuid.uuid4().hex[:12]
    ext = Path(file.filename).suffix or ".mp4"
    video_path = UPLOAD_DIR / f"{video_id}{ext}"
    with open(video_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)
    return {"video_id": video_id, "filename": file.filename}
@app.get("/plates")
def list_plates(video_id: str = None):
    with get_db() as conn:
        if video_id:
            rows = conn.execute(
                "SELECT * FROM detected_plates WHERE video_id = ? ORDER BY created_at DESC",
                (video_id,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM detected_plates ORDER BY created_at DESC").fetchall()
        return [{"id": r["id"], "video_id": r["video_id"], "track_id": r["track_id"],
                 "plate_text": r["plate_text"], "frame_idx": r["frame_idx"],
                 "image_path": r["image_path"], "alert": bool(r["alert"]),
                 "created_at": r["created_at"]} for r in rows]
@app.get("/watchlist")
def list_watchlist():
    with get_db() as conn:
        rows = conn.execute("SELECT * FROM watchlist ORDER BY created_at DESC").fetchall()
        return [{"id": r["id"], "plate_text": r["plate_text"], "created_at": r["created_at"]} for r in rows]
@app.post("/watchlist/{plate_text}")
def add_to_watchlist(plate_text: str):
    row_id = add_watchlist_item(plate_text)
    if row_id is None:
        return {"success": False, "message": "Already in watchlist or empty."}
    return {"success": True, "plate_text": plate_text.strip().upper()}
@app.delete("/watchlist/{plate_text}")
def delete_from_watchlist(plate_text: str):
    remove_watchlist_item(plate_text)
    return {"success": True}
# ---------------- WEBSOCKET ----------------
@app.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    await manager.connect(client_id, websocket)
    try:
        while True:
            data = await websocket.receive_text()
            msg = json.loads(data)
            action = msg.get("action")
            if action == "process":
                video_id = msg.get("video_id")
                ext = msg.get("ext", ".mp4")
                video_path = UPLOAD_DIR / f"{video_id}{ext}"
                if video_path.exists():
                    # Run processing in the background so the WebSocket stays responsive.
                    asyncio.create_task(process_video_task(client_id, video_id, video_path))
                else:
                    await manager.send(client_id, {"type": "error", "message": "Video not found."})
            elif action == "refresh_watchlist":
                await manager.send(client_id, {
                    "type": "watchlist",
                    "items": list(get_watchlist()),
                })
    except WebSocketDisconnect:
        manager.disconnect(client_id)
    except Exception as exc:
        await manager.send(client_id, {"type": "error", "message": str(exc)})
        manager.disconnect(client_id)
if __name__ == "__main__":
    import uvicorn
    print("[INFO] Starting AI Vehicle Intelligence server on http://127.0.0.1:8000")
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=False, log_level="info")