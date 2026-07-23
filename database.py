import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent / "plate_data.db"
_conn = None


def get_connection() -> sqlite3.Connection:
    global _conn
    if _conn is not None:
        try:
            _conn.execute("SELECT 1")
            return _conn
        except sqlite3.Error:
            pass
    _conn = sqlite3.connect(str(DB_PATH))
    _conn.row_factory = sqlite3.Row
    _conn.execute("PRAGMA journal_mode=WAL")
    _conn.execute("PRAGMA foreign_keys=ON")
    return _conn


def close_db():
    global _conn
    if _conn is not None:
        _conn.close()
        _conn = None


def init_db():
    conn = get_connection()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS vehicles (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            track_id        INTEGER NOT NULL UNIQUE,
            class_name      TEXT NOT NULL DEFAULT 'vehicle',
            first_seen      TEXT NOT NULL,
            last_seen       TEXT NOT NULL,
            frame_count     INTEGER NOT NULL DEFAULT 1
        );

        CREATE TABLE IF NOT EXISTS plate_detections (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            vehicle_id      INTEGER NOT NULL REFERENCES vehicles(id),
            plate_text      TEXT NOT NULL DEFAULT '',
            confidence      REAL DEFAULT 0.0,
            first_seen      TEXT NOT NULL,
            last_seen       TEXT NOT NULL,
            detection_count INTEGER NOT NULL DEFAULT 1
        );

        CREATE TABLE IF NOT EXISTS detection_events (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            vehicle_id      INTEGER NOT NULL REFERENCES vehicles(id),
            plate_id        INTEGER REFERENCES plate_detections(id),
            frame_number    INTEGER NOT NULL,
            timestamp       TEXT NOT NULL,
            v_x1            INTEGER NOT NULL,
            v_y1            INTEGER NOT NULL,
            v_x2            INTEGER NOT NULL,
            v_y2            INTEGER NOT NULL,
            p_x1            INTEGER,
            p_y1            INTEGER,
            p_x2            INTEGER,
            p_y2            INTEGER
        );

        CREATE INDEX IF NOT EXISTS idx_vehicles_track ON vehicles(track_id);
        CREATE INDEX IF NOT EXISTS idx_plate_text ON plate_detections(plate_text);
        CREATE INDEX IF NOT EXISTS idx_events_frame ON detection_events(frame_number);
        CREATE INDEX IF NOT EXISTS idx_events_vehicle ON detection_events(vehicle_id);
    """)
    conn.commit()


def upsert_vehicle(track_id: int, class_name: str, frame_count_inc: int = 1) -> int:
    now = datetime.now().isoformat(timespec="seconds")
    conn = get_connection()
    existing = conn.execute(
        "SELECT id, frame_count FROM vehicles WHERE track_id = ?", (track_id,)
    ).fetchone()
    if existing:
        conn.execute(
            "UPDATE vehicles SET last_seen = ?, frame_count = frame_count + ?, class_name = ? WHERE track_id = ?",
            (now, frame_count_inc, class_name, track_id),
        )
        vid = existing["id"]
    else:
        cur = conn.execute(
            "INSERT INTO vehicles (track_id, class_name, first_seen, last_seen, frame_count) VALUES (?, ?, ?, ?, ?)",
            (track_id, class_name, now, now, frame_count_inc),
        )
        vid = cur.lastrowid
    conn.commit()
    return vid


def upsert_plate(vehicle_id: int, plate_text: str, confidence: float) -> int:
    now = datetime.now().isoformat(timespec="seconds")
    conn = get_connection()
    row = conn.execute(
        "SELECT id, plate_text, confidence, detection_count FROM plate_detections WHERE vehicle_id = ? AND plate_text = ?",
        (vehicle_id, plate_text),
    ).fetchone()
    if row and plate_text:
        conn.execute(
            "UPDATE plate_detections SET last_seen = ?, detection_count = detection_count + 1 WHERE id = ?",
            (now, row["id"]),
        )
        pid = row["id"]
    elif plate_text:
        cur = conn.execute(
            "INSERT INTO plate_detections (vehicle_id, plate_text, confidence, first_seen, last_seen) VALUES (?, ?, ?, ?, ?)",
            (vehicle_id, plate_text, confidence, now, now),
        )
        pid = cur.lastrowid
    else:
        pid = None
    conn.commit()
    return pid


def insert_event(vehicle_id: int, frame_number: int, vbox: tuple, plate_id: int = None, pbox: tuple = None):
    now = datetime.now().isoformat(timespec="seconds")
    conn = get_connection()
    conn.execute(
        """INSERT INTO detection_events
           (vehicle_id, plate_id, frame_number, timestamp, v_x1, v_y1, v_x2, v_y2, p_x1, p_y1, p_x2, p_y2)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (vehicle_id, plate_id, frame_number, now,
         vbox[0], vbox[1], vbox[2], vbox[3],
         *(pbox if pbox else (None, None, None, None))),
    )
    conn.commit()


def query_all_plates():
    conn = get_connection()
    rows = conn.execute("""
        SELECT v.track_id  AS vehicle_track_id,
               v.class_name,
               p.plate_text,
               p.confidence,
               p.first_seen,
               p.detection_count
        FROM plate_detections p
        JOIN vehicles v ON v.id = p.vehicle_id
        WHERE p.plate_text != ''
        ORDER BY p.last_seen DESC
    """).fetchall()
    return [dict(r) for r in rows]


def query_summary():
    conn = get_connection()
    vehicles = conn.execute("SELECT COUNT(*) AS cnt FROM vehicles").fetchone()["cnt"]
    plates = conn.execute("SELECT COUNT(*) AS cnt FROM plate_detections WHERE plate_text != ''").fetchone()["cnt"]
    events = conn.execute("SELECT COUNT(*) AS cnt FROM detection_events").fetchone()["cnt"]
    return {"vehicles": vehicles, "plates_detected": plates, "events": events}
