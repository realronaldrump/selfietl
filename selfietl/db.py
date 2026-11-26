from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator


sqlite3.register_adapter(datetime, lambda value: value.isoformat(sep=" "))
sqlite3.register_converter("timestamp", lambda value: datetime.fromisoformat(value.decode("utf-8")))


SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS photos (
    hash TEXT PRIMARY KEY,
    path TEXT NOT NULL,
    captured_at TIMESTAMP NOT NULL,
    width INT,
    height INT,
    file_size INT,
    camera_make TEXT,
    camera_model TEXT,
    perceptual_hash TEXT,
    detected_at TIMESTAMP,
    landmarks_path TEXT,
    quality_score REAL,
    yaw REAL,
    pitch REAL,
    roll REAL,
    eye_open_ratio REAL,
    mouth_open_ratio REAL,
    skipped BOOLEAN DEFAULT 0,
    skip_reason TEXT,
    user_override BOOLEAN DEFAULT 0,
    warnings_json TEXT DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY,
    name TEXT,
    source_folder TEXT,
    created_at TIMESTAMP,
    last_scanned_at TIMESTAMP,
    canonical_landmarks_path TEXT,
    config_json TEXT
);

CREATE TABLE IF NOT EXISTS project_photos (
    project_id INT REFERENCES projects(id) ON DELETE CASCADE,
    photo_hash TEXT REFERENCES photos(hash) ON DELETE CASCADE,
    added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (project_id, photo_hash)
);

CREATE TABLE IF NOT EXISTS renders (
    id INTEGER PRIMARY KEY,
    project_id INT REFERENCES projects(id),
    output_path TEXT,
    config_json TEXT,
    started_at TIMESTAMP,
    finished_at TIMESTAMP,
    status TEXT,
    error TEXT
);

CREATE TABLE IF NOT EXISTS face_shape_measurements (
    photo_hash TEXT PRIMARY KEY REFERENCES photos(hash) ON DELETE CASCADE,
    algorithm_version TEXT NOT NULL,
    source_signature TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    contour_json TEXT,
    eligible BOOLEAN NOT NULL DEFAULT 0,
    reasons_json TEXT NOT NULL DEFAULT '[]',
    capture_profile TEXT NOT NULL,
    computed_at TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS face_shape_profiles (
    project_id INT PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE,
    algorithm_version TEXT NOT NULL,
    baseline_json TEXT NOT NULL,
    correction_json TEXT NOT NULL,
    calibration_json TEXT,
    source_revision TEXT NOT NULL,
    computed_at TIMESTAMP NOT NULL,
    updated_at TIMESTAMP NOT NULL,
    trend_json TEXT,
    trend_cache_key TEXT
);

CREATE TABLE IF NOT EXISTS hair_measurements (
    photo_hash TEXT PRIMARY KEY REFERENCES photos(hash) ON DELETE CASCADE,
    algorithm_version TEXT NOT NULL,
    source_signature TEXT NOT NULL,
    alignment_signature TEXT,
    source_mask_path TEXT,
    aligned_mask_path TEXT,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    quality_score REAL NOT NULL DEFAULT 0,
    eligible BOOLEAN NOT NULL DEFAULT 0,
    user_excluded BOOLEAN NOT NULL DEFAULT 0,
    reasons_json TEXT NOT NULL DEFAULT '[]',
    computed_at TIMESTAMP NOT NULL,
    updated_at TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS haircut_events (
    id INTEGER PRIMARY KEY,
    project_id INT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    event_date TEXT NOT NULL,
    first_after_photo_hash TEXT REFERENCES photos(hash) ON DELETE SET NULL,
    source TEXT NOT NULL CHECK(source IN ('automatic', 'manual')),
    status TEXT NOT NULL CHECK(status IN ('provisional', 'suggested', 'confirmed', 'dismissed')),
    score REAL,
    evidence_json TEXT NOT NULL DEFAULT '{}',
    created_at TIMESTAMP NOT NULL,
    updated_at TIMESTAMP NOT NULL,
    UNIQUE(project_id, first_after_photo_hash)
);

CREATE TABLE IF NOT EXISTS hair_exports (
    id INTEGER PRIMARY KEY,
    project_id INT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    analysis_revision TEXT NOT NULL,
    media_revision TEXT,
    config_json TEXT NOT NULL,
    output_path TEXT,
    started_at TIMESTAMP NOT NULL,
    finished_at TIMESTAMP,
    status TEXT NOT NULL,
    error TEXT
);

CREATE INDEX IF NOT EXISTS idx_photos_captured ON photos(captured_at);
CREATE INDEX IF NOT EXISTS idx_photos_skipped ON photos(skipped);
CREATE INDEX IF NOT EXISTS idx_photos_perceptual_hash ON photos(perceptual_hash);
CREATE INDEX IF NOT EXISTS idx_project_photos_project ON project_photos(project_id);
CREATE INDEX IF NOT EXISTS idx_project_photos_hash ON project_photos(photo_hash);
CREATE INDEX IF NOT EXISTS idx_renders_project ON renders(project_id);
CREATE INDEX IF NOT EXISTS idx_renders_project_status ON renders(project_id, status);
CREATE INDEX IF NOT EXISTS idx_face_shape_measurements_version ON face_shape_measurements(algorithm_version);
CREATE INDEX IF NOT EXISTS idx_face_shape_measurements_profile ON face_shape_measurements(capture_profile);
CREATE INDEX IF NOT EXISTS idx_hair_measurements_version ON hair_measurements(algorithm_version);
CREATE INDEX IF NOT EXISTS idx_haircut_events_project ON haircut_events(project_id, event_date);
CREATE INDEX IF NOT EXISTS idx_hair_exports_project ON hair_exports(project_id, started_at);
"""


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.migrate()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, detect_types=sqlite3.PARSE_DECLTYPES, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=30000")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def migrate(self) -> None:
        with sqlite3.connect(self.path) as conn:
            conn.executescript(SCHEMA)
            conn.execute("BEGIN IMMEDIATE")
            _ensure_column(conn, "projects", "last_scanned_at", "TIMESTAMP")
            _ensure_column(conn, "face_shape_profiles", "trend_json", "TEXT")
            _ensure_column(conn, "face_shape_profiles", "trend_cache_key", "TEXT")
            _ensure_column(conn, "haircut_events", "evidence_json", "TEXT NOT NULL DEFAULT '{}'")
            _ensure_column(conn, "hair_exports", "media_revision", "TEXT")
            if conn.execute("PRAGMA user_version").fetchone()[0] < 1:
                # Old renders changed these rows automatically while comparing
                # landmarks in different coordinate systems. Keep explicit choices.
                conn.execute("""UPDATE photos SET skipped=0, skip_reason=NULL
                                WHERE skipped=1 AND skip_reason='landmark_outlier' AND user_override=0""")
                conn.execute("UPDATE projects SET canonical_landmarks_path=NULL")
                conn.execute("PRAGMA user_version=1")

    def fetchone(self, query: str, params: tuple[Any, ...] = ()) -> sqlite3.Row | None:
        with self.connect() as conn:
            return conn.execute(query, params).fetchone()

    def fetchall(self, query: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        with self.connect() as conn:
            return conn.execute(query, params).fetchall()

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> int:
        with self.connect() as conn:
            cur = conn.execute(query, params)
            return int(cur.lastrowid)


def row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    result = dict(row)
    for key in ("config_json", "warnings_json"):
        if key in result and isinstance(result[key], str):
            try:
                result[key.removesuffix("_json")] = json.loads(result[key])
            except json.JSONDecodeError:
                result[key.removesuffix("_json")] = None
    return result


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in columns:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
