"""SQLite database (one file: data/lecturemind.db). Plain sqlite3, no ORM."""
import sqlite3
from contextlib import contextmanager

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at    TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS lectures (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id            INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title              TEXT NOT NULL,
    filename           TEXT NOT NULL,
    kind               TEXT NOT NULL DEFAULT 'video',  -- video / pdf
    status             TEXT NOT NULL DEFAULT 'uploaded',  -- uploaded/processing/ready/failed
    step               TEXT,                               -- current pipeline step shown in the UI
    progress           REAL NOT NULL DEFAULT 0,
    error              TEXT,
    duration           REAL,                               -- seconds (video) or number of pages (pdf)
    language           TEXT,
    processing_seconds REAL,
    created_at         TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS segments (
    lecture_id INTEGER NOT NULL REFERENCES lectures(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL, start REAL NOT NULL, end REAL NOT NULL, text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    lecture_id INTEGER NOT NULL REFERENCES lectures(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL, start REAL NOT NULL, end REAL NOT NULL, text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS questions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    lecture_id INTEGER NOT NULL REFERENCES lectures(id) ON DELETE CASCADE,
    question   TEXT NOT NULL,
    answer     TEXT NOT NULL,
    sources    TEXT NOT NULL,   -- JSON list of retrieved chunks
    latency_ms INTEGER,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS docs (
    lecture_id INTEGER NOT NULL REFERENCES lectures(id) ON DELETE CASCADE,
    kind       TEXT NOT NULL,   -- study_guide / quiz
    content    TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (lecture_id, kind)
);
CREATE TABLE IF NOT EXISTS logs (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts       TEXT DEFAULT CURRENT_TIMESTAMP,
    username TEXT,
    action   TEXT NOT NULL,
    detail   TEXT
);
CREATE INDEX IF NOT EXISTS ix_segments ON segments(lecture_id, idx);
CREATE INDEX IF NOT EXISTS ix_chunks ON chunks(lecture_id, idx);
"""


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def get_db():
    conn = connect()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_db() as db:
        db.execute("PRAGMA journal_mode = WAL")  # lets the background job write while pages read
        db.executescript(SCHEMA)
        # upgrade databases created before PDF support
        columns = [r["name"] for r in db.execute("PRAGMA table_info(lectures)")]
        if "kind" not in columns:
            db.execute("ALTER TABLE lectures ADD COLUMN kind TEXT NOT NULL DEFAULT 'video'")
        # a lecture stuck in "processing" means the server stopped mid-way
        db.execute(
            "UPDATE lectures SET status='failed', error='Server restarted during processing. Click Reprocess.' "
            "WHERE status='processing'"
        )


def log(action: str, detail: str = "", username: str | None = None) -> None:
    with get_db() as db:
        db.execute("INSERT INTO logs (username, action, detail) VALUES (?, ?, ?)", (username, action, detail[:2000]))
