import csv
import io
import sqlite3
from datetime import datetime
from pathlib import Path

DB = Path(__file__).resolve().parents[1] / "data" / "restaurant.db"


def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with connect() as c:
        c.execute(
            """CREATE TABLE IF NOT EXISTS sessions(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                table_id TEXT,
                started_at TEXT,
                ended_at TEXT,
                duration_seconds INTEGER
            )"""
        )
    close_open_sessions()


def _duration_from(started_iso, ended_dt):
    try:
        return max(0, int((ended_dt - datetime.fromisoformat(started_iso)).total_seconds()))
    except Exception:
        return 0


def start(table_id):
    now = datetime.now().isoformat(timespec="seconds")
    with connect() as c:
        cur = c.execute(
            "INSERT INTO sessions(table_id, started_at) VALUES(?, ?)",
            (table_id, now),
        )
        return cur.lastrowid, now


def finish(session_id, started):
    ended_dt = datetime.now()
    seconds = _duration_from(started, ended_dt)
    with connect() as c:
        c.execute(
            "UPDATE sessions SET ended_at=?, duration_seconds=? WHERE id=? AND ended_at IS NULL",
            (ended_dt.isoformat(timespec="seconds"), seconds, session_id),
        )


def close_open_sessions():
    ended_dt = datetime.now()
    ended_iso = ended_dt.isoformat(timespec="seconds")
    with connect() as c:
        rows = c.execute(
            "SELECT id, started_at FROM sessions WHERE ended_at IS NULL"
        ).fetchall()
        for row in rows:
            seconds = _duration_from(row["started_at"], ended_dt)
            c.execute(
                "UPDATE sessions SET ended_at=?, duration_seconds=? WHERE id=?",
                (ended_iso, seconds, row["id"]),
            )
        return len(rows)


def history(limit=100):
    with connect() as c:
        rows = c.execute(
            """SELECT id, table_id, started_at, ended_at, duration_seconds
               FROM sessions ORDER BY id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(x) for x in rows]


def daily():
    day = datetime.now().date().isoformat()
    with connect() as c:
        r = c.execute(
            """SELECT COUNT(*) visits,
                      COALESCE(AVG(duration_seconds), 0) avg_duration,
                      COALESCE(SUM(duration_seconds), 0) total_duration
               FROM sessions
               WHERE date(started_at)=? AND ended_at IS NOT NULL""",
            (day,),
        ).fetchone()
        return dict(r)


def table_summary():
    with connect() as c:
        rows = c.execute(
            """SELECT table_id,
                      COUNT(*) visits,
                      COALESCE(AVG(duration_seconds), 0) avg_duration,
                      COALESCE(SUM(duration_seconds), 0) total_duration
               FROM sessions
               WHERE ended_at IS NOT NULL
               GROUP BY table_id
               ORDER BY total_duration DESC"""
        ).fetchall()
        return [dict(x) for x in rows]


def clear_history():
    with connect() as c:
        cur = c.execute("DELETE FROM sessions")
        return cur.rowcount


def export_csv():
    with connect() as c:
        rows = c.execute(
            """SELECT id, table_id, started_at, ended_at, duration_seconds
               FROM sessions ORDER BY id DESC"""
        ).fetchall()
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=";")
    writer.writerow(["id", "table_id", "started_at", "ended_at", "duration_seconds"])
    for row in rows:
        writer.writerow(
            [
                row["id"],
                row["table_id"],
                row["started_at"],
                row["ended_at"] or "",
                row["duration_seconds"] if row["duration_seconds"] is not None else "",
            ]
        )
    return buf.getvalue()
