import sqlite3
import os
import json
import csv
import io
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional

DB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DB_PATH = os.path.join(DB_DIR, "tracker.db")

def get_connection() -> sqlite3.Connection:
    os.makedirs(DB_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    os.makedirs(DB_DIR, exist_ok=True)
    with get_connection() as conn:
        cursor = conn.cursor()
        
        # Generation events table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                slot_id INTEGER DEFAULT 0,
                task_id INTEGER DEFAULT 0,
                prompt_tokens INTEGER DEFAULT 0,
                completion_tokens INTEGER DEFAULT 0,
                total_tokens INTEGER DEFAULT 0,
                duration_sec REAL DEFAULT 0.0,
                prompt_speed_tps REAL DEFAULT 0.0,
                completion_speed_tps REAL DEFAULT 0.0,
                model_name TEXT DEFAULT ''
            )
        """)
        
        # Periodic snapshot samples for fine-grained timeline charts
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                prompt_tokens_total INTEGER DEFAULT 0,
                completion_tokens_total INTEGER DEFAULT 0,
                current_tok_per_sec REAL DEFAULT 0.0,
                active_slots INTEGER DEFAULT 0
            )
        """)
        
        # Settings & preferences store
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)
        
        # Set default settings if not already present
        defaults = {
            "llama_url": "http://127.0.0.1:8081",
            "poll_interval_ms": "1000",
            "comparison_model": "Claude 3.5 Sonnet",
            "cost_input_per_m": "3.00",
            "cost_output_per_m": "15.00"
        }
        for k, v in defaults.items():
            cursor.execute("INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)", (k, v))
            
        conn.commit()

# Ensure schema is ready on import
init_db()

def record_generation_event(
    prompt_tokens: int,
    completion_tokens: int,
    duration_sec: float,
    slot_id: int = 0,
    task_id: int = 0,
    prompt_speed_tps: float = 0.0,
    completion_speed_tps: float = 0.0,
    model_name: str = "",
    timestamp: Optional[str] = None
) -> int:
    if timestamp is None:
        timestamp = datetime.now(timezone.utc).isoformat()
    total_tokens = prompt_tokens + completion_tokens
    
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO events (
                timestamp, slot_id, task_id, prompt_tokens, completion_tokens,
                total_tokens, duration_sec, prompt_speed_tps, completion_speed_tps, model_name
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            timestamp, slot_id, task_id, prompt_tokens, completion_tokens,
            total_tokens, duration_sec, prompt_speed_tps, completion_speed_tps, model_name
        ))
        conn.commit()
        return cursor.lastrowid

def record_snapshot(
    prompt_tokens_total: int,
    completion_tokens_total: int,
    current_tok_per_sec: float = 0.0,
    active_slots: int = 0
):
    timestamp = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO snapshots (timestamp, prompt_tokens_total, completion_tokens_total, current_tok_per_sec, active_slots)
            VALUES (?, ?, ?, ?, ?)
        """, (timestamp, prompt_tokens_total, completion_tokens_total, current_tok_per_sec, active_slots))
        conn.commit()

def get_recent_events(limit: int = 50) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM events
            ORDER BY id DESC
            LIMIT ?
        """, (limit,))
        return [dict(row) for row in cursor.fetchall()]

def get_today_stats() -> Dict[str, Any]:
    today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT 
                COUNT(id) as total_requests,
                COALESCE(SUM(prompt_tokens), 0) as prompt_tokens,
                COALESCE(SUM(completion_tokens), 0) as completion_tokens,
                COALESCE(SUM(total_tokens), 0) as total_tokens,
                COALESCE(AVG(completion_speed_tps), 0.0) as avg_speed_tps,
                COALESCE(MAX(completion_speed_tps), 0.0) as peak_speed_tps
            FROM events
            WHERE timestamp LIKE ?
        """, (f"{today_prefix}%",))
        row = cursor.fetchone()
        return dict(row) if row else {
            "total_requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
            "total_tokens": 0, "avg_speed_tps": 0.0, "peak_speed_tps": 0.0
        }

def get_lifetime_stats() -> Dict[str, Any]:
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT 
                COUNT(id) as total_requests,
                COALESCE(SUM(prompt_tokens), 0) as prompt_tokens,
                COALESCE(SUM(completion_tokens), 0) as completion_tokens,
                COALESCE(SUM(total_tokens), 0) as total_tokens,
                COALESCE(AVG(completion_speed_tps), 0.0) as avg_speed_tps,
                COALESCE(MAX(completion_speed_tps), 0.0) as peak_speed_tps
            FROM events
        """)
        row = cursor.fetchone()
        return dict(row) if row else {
            "total_requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
            "total_tokens": 0, "avg_speed_tps": 0.0, "peak_speed_tps": 0.0
        }

def get_hourly_history(hours: int = 24) -> List[Dict[str, Any]]:
    """Returns aggregated token usage per hour for the last N hours."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT 
                strftime('%Y-%m-%d %H:00', timestamp) as hour_bucket,
                COUNT(id) as request_count,
                COALESCE(SUM(prompt_tokens), 0) as prompt_tokens,
                COALESCE(SUM(completion_tokens), 0) as completion_tokens,
                COALESCE(SUM(total_tokens), 0) as total_tokens,
                COALESCE(AVG(completion_speed_tps), 0.0) as avg_speed_tps
            FROM events
            WHERE timestamp >= datetime('now', ?)
            GROUP BY hour_bucket
            ORDER BY hour_bucket ASC
        """, (f"-{hours} hours",))
        return [dict(row) for row in cursor.fetchall()]

def get_daily_history(days: int = 30) -> List[Dict[str, Any]]:
    """Returns aggregated token usage per day for the last N days."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT 
                strftime('%Y-%m-%d', timestamp) as day_bucket,
                COUNT(id) as request_count,
                COALESCE(SUM(prompt_tokens), 0) as prompt_tokens,
                COALESCE(SUM(completion_tokens), 0) as completion_tokens,
                COALESCE(SUM(total_tokens), 0) as total_tokens,
                COALESCE(AVG(completion_speed_tps), 0.0) as avg_speed_tps
            FROM events
            WHERE timestamp >= datetime('now', ?)
            GROUP BY day_bucket
            ORDER BY day_bucket ASC
        """, (f"-{days} days",))
        return [dict(row) for row in cursor.fetchall()]

def get_settings() -> Dict[str, str]:
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT key, value FROM settings")
        return {row["key"]: row["value"] for row in cursor.fetchall()}

def get_setting(key: str, default: str = "") -> str:
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM settings WHERE key = ?", (key,))
        row = cursor.fetchone()
        return row["value"] if row else default

def set_setting(key: str, value: str):
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, str(value)))
        conn.commit()

def export_events_csv() -> str:
    events = get_recent_events(limit=10000)
    output = io.StringIO()
    if events:
        writer = csv.DictWriter(output, fieldnames=list(events[0].keys()))
        writer.writeheader()
        writer.writerows(events)
    else:
        writer = csv.writer(output)
        writer.writerow(["id", "timestamp", "slot_id", "task_id", "prompt_tokens", "completion_tokens", "total_tokens", "duration_sec", "prompt_speed_tps", "completion_speed_tps", "model_name"])
    return output.getvalue()

def clear_all_events():
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM events")
        cursor.execute("DELETE FROM snapshots")
        conn.commit()
