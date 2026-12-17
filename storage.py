"""ACID SQLite WAL persistence layer for EduQA Pulse.

Stores only pseudonymized session telemetry, Human-in-the-Loop alerts, and
deduplicated FAQ clusters (including speaker 'answered' state) so sessions
can be exported after a webinar or lecture and restored cleanly on restart.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = os.getenv("EDUQA_DB_PATH", "eduqa_pulse.db")


class EduQAStore:
    """Lightweight SQLite store with WAL mode for concurrent reads and writes."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS metrics_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_iso TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    total_messages INTEGER NOT NULL,
                    question_count INTEGER NOT NULL,
                    unique_clusters INTEGER NOT NULL,
                    answered_clusters INTEGER NOT NULL,
                    toxicity_ratio REAL NOT NULL,
                    spam_ratio REAL NOT NULL,
                    health_score REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_metrics_session_ts
                    ON metrics_history(session_id, id DESC);

                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_iso TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    alert_type TEXT NOT NULL,
                    message TEXT NOT NULL,
                    metric_value REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_alerts_session_ts
                    ON alerts(session_id, id DESC);

                CREATE TABLE IF NOT EXISTS faq_clusters (
                    session_id TEXT NOT NULL,
                    cluster_id TEXT NOT NULL,
                    representative_question TEXT NOT NULL,
                    ask_count INTEGER NOT NULL,
                    unique_askers INTEGER NOT NULL,
                    answered INTEGER NOT NULL DEFAULT 0,
                    timestamps_json TEXT NOT NULL,
                    sample_questions_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, cluster_id)
                );
                """
            )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    def record_snapshot(
        self,
        *,
        session_id: str,
        source_type: str,
        total_messages: int,
        question_count: int,
        unique_clusters: int,
        answered_clusters: int,
        toxicity_ratio: float,
        spam_ratio: float,
        health_score: float,
        ts_iso: Optional[str] = None,
    ) -> None:
        ts = ts_iso or self._now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO metrics_history (
                    ts_iso, session_id, source_type, total_messages, question_count,
                    unique_clusters, answered_clusters, toxicity_ratio, spam_ratio, health_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    session_id,
                    source_type,
                    int(total_messages),
                    int(question_count),
                    int(unique_clusters),
                    int(answered_clusters),
                    round(float(toxicity_ratio), 4),
                    round(float(spam_ratio), 4),
                    round(float(health_score), 1),
                ),
            )

    def record_alert(
        self,
        *,
        session_id: str,
        severity: str,
        alert_type: str,
        message: str,
        metric_value: float,
        ts_iso: Optional[str] = None,
    ) -> None:
        ts = ts_iso or self._now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO alerts (ts_iso, session_id, severity, alert_type, message, metric_value)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ts, session_id, severity, alert_type, message, round(float(metric_value), 3)),
            )

    def upsert_clusters(self, session_id: str, clusters: List[Dict[str, Any]]) -> None:
        if not clusters:
            return
        now = self._now_iso()
        with self._connect() as conn:
            for c in clusters:
                conn.execute(
                    """
                    INSERT INTO faq_clusters (
                        session_id, cluster_id, representative_question, ask_count,
                        unique_askers, answered, timestamps_json, sample_questions_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id, cluster_id) DO UPDATE SET
                        representative_question = excluded.representative_question,
                        ask_count = excluded.ask_count,
                        unique_askers = excluded.unique_askers,
                        answered = excluded.answered,
                        timestamps_json = excluded.timestamps_json,
                        sample_questions_json = excluded.sample_questions_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        session_id,
                        str(c["cluster_id"]),
                        str(c["representative_question"]),
                        int(c["ask_count"]),
                        int(c["unique_askers"]),
                        1 if c.get("answered") else 0,
                        json.dumps(c.get("video_timestamps", []), ensure_ascii=False),
                        json.dumps(c.get("sample_questions", [])[:6], ensure_ascii=False),
                        now,
                    ),
                )

    def set_cluster_answered(self, session_id: str, cluster_id: str, answered: bool) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE faq_clusters
                SET answered = ?, updated_at = ?
                WHERE session_id = ? AND cluster_id = ?
                """,
                (1 if answered else 0, self._now_iso(), session_id, cluster_id),
            )

    def get_history(self, session_id: Optional[str] = None, limit: int = 120) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if session_id:
                rows = conn.execute(
                    """
                    SELECT ts_iso, session_id, source_type, total_messages, question_count,
                           unique_clusters, answered_clusters, toxicity_ratio, spam_ratio, health_score
                    FROM metrics_history
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT ts_iso, session_id, source_type, total_messages, question_count,
                           unique_clusters, answered_clusters, toxicity_ratio, spam_ratio, health_score
                    FROM metrics_history
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def get_recent_alerts(self, session_id: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if session_id:
                rows = conn.execute(
                    """
                    SELECT ts_iso, session_id, severity, alert_type, message, metric_value
                    FROM alerts
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT ts_iso, session_id, severity, alert_type, message, metric_value
                    FROM alerts
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_persisted_clusters(self, session_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT cluster_id, representative_question, ask_count, unique_askers,
                       answered, timestamps_json, sample_questions_json, updated_at
                FROM faq_clusters
                WHERE session_id = ?
                ORDER BY answered ASC, ask_count DESC
                """,
                (session_id,),
            ).fetchall()
        out = []
        for r in rows:
            out.append(
                {
                    "cluster_id": r["cluster_id"],
                    "representative_question": r["representative_question"],
                    "ask_count": r["ask_count"],
                    "unique_askers": r["unique_askers"],
                    "answered": bool(r["answered"]),
                    "video_timestamps": json.loads(r["timestamps_json"]),
                    "sample_questions": json.loads(r["sample_questions_json"]),
                    "updated_at": r["updated_at"],
                }
            )
        return out
