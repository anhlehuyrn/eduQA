"""Thread-safe Real-Time & Batch Pipeline Orchestrator for EduQA Pulse.

Keeps quantized ONNX models warm in RAM across instant mode switches:
  - Offline Replay: Webinar Q&A (Zoom/YouTube Live simulation)
  - Offline Replay: YouTube Lecture Comments (with Timestamp Confusion Hotspots)
  - Live YouTube Video Comments (paste URL -> instant batch analysis & clustering)
  - Live YouTube Live Chat (real-time streaming)
  - Zoom Saved Chat Upload / Paste or Live File Watcher (`meeting_saved_chat.txt`)

Optionally publishes/consumes events through Apache Kafka when ``KAFKA_BROKER``
is configured and reachable, otherwise uses a zero-latency thread-safe
``queue.Queue`` for lightweight laptop execution.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import socket
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from nlp_engine import EduQANLPEngine, EducationalSessionMonitor, OnlineQuestionClusterer
from sources import (
    fetch_youtube_video_comments,
    parse_zoom_chat_text,
    parse_zoom_qa_csv,
    stream_offline_replay,
    stream_youtube_live_chat,
    watch_zoom_chat_file,
)
from storage import EduQAStore

logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent


def _is_kafka_reachable(broker_str: str, timeout: float = 0.5) -> bool:
    if not broker_str:
        return False
    for entry in [s.strip() for s in broker_str.split(",") if s.strip()]:
        host, _, port_str = entry.partition(":")
        port = int(port_str) if port_str.isdigit() else 9092
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            continue
    return False


class EduQAPipeline:
    """In-process streaming & batch analytics engine with SQLite persistence."""

    def __init__(self, db_path: Optional[str] = None, nlp_backend: str = "auto") -> None:
        self.store = EduQAStore(db_path or str(BASE_DIR / "eduqa_pulse.db"))
        self.engine = EduQANLPEngine(backend=nlp_backend)
        self.clusterer = OnlineQuestionClusterer(similarity_threshold=0.44)
        self.monitor = EducationalSessionMonitor()

        self._queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=10000)
        self._state_lock = threading.Lock()
        self._recent_chat: Deque[Dict[str, Any]] = deque(maxlen=80)

        self._ingestion_stop = threading.Event()
        self._ingestion_thread: Optional[threading.Thread] = None
        self._worker_stop = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        self._kafka_broker = os.getenv("KAFKA_BROKER", "").strip()
        self._kafka_topic = os.getenv("KAFKA_TOPIC", "eduqa_stream")
        self._kafka_producer = None
        self._transport_mode = "local_queue"
        self._init_optional_kafka()

        self._session_id = "replay_webinar"
        self._session_title = "International Scholarship & Open AI Webinar (Demo Replay)"
        self._source_mode = "replay_webinar"
        self._status_message = "Ready"
        self._last_latency_ms = 0.0
        self._last_snapshot_ts = 0.0
        self._cached_payload: Dict[str, Any] = self._build_payload()

    def _init_optional_kafka(self) -> None:
        if not self._kafka_broker or not _is_kafka_reachable(self._kafka_broker):
            return
        try:
            from kafka import KafkaProducer

            self._kafka_producer = KafkaProducer(
                bootstrap_servers=[s.strip() for s in self._kafka_broker.split(",") if s.strip()],
                value_serializer=lambda x: json.dumps(x, ensure_ascii=False).encode("utf-8"),
                request_timeout_ms=2500,
                max_block_ms=2500,
            )
            self._transport_mode = "kafka+local"
            logger.info(f"Connected optional Kafka mirror at {self._kafka_broker}")
        except Exception as exc:
            logger.info(f"Optional Kafka unavailable ({exc}); using local queue.")

    def start(self, initial_mode: str = "replay_webinar") -> None:
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._worker_stop.clear()
            self._worker_thread = threading.Thread(
                target=self._process_loop, name="eduqa-worker", daemon=True
            )
            self._worker_thread.start()

        if initial_mode == "replay_lecture":
            self.start_replay_lecture()
        else:
            self.start_replay_webinar()

    def stop(self) -> None:
        self._stop_ingestion()
        self._worker_stop.set()
        if self._kafka_producer is not None:
            try:
                self._kafka_producer.flush(timeout=1)
                self._kafka_producer.close()
            except Exception:
                pass

    def _stop_ingestion(self) -> None:
        self._ingestion_stop.set()
        if self._ingestion_thread is not None and self._ingestion_thread.is_alive():
            self._ingestion_thread.join(timeout=2.5)
        self._ingestion_thread = None
        # Drain leftover events from previous source cleanly
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _reset_session(self, session_id: str, title: str, source_mode: str, status: str) -> None:
        self._stop_ingestion()
        with self._state_lock:
            self._session_id = session_id
            self._session_title = title
            self._source_mode = source_mode
            self._status_message = status
            self._last_snapshot_ts = 0.0
            self.clusterer.reset()
            self.monitor.reset()
            self._recent_chat.clear()
            self._cached_payload = self._build_payload()

    def enqueue_event(self, event: Dict[str, Any]) -> None:
        if self._kafka_producer is not None:
            try:
                self._kafka_producer.send(self._kafka_topic, value=event)
            except Exception:
                pass
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            pass

    # --- Source Switchers ---

    def start_replay_webinar(self) -> None:
        self._reset_session(
            session_id="replay_webinar",
            title="Live Webinar Q&A Demo (Zoom / YouTube Live Replay)",
            source_mode="replay_webinar",
            status="Streaming anonymized webinar Q&A replay...",
        )
        self._ingestion_stop.clear()
        self._ingestion_thread = threading.Thread(
            target=stream_offline_replay,
            kwargs={
                "replay_path": BASE_DIR / "data" / "replay_webinar.jsonl",
                "session_id": "replay_webinar",
                "source_label": "replay_webinar",
                "emit_cb": self.enqueue_event,
                "stop_event": self._ingestion_stop,
                "loop": False,
            },
            daemon=True,
        )
        self._ingestion_thread.start()

    def start_replay_lecture(self) -> None:
        self._reset_session(
            session_id="replay_lecture",
            title="YouTube Lecture Comments Demo: Intro to Backpropagation & Transformers",
            source_mode="replay_lecture",
            status="Analyzing anonymized YouTube lecture comments with timestamps...",
        )
        self._ingestion_stop.clear()
        self._ingestion_thread = threading.Thread(
            target=stream_offline_replay,
            kwargs={
                "replay_path": BASE_DIR / "data" / "replay_lecture.jsonl",
                "session_id": "replay_lecture",
                "source_label": "replay_lecture",
                "emit_cb": self.enqueue_event,
                "stop_event": self._ingestion_stop,
                "loop": False,
            },
            daemon=True,
        )
        self._ingestion_thread.start()

    def analyze_youtube_comments(self, url_or_id: str, max_comments: int = 180) -> Dict[str, Any]:
        video_id, title, events = fetch_youtube_video_comments(
            url_or_id=url_or_id, max_comments=max_comments
        )
        session_id = f"yt_video_{video_id}"
        self._reset_session(
            session_id=session_id,
            title=f"YouTube Comments: {title}",
            source_mode="youtube_comments",
            status=f"Fetched {len(events)} anonymized comments from YouTube ({video_id}).",
        )
        self._ingest_batch_immediately(events)
        return {"video_id": video_id, "title": title, "ingested": len(events)}

    def start_youtube_live(self, url_or_id: str) -> None:
        self._reset_session(
            session_id=f"yt_live_{url_or_id[-11:]}",
            title=f"YouTube Live Chat ({url_or_id})",
            source_mode="youtube_live",
            status="Connecting to YouTube Live Chat...",
        )
        self._ingestion_stop.clear()

        def set_status(msg: str) -> None:
            with self._state_lock:
                self._status_message = msg
                self._cached_payload["status_message"] = msg

        self._ingestion_thread = threading.Thread(
            target=stream_youtube_live_chat,
            kwargs={
                "url_or_id": url_or_id,
                "emit_cb": self.enqueue_event,
                "stop_event": self._ingestion_stop,
                "status_cb": set_status,
            },
            daemon=True,
        )
        self._ingestion_thread.start()

    def ingest_zoom_upload(self, raw_text: str, filename: str = "zoom_chat.txt") -> Dict[str, Any]:
        session_id = f"zoom_{Path(filename).stem[:24]}"
        if filename.lower().endswith(".csv"):
            events = parse_zoom_qa_csv(raw_text, session_id=session_id)
        else:
            events = parse_zoom_chat_text(raw_text, session_id=session_id)

        if not events:
            raise ValueError("No valid chat or Q&A messages found in the uploaded Zoom text.")

        self._reset_session(
            session_id=session_id,
            title=f"Zoom Session Analysis ({filename})",
            source_mode="zoom_chat",
            status=f"Analyzed {len(events)} anonymized Zoom messages from {filename}.",
        )
        self._ingest_batch_immediately(events)
        return {"session_id": session_id, "ingested": len(events)}

    def start_zoom_file_watch(self, file_path_str: str) -> Dict[str, Any]:
        path = Path(file_path_str).expanduser().resolve()
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Zoom chat file not found: {path}")

        session_id = f"zoom_watch_{path.stem[:20]}"
        self._reset_session(
            session_id=session_id,
            title=f"Live Zoom Chat Watcher ({path.name})",
            source_mode="zoom_chat",
            status=f"Watching {path.name} for newly saved Zoom chat messages...",
        )
        self._ingestion_stop.clear()
        self._ingestion_thread = threading.Thread(
            target=watch_zoom_chat_file,
            kwargs={
                "file_path": path,
                "session_id": session_id,
                "emit_cb": self.enqueue_event,
                "stop_event": self._ingestion_stop,
            },
            daemon=True,
        )
        self._ingestion_thread.start()
        return {"session_id": session_id, "watching": str(path)}

    # --- Batch & Streaming Core ---

    def _ingest_batch_immediately(self, events: List[Dict[str, Any]]) -> None:
        """Process uploaded/fetched batch immediately in 32-message micro-batches."""
        for i in range(0, len(events), 32):
            self._process_micro_batch(events[i : i + 32], force_snapshot=(i + 32 >= len(events)))

    def _process_loop(self) -> None:
        while not self._worker_stop.is_set():
            time.sleep(0.45)
            batch: List[Dict[str, Any]] = []
            while len(batch) < 48:
                try:
                    batch.append(self._queue.get_nowait())
                except queue.Empty:
                    break

            if batch:
                self._process_micro_batch(batch, force_snapshot=False)

    def _process_micro_batch(self, batch: List[Dict[str, Any]], force_snapshot: bool = False) -> None:
        if not batch:
            return
        t0 = time.perf_counter()
        texts = [str(ev.get("content", "")) for ev in batch]
        analyses = self.engine.analyze_batch(texts)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_msg = round(elapsed_ms / max(len(batch), 1), 2)
        now_ts = time.time()

        with self._state_lock:
            self._last_latency_ms = ms_per_msg
            for ev, analysis in zip(batch, analyses):
                user_hash = str(ev.get("user_hash", "anon_guest"))
                content = str(ev.get("content", ""))
                likes = int(ev.get("likes", 0))
                ts_ms = int(ev.get("timestamp", int(now_ts * 1000)))

                cluster_id = None
                if analysis.intent in ("Question", "Confusion") and analysis.embedding is not None:
                    cluster, _ = self.clusterer.add_question(
                        text=content,
                        embedding=analysis.embedding,
                        user_hash=user_hash,
                        is_confusion=analysis.is_confusion,
                        video_timestamps=analysis.video_timestamps,
                        likes=likes,
                        now=now_ts,
                    )
                    cluster_id = cluster.cluster_id

                self.monitor.record_event(
                    user_hash=user_hash,
                    analysis=analysis,
                    raw_text=content,
                    now=now_ts,
                )

                self._recent_chat.append(
                    {
                        "user_hash": user_hash,
                        "content": content,
                        "timestamp": ts_ms,
                        "intent": analysis.intent,
                        "sentiment": analysis.sentiment,
                        "is_toxic": analysis.is_toxic,
                        "is_spam": analysis.is_spam,
                        "toxicity_score": analysis.toxicity_score,
                        "cluster_id": cluster_id,
                        "video_timestamps": [lbl for lbl, _ in analysis.video_timestamps],
                        "likes": likes,
                    }
                )

            metrics, new_alerts = self.monitor.compute_metrics(self.clusterer, now=now_ts)
            session_id = self._session_id
            source_mode = self._source_mode

            for a in new_alerts:
                self.store.record_alert(
                    session_id=session_id,
                    severity=str(a["severity"]),
                    alert_type=str(a["alert_type"]),
                    message=str(a["message"]),
                    metric_value=float(a["metric_value"]),
                )

            if force_snapshot or (now_ts - self._last_snapshot_ts >= 3.0):
                self.store.record_snapshot(
                    session_id=session_id,
                    source_type=source_mode,
                    total_messages=int(metrics["total_messages"]),
                    question_count=int(metrics["question_count"]),
                    unique_clusters=int(metrics["unique_question_clusters"]),
                    answered_clusters=int(metrics["answered_clusters"]),
                    toxicity_ratio=float(metrics["toxicity_ratio"]),
                    spam_ratio=float(metrics["spam_ratio"]),
                    health_score=float(metrics["health_score"]),
                )
                self.store.upsert_clusters(session_id, metrics["question_clusters"])
                self._last_snapshot_ts = now_ts

            self._cached_payload = self._build_payload(metrics)

    def _build_payload(self, metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        m = metrics or self.monitor.compute_metrics(self.clusterer)[0]
        return {
            **m,
            "session_id": self._session_id,
            "session_title": self._session_title,
            "source_mode": self._source_mode,
            "status_message": self._status_message,
            "transport": self._transport_mode,
            "embedding_backend": self.engine.embedder.backend_name,
            "toxicity_backend": self.engine.safety_backend,
            "nlp_model": self.engine.backend_summary,
            "inference_ms_per_msg": self._last_latency_ms,
            "privacy_mode": "GDPR Pseudonymized (HMAC-SHA256)",
            "recent_chat": list(self._recent_chat),
            "updated_at": datetime.now().strftime("%H:%M:%S"),
        }

    # --- Public Query & Human-in-the-Loop Controls ---

    def get_stats(self) -> Dict[str, Any]:
        with self._state_lock:
            return dict(self._cached_payload)

    def set_cluster_answered(self, cluster_id: str, answered: bool) -> Optional[Dict[str, Any]]:
        with self._state_lock:
            updated = self.clusterer.set_answered(cluster_id, answered)
            if updated is None:
                return None
            self.store.set_cluster_answered(self._session_id, cluster_id, answered)
            metrics, _ = self.monitor.compute_metrics(self.clusterer)
            self._cached_payload = self._build_payload(metrics)
            return updated

    def export_faq_markdown(self) -> str:
        """Export anonymized Top FAQ Summary in Markdown for post-webinar sharing."""
        st = self.get_stats()
        lines = [
            f"# Session Q&A Digest: {st['session_title']}",
            "",
            f"- **Source:** `{st['source_mode']}` | **Privacy:** `{st['privacy_mode']}`",
            f"- **Messages Analyzed:** {st['total_messages']} | **Learner Questions:** {st['question_count']} → **{st['unique_question_clusters']} Unique Themes ({st['dedup_reduction_pct']}% reduction)**",
            "",
            "## Top Clustered Learner Questions",
            "",
        ]
        for idx, c in enumerate(st.get("question_clusters", []), start=1):
            status = "[Answered]" if c["answered"] else "[Open]"
            ts_str = f" (Video timestamps: {', '.join(c['video_timestamps'])})" if c["video_timestamps"] else ""
            lines.append(
                f"{idx}. **{status}** {c['representative_question']} — *Asked {c['ask_count']}x by {c['unique_askers']} attendees*{ts_str}"
            )
            if len(c.get("sample_questions", [])) > 1:
                for sq in c["sample_questions"][1:4]:
                    lines.append(f"   - Variant ({sq['user_hash']}): _{sq['text']}_")
        if st.get("timestamp_hotspots"):
            lines.extend(["", "## Lecture Timestamp Confusion Hotspots", ""])
            for h in st["timestamp_hotspots"]:
                lines.append(
                    f"- **{h['label']}**: {h['count']} question(s) (exact: {', '.join(h['exact_timestamps'])})"
                )
        return "\n".join(lines) + "\n"
