"""Flask Web Server & API for EduQA Pulse.

Routes:
  - ``GET  /``                         : Educator & Webinar Speaker Dashboard
  - ``GET  /health``                   : Liveness check
  - ``GET  /stats``                    : Live metrics, ranked FAQ clusters, hotspots, chat stream
  - ``GET  /history``                  : SQLite historical telemetry snapshots
  - ``GET  /alerts``                   : Human-in-the-Loop speaker & safety alerts
  - ``POST /mode/replay``              : Switch between Webinar Q&A & YouTube Lecture demos
  - ``POST /ingest/youtube_comments``  : Fetch & cluster comments from any YouTube lecture URL
  - ``POST /ingest/youtube_live``      : Stream live chat from an active YouTube livestream
  - ``POST /ingest/zoom_upload``       : Upload or paste Zoom saved chat (.txt) or Q&A (.csv)
  - ``POST /ingest/zoom_sample``       : Load built-in realistic Zoom webinar chat sample
  - ``POST /ingest/zoom_watch``        : Watch a local Zoom `meeting_saved_chat.txt` live
  - ``POST /clusters/<id>/answer``     : Toggle Human-in-the-Loop 'Answered' status on an FAQ
  - ``GET  /export/faq.md``            : Download anonymized post-session FAQ digest (Markdown)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request

from pipeline import EduQAPipeline

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [EDUQA] %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))

_PIPELINE: Optional[EduQAPipeline] = None


def get_pipeline() -> EduQAPipeline:
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = EduQAPipeline(
            db_path=os.getenv("EDUQA_DB_PATH", str(BASE_DIR / "eduqa_pulse.db")),
            nlp_backend=os.getenv("NLP_BACKEND", "auto"),
        )
        _PIPELINE.start(initial_mode=os.getenv("INITIAL_MODE", "replay_webinar"))
    return _PIPELINE


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    pipe = get_pipeline()
    st = pipe.get_stats()
    return jsonify(
        {
            "status": "ok",
            "session_id": st["session_id"],
            "source_mode": st["source_mode"],
            "embedding_backend": st["embedding_backend"],
            "toxicity_backend": st["toxicity_backend"],
        }
    )


@app.route("/stats")
def stats():
    return jsonify(get_pipeline().get_stats())


@app.route("/history")
def history():
    pipe = get_pipeline()
    session_id = request.args.get("session_id") or pipe.get_stats()["session_id"]
    limit = min(int(request.args.get("limit", 90)), 300)
    return jsonify({"session_id": session_id, "points": pipe.store.get_history(session_id, limit)})


@app.route("/alerts")
def alerts():
    pipe = get_pipeline()
    session_id = request.args.get("session_id") or pipe.get_stats()["session_id"]
    return jsonify(
        {"session_id": session_id, "alerts": pipe.store.get_recent_alerts(session_id, limit=25)}
    )


@app.route("/mode/replay", methods=["POST"])
def switch_replay():
    data = request.get_json(silent=True) or {}
    scenario = str(data.get("scenario", "webinar")).strip().lower()
    pipe = get_pipeline()
    if scenario == "lecture":
        pipe.start_replay_lecture()
        return jsonify({"status": "success", "message": "Switched to YouTube Lecture Comments Demo."})
    pipe.start_replay_webinar()
    return jsonify({"status": "success", "message": "Switched to Webinar Q&A Replay Demo."})


@app.route("/ingest/youtube_comments", methods=["POST"])
def ingest_youtube_comments():
    data = request.get_json(silent=True) or {}
    url_or_id = str(data.get("url", "")).strip()
    max_comments = min(max(int(data.get("max_comments", 180)), 10), 400)
    if not url_or_id:
        return jsonify({"status": "error", "message": "Please enter a YouTube video URL or ID."}), 400
    try:
        res = get_pipeline().analyze_youtube_comments(url_or_id, max_comments=max_comments)
        return jsonify(
            {
                "status": "success",
                "message": f"Analyzed {res['ingested']} anonymized comments from {res['title']}.",
                **res,
            }
        )
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/ingest/youtube_live", methods=["POST"])
def ingest_youtube_live():
    data = request.get_json(silent=True) or {}
    url_or_id = str(data.get("url", "")).strip()
    if not url_or_id:
        return jsonify({"status": "error", "message": "Please enter a YouTube livestream URL or ID."}), 400
    try:
        get_pipeline().start_youtube_live(url_or_id)
        return jsonify({"status": "success", "message": "Connecting to YouTube Live Chat..."})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/ingest/zoom_upload", methods=["POST"])
def ingest_zoom_upload():
    pipe = get_pipeline()
    try:
        if "file" in request.files and request.files["file"].filename:
            f = request.files["file"]
            raw = f.read().decode("utf-8", errors="ignore")
            res = pipe.ingest_zoom_upload(raw, filename=f.filename)
        else:
            data = request.get_json(silent=True) or {}
            raw = str(data.get("text", "")).strip()
            filename = str(data.get("filename", "pasted_zoom_chat.txt"))
            if not raw:
                return jsonify({"status": "error", "message": "Empty Zoom chat payload."}), 400
            res = pipe.ingest_zoom_upload(raw, filename=filename)
        return jsonify(
            {
                "status": "success",
                "message": f"Anonymized & clustered {res['ingested']} Zoom messages.",
                **res,
            }
        )
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/ingest/zoom_sample", methods=["POST"])
def ingest_zoom_sample():
    sample_path = BASE_DIR / "data" / "sample_zoom_chat.txt"
    if not sample_path.exists():
        return jsonify({"status": "error", "message": "Sample Zoom chat file missing."}), 404
    raw = sample_path.read_text(encoding="utf-8")
    res = get_pipeline().ingest_zoom_upload(raw, filename="sample_zoom_chat.txt")
    return jsonify(
        {
            "status": "success",
            "message": f"Loaded built-in Zoom webinar chat sample ({res['ingested']} messages).",
            **res,
        }
    )


@app.route("/ingest/zoom_watch", methods=["POST"])
def ingest_zoom_watch():
    data = request.get_json(silent=True) or {}
    path_str = str(data.get("path", "")).strip()
    if not path_str:
        return jsonify({"status": "error", "message": "Please provide path to meeting_saved_chat.txt"}), 400
    try:
        res = get_pipeline().start_zoom_file_watch(path_str)
        return jsonify({"status": "success", "message": f"Watching {res['watching']}", **res})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/clusters/<cluster_id>/answer", methods=["POST"])
def toggle_cluster_answer(cluster_id: str):
    data = request.get_json(silent=True) or {}
    answered = bool(data.get("answered", True))
    updated = get_pipeline().set_cluster_answered(cluster_id, answered)
    if updated is None:
        return jsonify({"status": "error", "message": f"Cluster {cluster_id} not found."}), 404
    return jsonify({"status": "success", "cluster": updated})


@app.route("/export/faq.md")
def export_faq():
    md = get_pipeline().export_faq_markdown()
    return Response(
        md,
        mimetype="text/markdown; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=session_faq_digest.md"},
    )


if __name__ == "__main__":
    pipe = get_pipeline()
    try:
        port = int(os.getenv("PORT", "8080"))
        app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)
    finally:
        pipe.stop()
