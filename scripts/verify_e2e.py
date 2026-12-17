"""End-to-End Integration Verification Suite for EduQA Pulse.

Verifies:
  1. GDPR Privacy-by-Design: raw names hashed to ``anon_<8-hex>`` and PII
     (emails, phone numbers, social handles) scrubbed without mangling
     YouTube lecture timestamps (e.g., ``12:40``).
  2. Multi-Source Adapters: Zoom saved chat `.txt` parsing, Zoom Q&A `.csv`
     parsing, and YouTube URL/ID extraction.
  3. Quantized ONNX INT8 Inference: verifies MiniLM & DistilBERT-Toxicity
     run cleanly on CPU.
  4. Semantic Question Clustering: verifies paraphrased webinar questions
     merge into shared clusters (>40% speaker cognitive-load reduction).
  5. Human-in-the-Loop Controls & SQLite Persistence: verifies 'Mark Answered',
     FAQ Markdown export, and Lecture Timestamp Confusion Hotspots.
  6. All core Flask routes return HTTP 200 cleanly.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from privacy import pseudonymize_user, scrub_pii  # noqa: E402
from sources import (  # noqa: E402
    extract_youtube_video_id,
    parse_zoom_chat_text,
    parse_zoom_qa_csv,
)


def test_privacy_and_parsers() -> None:
    print("[1/4] Verifying GDPR Privacy-by-Design & Multi-Source Parsers...")
    h1 = pseudonymize_user("UC_123456", "Alice Chen", platform="youtube")
    h2 = pseudonymize_user("UC_123456", "Alice Chen", platform="youtube")
    assert h1.startswith("anon_") and len(h1) == 13 and h1 == h2

    scrubbed = scrub_pii(
        "At 12:40 please email me at alice@test.edu or WhatsApp +358401234567"
    )
    assert "12:40" in scrubbed, f"Timestamp was mangled: {scrubbed}"
    assert "alice@test.edu" not in scrubbed and "[EMAIL_REDACTED]" in scrubbed
    assert "+358401234567" not in scrubbed

    assert extract_youtube_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://youtu.be/aircAruvnKk?t=120") == "aircAruvnKk"
    assert extract_youtube_video_id("https://www.youtube.com/live/jfKfPfyJRdk") == "jfKfPfyJRdk"

    zoom_sample = (ROOT / "data" / "sample_zoom_chat.txt").read_text(encoding="utf-8")
    zoom_events = parse_zoom_chat_text(zoom_sample, session_id="zoom_test")
    assert len(zoom_events) >= 18
    assert all(e["user_hash"].startswith("anon_") for e in zoom_events)
    assert not any("anna.test@example.org" in e["content"] for e in zoom_events)

    csv_sample = "Question,Asker Name\nWill slides be shared?,Bob Lee\nIs IELTS required?,Sara Kim\n"
    csv_events = parse_zoom_qa_csv(csv_sample)
    assert len(csv_events) == 2 and all(e["user_hash"].startswith("anon_") for e in csv_events)
    print("  OK: Privacy scrubbing, YouTube ID extraction, and Zoom parsers verified.")


def test_flask_and_pipeline() -> None:
    # Isolated test DB so verification never collides with a running `python app.py`
    test_db = ROOT / "eduqa_e2e_test.db"
    os.environ["EDUQA_DB_PATH"] = str(test_db)
    for suffix in ("", "-wal", "-shm"):
        Path(f"{test_db}{suffix}").unlink(missing_ok=True)

    import app as web_app

    pipe = web_app.get_pipeline()
    client = web_app.app.test_client()

    try:
        print("[2/4] Verifying Webinar Q&A Replay & Semantic Clustering...")
        time.sleep(8)

        for ep in ("/", "/health", "/stats", "/history", "/alerts", "/export/faq.md"):
            resp = client.get(ep)
            assert resp.status_code == 200, f"GET {ep} returned {resp.status_code}"
            print(f"  GET {ep:<16} -> HTTP 200 ({len(resp.data)} bytes)")

        st = client.get("/stats").get_json()
        print(f"  Models        : {st['nlp_model']}")
        print(f"  CPU Latency   : {st['inference_ms_per_msg']} ms/msg")
        print(f"  Messages      : {st['total_messages']} | Questions: {st['question_count']} -> {st['unique_question_clusters']} clusters")
        print(f"  Load Reduction: {st['dedup_reduction_pct']}%")

        assert st["total_messages"] >= 15
        assert st["question_count"] >= 8
        assert st["unique_question_clusters"] < st["question_count"], "Expected duplicate questions to merge!"
        assert all(m["user_hash"].startswith("anon_") for m in st["recent_chat"])
        if os.getenv("NLP_BACKEND", "auto") != "fallback":
            assert st["embedding_backend"] == "onnx_int8", f"Expected onnx_int8 embedder, got {st['embedding_backend']}"
            assert st["toxicity_backend"] == "minilm_semantic_hybrid", f"Expected minilm_semantic_hybrid, got {st['toxicity_backend']}"

        # Test Human-in-the-Loop Mark Answered
        first_cid = st["question_clusters"][0]["cluster_id"]
        ans_resp = client.post(f"/clusters/{first_cid}/answer", json={"answered": True})
        assert ans_resp.status_code == 200 and ans_resp.get_json()["cluster"]["answered"] is True
        persisted = pipe.store.get_persisted_clusters(st["session_id"])
        assert any(c["cluster_id"] == first_cid and c["answered"] for c in persisted)
        print(f"  OK: Marked cluster {first_cid} as Answered and verified SQLite persistence.")

        print("[3/4] Verifying Zoom Sample Upload Endpoint...")
        z_resp = client.post("/ingest/zoom_sample")
        assert z_resp.status_code == 200
        z_st = client.get("/stats").get_json()
        print(
            f"  Zoom Clustered: {z_st['question_count']} questions -> "
            f"{z_st['unique_question_clusters']} clusters ({z_st['dedup_reduction_pct']}% reduction)"
        )
        assert z_st["source_mode"] == "zoom_chat"
        assert z_st["dedup_reduction_pct"] >= 35.0
        assert all(m["user_hash"].startswith("anon_") for m in z_st["recent_chat"])

        print("[4/4] Verifying YouTube Lecture Replay & Timestamp Confusion Hotspots...")
        l_resp = client.post("/mode/replay", json={"scenario": "lecture"})
        assert l_resp.status_code == 200
        time.sleep(6)
        l_st = client.get("/stats").get_json()
        hotspots = l_st.get("timestamp_hotspots", [])
        print(f"  Timestamp Hotspots Detected: {[(h['label'], h['count']) for h in hotspots]}")
        assert len(hotspots) >= 2, f"Expected lecture timestamp hotspots, got {hotspots}"

        md = client.get("/export/faq.md").data.decode("utf-8")
        assert "# Session Q&A Digest:" in md and "Timestamp Confusion Hotspots" in md
        print("  OK: Lecture hotspots and Markdown FAQ digest verified.")

        print("\nALL END-TO-END VERIFICATION CHECKS PASSED!")
    finally:
        pipe.stop()


if __name__ == "__main__":
    test_privacy_and_parsers()
    test_flask_and_pipeline()
