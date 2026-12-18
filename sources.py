"""Multi-source educational & webinar ingestion adapters.

Unifies four real-world educational sources into a single privacy-preserving
event schema before any downstream NLP or persistence runs:

    {
        "session_id": str,
        "source": "replay_webinar" | "replay_lecture" | "youtube_comments"
                  | "youtube_live" | "zoom_chat",
        "user_hash": "anon_<8-hex>",
        "content": str,       # PII-scrubbed message text
        "timestamp": int,     # Unix epoch milliseconds
        "likes": int,         # Optional engagement count (e.g., YouTube comment likes)
    }

Adapters supported:
  1. Offline Replay (Webinar Q&A & YouTube Lecture Comments) - zero external keys
  2. Zoom Saved Chat (`.txt` file parser & live file-watcher) + Zoom Q&A `.csv`
  3. YouTube Video Comments (Official YouTube Data API v3, or optional zero-key fallback)
  4. YouTube Live Chat (Official YouTube Data API v3, or optional `pytchat` fallback)
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import requests

from privacy import pseudonymize_user, scrub_pii

logger = logging.getLogger(__name__)

# Matches standard YouTube URLs (watch, live, shorts, embed, youtu.be) or raw 11-char IDs
_YT_ID_RE = re.compile(
    r"(?:(?:[?&]v=|youtu\.be/|youtube\.com/live/|youtube\.com/embed/|youtube\.com/shorts/)([A-Za-z0-9_-]{11})|^([A-Za-z0-9_-]{11})$)"
)

# Zoom saved chat patterns:
# Format A (single-line): 14:05:12 From Alice Chen to Everyone: Will the slides be shared?
# Format B (multi-line):  14:05:12 From Alice Chen to Everyone:\n\tWill the slides be shared?
# Format C (dated):       2026-10-15 14:05:12 From Alice Chen to Hosts and panelists : ...
_ZOOM_HEADER_RE = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}\s+)?(\d{2}:\d{2}:\d{2})\s+From\s+(.+?)\s+to\s+(.+?)\s*:\s*(.*)$",
    re.IGNORECASE,
)


def extract_youtube_video_id(url_or_id: str) -> Optional[str]:
    """Extract canonical 11-character YouTube video ID from a URL or bare ID."""
    text = (url_or_id or "").strip()
    m = _YT_ID_RE.search(text)
    if not m:
        return None
    return m.group(1) or m.group(2)


def make_standardized_event(
    *,
    session_id: str,
    source: str,
    raw_user_id: Any,
    raw_display_name: str,
    raw_content: str,
    timestamp_ms: Optional[int] = None,
    likes: int = 0,
) -> Optional[Dict[str, Any]]:
    """Apply Privacy-by-Design at ingestion boundary and return canonical event."""
    cleaned = scrub_pii((raw_content or "").strip())
    if not cleaned:
        return None
    return {
        "session_id": session_id,
        "source": source,
        "user_hash": pseudonymize_user(raw_user_id, raw_display_name, platform=source),
        "content": cleaned,
        "timestamp": int(timestamp_ms if timestamp_ms is not None else time.time() * 1000),
        "likes": max(0, int(likes or 0)),
    }


# ---------------------------------------------------------------------------
# 1. Zoom Saved Chat (.txt) & Webinar Q&A (.csv) Parsers + Live File Watcher
# ---------------------------------------------------------------------------


def parse_zoom_chat_text(raw_text: str, session_id: str = "zoom_session") -> List[Dict[str, Any]]:
    """Parse standard Zoom `meeting_saved_chat.txt` (single-line or multi-line)."""
    events: List[Dict[str, Any]] = []
    base_ts = int(time.time() * 1000)

    current_sender: Optional[str] = None
    current_lines: List[str] = []

    def flush() -> None:
        nonlocal current_sender, current_lines
        if current_sender is None:
            return
        body = " ".join(line.strip() for line in current_lines if line.strip()).strip()
        if body:
            ev = make_standardized_event(
                session_id=session_id,
                source="zoom_chat",
                raw_user_id=None,
                raw_display_name=current_sender,
                raw_content=body,
                timestamp_ms=base_ts + len(events) * 1000,
            )
            if ev:
                events.append(ev)
        current_sender = None
        current_lines = []

    for line in (raw_text or "").splitlines():
        m = _ZOOM_HEADER_RE.match(line.strip())
        if m:
            flush()
            _, sender, _recipient, inline_msg = m.groups()
            current_sender = sender.strip()
            current_lines = [inline_msg.strip()] if inline_msg.strip() else []
        else:
            stripped = line.strip()
            if stripped and current_sender is not None:
                # Filter Zoom reaction metadata lines if present
                if not stripped.startswith("Reacted to "):
                    current_lines.append(stripped)
            elif stripped and current_sender is None:
                # Fallback for plain-line chat paste ("Alice: Question?" or raw lines)
                if ":" in stripped and len(stripped.split(":", 1)[0]) <= 36:
                    sender_guess, msg_guess = stripped.split(":", 1)
                    ev = make_standardized_event(
                        session_id=session_id,
                        source="zoom_chat",
                        raw_user_id=None,
                        raw_display_name=sender_guess.strip(),
                        raw_content=msg_guess.strip(),
                        timestamp_ms=base_ts + len(events) * 1000,
                    )
                else:
                    ev = make_standardized_event(
                        session_id=session_id,
                        source="zoom_chat",
                        raw_user_id=f"line_{len(events)}",
                        raw_display_name="",
                        raw_content=stripped,
                        timestamp_ms=base_ts + len(events) * 1000,
                    )
                if ev:
                    events.append(ev)

    flush()
    return events


def parse_zoom_qa_csv(raw_csv: str, session_id: str = "zoom_qa") -> List[Dict[str, Any]]:
    """Parse Zoom Webinar Q&A report CSV exports (handles metadata preamble rows)."""
    lines = (raw_csv or "").splitlines()
    header_idx = 0
    for idx, line in enumerate(lines):
        low = line.lower()
        if "question" in low and ("asker" in low or "name" in low or "time" in low):
            header_idx = idx
            break

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    events: List[Dict[str, Any]] = []
    base_ts = int(time.time() * 1000)

    for row in reader:
        if not row:
            continue
        norm = {str(k).strip().lower(): (v or "").strip() for k, v in row.items() if k}
        q_text = (
            norm.get("question")
            or norm.get("question details")
            or norm.get("message")
            or norm.get("content")
            or ""
        )
        sender = (
            norm.get("asker name")
            or norm.get("user name")
            or norm.get("name")
            or norm.get("asker email")
            or f"attendee_{len(events)}"
        )
        if not q_text:
            continue
        ev = make_standardized_event(
            session_id=session_id,
            source="zoom_chat",
            raw_user_id=None,
            raw_display_name=sender,
            raw_content=q_text,
            timestamp_ms=base_ts + len(events) * 1000,
        )
        if ev:
            events.append(ev)
    return events


def watch_zoom_chat_file(
    file_path: Path,
    session_id: str,
    emit_cb: Callable[[Dict[str, Any]], None],
    stop_event: threading.Event,
    poll_interval: float = 1.5,
) -> None:
    """Continuously tail a local Zoom `meeting_saved_chat.txt` as host saves chat."""
    last_offset = 0
    logger.info(f"Watching Zoom chat file: {file_path}")

    while not stop_event.is_set():
        try:
            if file_path.exists():
                size = file_path.stat().st_size
                if size < last_offset:
                    last_offset = 0  # File truncated / new meeting
                if size > last_offset:
                    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                        f.seek(last_offset)
                        chunk = f.read()
                        last_offset = f.tell()
                    for ev in parse_zoom_chat_text(chunk, session_id=session_id):
                        emit_cb(ev)
        except Exception as exc:
            logger.warning(f"Zoom file watcher error ({exc})")

        stop_event.wait(poll_interval)


# ---------------------------------------------------------------------------
# 2. YouTube Video Comments Adapter (Official Data API v3 + Optional Fallback)
# ---------------------------------------------------------------------------


def fetch_youtube_video_comments(
    url_or_id: str,
    max_comments: int = 200,
    api_key: Optional[str] = None,
) -> Tuple[str, str, List[Dict[str, Any]]]:
    """Fetch comments for a YouTube video (official API v3 or optional downloader).

    Returns:
        (video_id, video_title, standardized_events)
    """
    video_id = extract_youtube_video_id(url_or_id)
    if not video_id:
        raise ValueError("Invalid YouTube URL or 11-character video ID.")

    key = (api_key or os.getenv("YOUTUBE_API_KEY", "")).strip()
    title = f"YouTube Video ({video_id})"
    events: List[Dict[str, Any]] = []

    # Path A: Official YouTube Data API v3 (recommended, ToS-compliant)
    if key:
        try:
            v_resp = requests.get(
                "https://www.googleapis.com/youtube/v3/videos",
                params={"part": "snippet", "id": video_id, "key": key},
                timeout=8,
            ).json()
            items = v_resp.get("items") or []
            if items:
                title = items[0]["snippet"].get("title", title)
        except Exception:
            pass

        page_token = None
        while len(events) < max_comments:
            params: Dict[str, Any] = {
                "part": "snippet",
                "videoId": video_id,
                "maxResults": min(100, max_comments - len(events)),
                "textFormat": "plainText",
                "order": "relevance",
                "key": key,
            }
            if page_token:
                params["pageToken"] = page_token
            resp = requests.get(
                "https://www.googleapis.com/youtube/v3/commentThreads",
                params=params,
                timeout=10,
            )
            data = resp.json()
            if "error" in data:
                msg = data["error"].get("message", "YouTube API error")
                raise RuntimeError(f"YouTube Data API error: {msg}")

            for item in data.get("items", []):
                sn = item.get("snippet", {}).get("topLevelComment", {}).get("snippet", {})
                author_id = (sn.get("authorChannelId") or {}).get("value")
                author_name = sn.get("authorDisplayName", "")
                text = sn.get("textDisplay", "")
                likes = sn.get("likeCount", 0)
                ev = make_standardized_event(
                    session_id=f"yt_video_{video_id}",
                    source="youtube_comments",
                    raw_user_id=author_id,
                    raw_display_name=author_name,
                    raw_content=text,
                    likes=likes,
                )
                if ev:
                    events.append(ev)

            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return video_id, title, events

    # Path B: Optional zero-key `youtube-comment-downloader` if installed
    try:
        from youtube_comment_downloader import SORT_BY_POPULAR, YoutubeCommentDownloader
    except ImportError as exc:
        raise RuntimeError(
            "No YOUTUBE_API_KEY configured in .env and optional package "
            "'youtube-comment-downloader' is not installed. Set YOUTUBE_API_KEY "
            "or run: pip install youtube-comment-downloader"
        ) from exc

    # Best-effort real video title via public YouTube oEmbed endpoint
    try:
        oe = requests.get(
            "https://www.youtube.com/oembed",
            params={"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"},
            timeout=6,
        )
        if oe.status_code == 200:
            title = oe.json().get("title") or title
    except Exception:
        pass

    try:
        downloader = YoutubeCommentDownloader()
        gen = downloader.get_comments(video_id, sort_by=SORT_BY_POPULAR)
        for idx, c in enumerate(gen):
            if idx >= max_comments:
                break
            ev = make_standardized_event(
                session_id=f"yt_video_{video_id}",
                source="youtube_comments",
                raw_user_id=c.get("channel"),
                raw_display_name=c.get("author", ""),
                raw_content=c.get("text", ""),
                likes=_parse_like_count(c.get("votes", 0)),
            )
            if ev:
                events.append(ev)
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(
            "Cannot reach YouTube from Python (network/SSL blocked). "
            "If you are using a VPN/proxy, enable TUN/System Proxy mode or set "
            "HTTPS_PROXY=http://127.0.0.1:<port> in .env and restart app.py."
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to fetch YouTube comments: {exc}") from exc

    if not events:
        raise RuntimeError(
            f"No comments retrieved for video {video_id} (comments may be disabled, "
            "or YouTube blocked the request — try setting YOUTUBE_API_KEY or HTTPS_PROXY in .env)."
        )
    return video_id, title, events


def _parse_like_count(val: Any) -> int:
    if isinstance(val, int):
        return val
    s = str(val or "0").strip().upper().replace(",", "")
    try:
        if s.endswith("K"):
            return int(float(s[:-1]) * 1000)
        if s.endswith("M"):
            return int(float(s[:-1]) * 1_000_000)
        return int(float(s))
    except ValueError:
        return 0


# ---------------------------------------------------------------------------
# 3. YouTube Live Chat Streamer (Official Data API v3 + Optional `pytchat`)
# ---------------------------------------------------------------------------


def stream_youtube_live_chat(
    url_or_id: str,
    emit_cb: Callable[[Dict[str, Any]], None],
    stop_event: threading.Event,
    api_key: Optional[str] = None,
    status_cb: Optional[Callable[[str], None]] = None,
) -> None:
    """Stream live chat from an active YouTube livestream."""
    video_id = extract_youtube_video_id(url_or_id)
    if not video_id:
        if status_cb:
            status_cb("Invalid YouTube livestream URL or video ID.")
        return

    session_id = f"yt_live_{video_id}"
    key = (api_key or os.getenv("YOUTUBE_API_KEY", "")).strip()

    # Path A: Official YouTube Data API v3 (`liveChatMessages.list`)
    if key:
        try:
            v_resp = requests.get(
                "https://www.googleapis.com/youtube/v3/videos",
                params={"part": "liveStreamingDetails,snippet", "id": video_id, "key": key},
                timeout=10,
            ).json()
            items = v_resp.get("items") or []
            if not items:
                if status_cb:
                    status_cb(f"YouTube video {video_id} not found.")
                return
            live_chat_id = (items[0].get("liveStreamingDetails") or {}).get("activeLiveChatId")
            if not live_chat_id:
                if status_cb:
                    status_cb(f"Video {video_id} has no active live chat (try Video Comments mode).")
                return

            if status_cb:
                status_cb(f"Connected to YouTube Live Chat: {items[0]['snippet'].get('title', video_id)}")

            next_page = None
            while not stop_event.is_set():
                params: Dict[str, Any] = {
                    "liveChatId": live_chat_id,
                    "part": "snippet,authorDetails",
                    "key": key,
                }
                if next_page:
                    params["pageToken"] = next_page
                resp = requests.get(
                    "https://www.googleapis.com/youtube/v3/liveChat/messages",
                    params=params,
                    timeout=10,
                ).json()
                for item in resp.get("items", []):
                    sn = item.get("snippet", {})
                    author = item.get("authorDetails", {})
                    ev = make_standardized_event(
                        session_id=session_id,
                        source="youtube_live",
                        raw_user_id=author.get("channelId"),
                        raw_display_name=author.get("displayName", ""),
                        raw_content=sn.get("displayMessage", ""),
                    )
                    if ev:
                        emit_cb(ev)
                next_page = resp.get("nextPageToken")
                wait_sec = max(2.0, float(resp.get("pollingIntervalMillis", 3000)) / 1000.0)
                stop_event.wait(wait_sec)
            return
        except Exception as exc:
            logger.warning(f"YouTube Live API error: {exc}")
            if status_cb:
                status_cb(f"YouTube Live API error: {exc}")
            return

    # Path B: Optional zero-key `pytchat` fallback
    try:
        import pytchat

        chat = pytchat.create(video_id=video_id)
        if status_cb:
            status_cb(f"Connected via pytchat to YouTube Live ({video_id})")
        while chat.is_alive() and not stop_event.is_set():
            for c in chat.get().sync_items():
                ev = make_standardized_event(
                    session_id=session_id,
                    source="youtube_live",
                    raw_user_id=getattr(c.author, "channelId", None),
                    raw_display_name=getattr(c.author, "name", ""),
                    raw_content=getattr(c, "message", ""),
                )
                if ev:
                    emit_cb(ev)
            stop_event.wait(0.8)
    except ImportError:
        if status_cb:
            status_cb(
                "YouTube Live requires YOUTUBE_API_KEY in .env or optional 'pytchat' package."
            )
    except Exception as exc:
        if status_cb:
            status_cb(f"YouTube Live stream error: {exc}")


# ---------------------------------------------------------------------------
# 4. Offline Educational Replay Streamer (Zero Dependencies, 100% Reproducible)
# ---------------------------------------------------------------------------


def iter_replay_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def stream_offline_replay(
    replay_path: Path,
    session_id: str,
    source_label: str,
    emit_cb: Callable[[Dict[str, Any]], None],
    stop_event: threading.Event,
    loop: bool = False,
) -> None:
    """Replay anonymized educational webinar/lecture messages smoothly."""
    if not replay_path.exists():
        logger.error(f"Replay file not found: {replay_path}")
        return

    records = list(iter_replay_jsonl(replay_path))
    if not records:
        return

    idx = 0
    while not stop_event.is_set():
        rec = records[idx]
        ev = make_standardized_event(
            session_id=session_id,
            source=source_label,
            raw_user_id=rec.get("user_hash") or rec.get("user_id") or f"u_{idx}",
            raw_display_name=rec.get("user", ""),
            raw_content=str(rec.get("content", "")),
            timestamp_ms=int(time.time() * 1000),
            likes=int(rec.get("likes", 0)),
        )
        # Preserve already-pseudonymized user_hash from curated replay files
        if ev and str(rec.get("user_hash", "")).startswith("anon_"):
            ev["user_hash"] = rec["user_hash"]
        if ev:
            emit_cb(ev)

        idx += 1
        if idx >= len(records):
            if loop:
                idx = 0
                stop_event.wait(3.0)
            else:
                break

        delay = float(rec.get("delay_sec", 0.35))
        stop_event.wait(max(0.08, min(delay, 2.0)))
