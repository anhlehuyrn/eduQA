"""Privacy-by-Design utilities (GDPR-aligned pseudonymization & PII scrubbing).

Ensures that learner/attendee names, YouTube channel IDs, and Zoom display names
are never stored or displayed in raw form. Instead, identities are converted at
ingestion time into deterministic, non-reversible deployment-salted HMAC-SHA256
pseudonyms (``anon_<8-hex>``), while free-text comments are scrubbed of common
personal contact details before entering any queue, cluster, or database.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from typing import Optional, Union

_DEFAULT_SALT = "eduqa-pulse-privacy-salt-v1"

# International & educational-chat PII patterns
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[-\s.]?)?(?:\(?\d{2,4}\)?[-\s.]?)\d{3,4}[-\s.]?\d{3,4}(?!\d)"
)
_SOCIAL_HANDLE_RE = re.compile(
    r"(?i)\b(?:whatsapp|telegram|tg|discord|wechat|vx|instagram|ig|dm me at)[:：\s]+[@+]?[A-Za-z0-9._-]{3,32}"
)
_ZOOM_PASSCODE_RE = re.compile(
    r"(?i)\b(?:passcode|password|meeting\s*id)[:：\s]+[A-Za-z0-9-]{4,20}"
)
_STUDENT_ID_RE = re.compile(r"(?i)\b(?:student\s*id|sid|id\s*#)[:：\s]*\d{5,12}\b")


def get_privacy_salt() -> bytes:
    """Return deployment-scoped secret salt for irreversible pseudonymization."""
    return os.getenv("PRIVACY_SALT", _DEFAULT_SALT).encode("utf-8")


def pseudonymize_user(
    platform_id: Union[int, str, None],
    display_name: str = "",
    platform: str = "generic",
) -> str:
    """Hash a platform user identifier into a stable ``anon_<8-hex>`` pseudonym.

    Properties:
      - Deterministic within a deployment (tracks unique questioners & spam floods).
      - Irreversible without the secret salt (prevents re-identification).
      - Strips platform display names immediately at the ingestion boundary.
    """
    pid = str(platform_id).strip() if platform_id is not None else ""
    if pid and pid.lower() not in ("0", "none", "unknown"):
        raw_key = f"{platform}:id:{pid}"
    elif display_name and display_name.strip():
        raw_key = f"{platform}:name:{display_name.strip().lower()}"
    else:
        return "anon_guest"

    digest = hmac.new(get_privacy_salt(), raw_key.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"anon_{digest[:8]}"


def scrub_pii(text: str) -> str:
    """Redact common personal identifiers from free-text chat/comments."""
    if not text:
        return ""
    cleaned = _EMAIL_RE.sub("[EMAIL_REDACTED]", text)
    cleaned = _SOCIAL_HANDLE_RE.sub("[CONTACT_REDACTED]", cleaned)
    cleaned = _ZOOM_PASSCODE_RE.sub("[CREDENTIAL_REDACTED]", cleaned)
    cleaned = _STUDENT_ID_RE.sub("[ID_REDACTED]", cleaned)
    cleaned = _PHONE_RE.sub(_redact_phone_if_not_timestamp, cleaned)
    return cleaned


def _redact_phone_if_not_timestamp(match: re.Match) -> str:
    """Avoid mistakenly redacting lecture timestamps or short numeric expressions."""
    token = match.group(0)
    digits = re.sub(r"\D", "", token)
    if len(digits) < 9:
        return token
    return "[PHONE_REDACTED]"
