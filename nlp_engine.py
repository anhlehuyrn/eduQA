"""Green AI Single-Pass CPU NLP, Semantic Question Clustering, and Safety Engine.

Uses ONE compact dynamically quantized ONNX INT8 Transformer backbone
(``sentence-transformers/all-MiniLM-L6-v2``, ~22 MB) in a single CPU forward
pass per micro-batch — zero GPU, zero paid API keys — to power:
  1. ``OnlineQuestionClusterer``: incremental cosine-similarity clustering that
     merges paraphrased webinar/lecture questions into ranked FAQ cards and
     measures speaker cognitive-load reduction (% duplicates consolidated).
  2. ``SemanticToxicityScorer``: contrastive embedding-space safety scorer
     reusing the exact same MiniLM embedding (detects covert hostility beyond
     static keyword lists without loading a second neural network).
  3. ``EducationalSessionMonitor``: extracts YouTube lecture timestamps
     (e.g., ``12:40``) into Confusion Hotspots, computes intent breakdown,
     and raises EWMA/Z-score Human-in-the-Loop alerts.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MINILM_DIR = BASE_DIR / "models" / "minilm_onnx_int8"

# Matches YouTube lecture timestamps like 4:15, 12:40, 1:05:22
TIMESTAMP_RE = re.compile(r"\b(?:(\d{1,2}):)?([0-5]?\d):([0-5]\d)\b")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'-]{1,}")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

ENGLISH_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "you", "your", "are", "was",
    "were", "have", "has", "had", "not", "but", "what", "when", "where", "who",
    "why", "how", "can", "could", "would", "should", "will", "just", "about",
    "from", "into", "they", "them", "their", "there", "here", "been", "being",
    "also", "very", "more", "some", "any", "all", "one", "two", "out", "get",
    "got", "like", "know", "think", "really", "please", "thanks", "thank",
    "hello", "hi", "hey", "everyone", "guys", "video", "lecture", "webinar",
    "question", "does", "did", "don", "doesn", "didn", "can't", "don't",
    "it's", "i'm", "we're", "you're", "that's", "there's", "much", "many",
    "still", "again", "after", "before", "during", "only", "make", "made",
    "need", "want", "going", "good", "great", "nice", "yes", "yeah", "okay",
    "email_redacted", "phone_redacted", "contact_redacted", "id_redacted",
}

SPAM_PATTERNS = [
    re.compile(r"(?i)\b(?:crypto|bitcoin|btc|usdt|forex|trading signal|passive income|invest with)\b"),
    re.compile(r"(?i)\b(?:whatsapp|telegram|dm me|text me on|contact mr\.?|prof\.?\s+[a-z]+\s+helped me earn)\b"),
    re.compile(r"(?i)\b(?:sub4sub|check out my channel|click my profile|free robux|free nitro|100% legit profit)\b"),
    re.compile(r"(?i)\b(?:buy followers|cheap essays|homework help dm|guaranteed \$?\d{3,})\b"),
    re.compile(r"(?i)(?:earn|make)\s+\$?\d{3,}\s*(?:daily|weekly|per day|a week)"),
]

# High-precision explicit abuse terms (augmented by semantic embedding prototypes)
EXPLICIT_TOXIC_TERMS = {
    "idiot", "stupid", "moron", "dumbass", "shut up", "trash teacher", "garbage lecture",
    "useless speaker", "worst teacher", "pathetic loser", "kill yourself", "f***",
    "fuck", "shithead", "bullshit", "clown", "retard", "waste of oxygen", "shut your mouth",
}

# Contrastive prototypes for zero-extra-model semantic toxicity scoring
HOSTILE_PROTOTYPES = [
    "You are a useless idiot, shut up and stop wasting everyone's time.",
    "This speaker is a pathetic moron and completely incompetent.",
    "Garbage lecture by a brainless loser, delete your channel immediately.",
    "Nobody wants to listen to an ignorant fool like you, get off the internet.",
    "Total trash presenter and scammer, shut your mouth and get lost.",
]

BENIGN_EDUCATIONAL_PROTOTYPES = [
    "I am confused about this math step, could you please explain it again?",
    "Sorry, the audio is cutting out and the screen is blurry on my end.",
    "Will the slides and recording be shared after today's webinar?",
    "Thank you for such a clear explanation, this really helped me understand.",
    "This explanation makes no sense to me yet, please slow down a bit.",
]

QUESTION_STARTERS = (
    "what ", "why ", "how ", "when ", "where ", "who ", "which ", "whose ",
    "can ", "could ", "would ", "will ", "do ", "does ", "did ", "is ", "are ",
    "am ", "should ", "may ", "might ", "any ", "anyone ", "has anyone ",
)
INDIRECT_QUESTION_PHRASES = (
    "wondering if", "wondering how", "wondering why", "wondering whether",
    "could you explain", "can you explain", "please explain", "could you clarify",
    "can you clarify", "not sure how", "not sure why", "not sure if",
    "any idea how", "any idea why", "quick question", "my question is",
    "does anyone know", "would love to know", "could you repeat", "can you repeat",
    "where can i find", "where do we", "how do i", "how do we", "is it possible",
)

CONFUSION_PHRASES = (
    "i'm confused", "im confused", "so confused", "confused about", "confused at",
    "lost at", "i got lost", "got lost", "don't understand", "dont understand",
    "didn't understand", "didnt understand", "didn't get", "hard to follow",
    "going too fast", "going way too fast", "too fast", "slow down",
    "audio is cutting", "can't hear", "cant hear", "no sound", "mic muted",
    "screen is blurry", "slides aren't moving", "slide is frozen", "lagging",
    "missed that part", "unclear", "makes no sense",
)

POSITIVE_FEEDBACK_PHRASES = (
    "thank you", "thanks", "helpful", "great explanation", "clear explanation",
    "makes sense now", "finally understand", "love this", "awesome", "brilliant",
    "well explained", "appreciate", "crystal clear", "best tutorial", "super clear",
)


def extract_video_timestamps(text: str) -> List[Tuple[str, int]]:
    """Extract YouTube lecture timestamps as ``(label, total_seconds)`` pairs."""
    found: List[Tuple[str, int]] = []
    seen: Set[int] = set()
    for m in TIMESTAMP_RE.finditer(text or ""):
        h_str, m_str, s_str = m.groups()
        hours = int(h_str) if h_str else 0
        minutes = int(m_str)
        seconds = int(s_str)
        total = hours * 3600 + minutes * 60 + seconds
        if total > 4 * 3600:
            continue
        if total not in seen:
            seen.add(total)
            label = f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"
            found.append((label, total))
    return found


def extract_keywords(text: str) -> List[str]:
    clean = URL_RE.sub(" ", text or "")
    clean = TIMESTAMP_RE.sub(" ", clean)
    tokens: List[str] = []
    for w in WORD_RE.findall(clean):
        low = w.lower().strip("'-")
        if len(low) < 3 or low in ENGLISH_STOPWORDS:
            continue
        tokens.append(low)
    return tokens


@dataclass
class MessageAnalysis:
    intent: str                   # "Question" | "Confusion" | "Feedback" | "Spam_Toxic"
    confidence: float
    is_question: bool
    is_confusion: bool
    is_spam: bool
    is_toxic: bool
    toxicity_score: float
    sentiment: str                # "Positive" | "Neutral" | "Negative"
    video_timestamps: List[Tuple[str, int]]
    keywords: List[str]
    embedding: Optional[np.ndarray] = None


class QuantizedEmbeddingModel:
    """CPU-optimized ONNX INT8 ``all-MiniLM-L6-v2`` sentence embedder (~22 MB)."""

    def __init__(
        self,
        backend: str = "auto",
        model_dir: Path = DEFAULT_MINILM_DIR,
        max_length: int = 96,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.max_length = max_length
        self.backend_name = "hashing_fallback"
        self.display_name = "TF-Hash N-Gram Fallback"
        self._session = None
        self._tokenizer = None
        self._dim = 384

        requested = (backend or os.getenv("NLP_BACKEND", "auto")).lower()
        self._init_backend(requested)

    def _init_backend(self, requested: str) -> None:
        int8_path = self.model_dir / "model_int8.onnx"
        fp32_path = self.model_dir / "model_fp32.onnx"

        if requested in ("auto", "onnx", "onnx_int8", "onnx_fp32"):
            target = (
                fp32_path
                if requested == "onnx_fp32" and fp32_path.exists()
                else (int8_path if int8_path.exists() else fp32_path)
            )
            if target.exists():
                try:
                    import onnxruntime as ort
                    from tokenizers import Tokenizer

                    tok_json = self.model_dir / "tokenizer.json"
                    self._tokenizer = Tokenizer.from_file(str(tok_json))
                    self._tokenizer.enable_truncation(max_length=self.max_length)
                    self._tokenizer.enable_padding(length=None, pad_id=0, pad_token="[PAD]")

                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = min(4, os.cpu_count() or 2)
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    self._session = ort.InferenceSession(
                        str(target),
                        sess_options=opts,
                        providers=["CPUExecutionProvider"],
                    )
                    is_int8 = "int8" in target.name
                    self.backend_name = "onnx_int8" if is_int8 else "onnx_fp32"
                    self.display_name = (
                        "all-MiniLM-L6-v2 (ONNX INT8 · 22 MB)"
                        if is_int8
                        else "all-MiniLM-L6-v2 (ONNX FP32 · 87 MB)"
                    )
                    return
                except Exception as exc:
                    print(f"[EMBEDDING] ONNX init failed ({exc}); using lightweight fallback.")

    @staticmethod
    def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
        norms = np.maximum(np.linalg.norm(vecs, axis=-1, keepdims=True), 1e-12)
        return (vecs / norms).astype(np.float32)

    def _fallback_encode(self, texts: Sequence[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            low = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
            words = [w for w in low.split() if len(w) >= 2 and w not in ENGLISH_STOPWORDS]
            feats = list(words)
            for w in words:
                if len(w) >= 4:
                    for k in range(len(w) - 2):
                        feats.append(f"c:{w[k:k+3]}")
            for f in feats:
                h = int(hashlib.md5(f.encode("utf-8")).hexdigest()[:8], 16)
                idx = h % self._dim
                sign = 1.0 if (h & 1) == 0 else -1.0
                mat[i, idx] += sign
        return self._l2_normalize(mat)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        if self._session is None or self._tokenizer is None:
            return self._fallback_encode(texts)

        encoded = self._tokenizer.encode_batch(list(texts))
        input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)

        input_names = {inp.name for inp in self._session.get_inputs()}
        ort_inputs: Dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in input_names:
            ort_inputs["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        token_embs = self._session.run(None, ort_inputs)[0]
        mask_f = attention_mask[:, :, np.newaxis].astype(np.float32)
        pooled = np.sum(token_embs * mask_f, axis=1) / np.maximum(np.sum(mask_f, axis=1), 1e-9)
        return self._l2_normalize(pooled)


class EduQANLPEngine:
    """Unified single-pass Green AI engine (clustering + intent + contrastive semantic safety)."""

    def __init__(
        self,
        backend: str = "auto",
        minilm_dir: Path = DEFAULT_MINILM_DIR,
    ) -> None:
        self.embedder = QuantizedEmbeddingModel(backend=backend, model_dir=minilm_dir)
        self._is_neural = self.embedder.backend_name in ("onnx_int8", "onnx_fp32")
        self._hostile_protos = self.embedder.encode(HOSTILE_PROTOTYPES)
        self._benign_protos = self.embedder.encode(BENIGN_EDUCATIONAL_PROTOTYPES)

    @property
    def backend_summary(self) -> str:
        return self.embedder.display_name

    @property
    def safety_backend(self) -> str:
        return "minilm_semantic_hybrid" if self._is_neural else "lexicon_fallback"

    @staticmethod
    def detect_spam(text: str) -> bool:
        s = text or ""
        if any(p.search(s) for p in SPAM_PATTERNS):
            return True
        if len(URL_RE.findall(s)) >= 2:
            return True
        alpha = [c for c in s if c.isalpha()]
        if len(alpha) >= 24 and sum(c.isupper() for c in alpha) / len(alpha) > 0.85:
            if any(k in s.lower() for k in ("free", "profit", "click", "subscribe", "link", "promo")):
                return True
        return False

    @staticmethod
    def detect_question_intent(text: str) -> bool:
        s = (text or "").strip()
        if len(s) < 5:
            return False
        low = s.lower()
        if "?" in s:
            return True
        if any(low.startswith(st) for st in QUESTION_STARTERS):
            return True
        if any(phrase in low for phrase in INDIRECT_QUESTION_PHRASES):
            return True
        return False

    @staticmethod
    def detect_confusion(text: str) -> bool:
        low = (text or "").lower()
        return any(phrase in low for phrase in CONFUSION_PHRASES)

    @staticmethod
    def detect_positive_feedback(text: str) -> bool:
        low = (text or "").lower()
        return any(phrase in low for phrase in POSITIVE_FEEDBACK_PHRASES)

    def _score_toxicity(self, text: str, vec: np.ndarray) -> Tuple[float, bool]:
        """Contrastive semantic hostility score + explicit abuse check."""
        low = (text or "").lower()
        explicit_hit = any(term in low for term in EXPLICIT_TOXIC_TERMS)

        if self._is_neural:
            max_hostile = float(np.max(self._hostile_protos @ vec))
            max_benign = float(np.max(self._benign_protos @ vec))
            margin = max_hostile - max_benign
            # Map contrastive semantic similarity into calibrated [0, 1] score
            sem_score = max(0.0, min(1.0, (max_hostile - 0.18) * 1.45 + max(0.0, margin) * 0.9))
            score = max(sem_score, 0.92 if explicit_hit else 0.0)
            is_toxic = explicit_hit or (max_hostile >= 0.45 and margin >= 0.08)
            return round(score, 3), bool(is_toxic)

        # Fallback without neural embeddings
        if explicit_hit:
            return 0.85, True
        return 0.05, False

    def analyze_batch(self, raw_texts: Sequence[str]) -> List[MessageAnalysis]:
        if not raw_texts:
            return []

        cleaned_for_embed = [
            (TIMESTAMP_RE.sub("", (t or "").strip()).strip() or (t or "").strip())
            for t in raw_texts
        ]
        # Single unified CPU forward pass for BOTH clustering AND semantic safety
        embeddings = self.embedder.encode(cleaned_for_embed)

        results: List[MessageAnalysis] = []
        for idx, raw in enumerate(raw_texts):
            text = (raw or "").strip()
            vec = embeddings[idx]
            is_spam = self.detect_spam(text)
            tox_score, is_toxic = self._score_toxicity(text, vec)

            is_q = self.detect_question_intent(text)
            is_conf = self.detect_confusion(text)
            is_pos = self.detect_positive_feedback(text)
            ts_list = extract_video_timestamps(text)
            kws = extract_keywords(text)

            if is_spam or is_toxic:
                intent = "Spam_Toxic"
                conf = max(tox_score, 0.92 if is_spam else 0.78)
                sentiment = "Negative"
                is_q = False
            elif is_q:
                intent = "Question"
                conf = 0.92 if "?" in text else 0.82
                sentiment = "Negative" if is_conf else "Neutral"
            elif is_conf:
                intent = "Confusion"
                conf = 0.86
                sentiment = "Negative"
            else:
                intent = "Feedback"
                conf = 0.86 if is_pos else 0.72
                sentiment = "Positive" if is_pos else "Neutral"

            results.append(
                MessageAnalysis(
                    intent=intent,
                    confidence=round(conf, 3),
                    is_question=intent == "Question",
                    is_confusion=is_conf,
                    is_spam=is_spam,
                    is_toxic=is_toxic,
                    toxicity_score=tox_score,
                    sentiment=sentiment,
                    video_timestamps=ts_list,
                    keywords=kws,
                    embedding=vec if intent in ("Question", "Confusion") else None,
                )
            )
        return results


@dataclass
class QuestionCluster:
    cluster_id: str
    centroid: np.ndarray
    representative_question: str
    ask_count: int = 1
    unique_users: Set[str] = field(default_factory=set)
    likes_sum: int = 0
    answered: bool = False
    is_confusion_cluster: bool = False
    video_timestamps: List[str] = field(default_factory=list)
    sample_questions: List[Dict[str, Any]] = field(default_factory=list)
    first_seen_ts: float = field(default_factory=time.time)
    last_seen_ts: float = field(default_factory=time.time)

    def priority_score(self) -> float:
        return (
            len(self.unique_users) * 2.0
            + self.ask_count * 1.0
            + 0.35 * math.log1p(max(0, self.likes_sum))
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "representative_question": self.representative_question,
            "ask_count": self.ask_count,
            "unique_askers": len(self.unique_users),
            "likes_sum": self.likes_sum,
            "answered": self.answered,
            "is_confusion": self.is_confusion_cluster,
            "priority_score": round(self.priority_score(), 2),
            "video_timestamps": self.video_timestamps[:6],
            "sample_questions": self.sample_questions[:6],
            "last_seen": time.strftime("%H:%M:%S", time.localtime(self.last_seen_ts)),
        }


class OnlineQuestionClusterer:
    """Incremental semantic deduplication of paraphrased learner questions."""

    def __init__(self, similarity_threshold: float = 0.44) -> None:
        self.similarity_threshold = similarity_threshold
        self.clusters: List[QuestionCluster] = []
        self._cluster_by_id: Dict[str, QuestionCluster] = {}
        self.total_clustered_questions: int = 0

    def reset(self) -> None:
        self.clusters.clear()
        self._cluster_by_id.clear()
        self.total_clustered_questions = 0

    def add_question(
        self,
        *,
        text: str,
        embedding: np.ndarray,
        user_hash: str,
        is_confusion: bool = False,
        video_timestamps: Sequence[Tuple[str, int]] = (),
        likes: int = 0,
        now: Optional[float] = None,
    ) -> Tuple[QuestionCluster, bool]:
        ts = now if now is not None else time.time()
        self.total_clustered_questions += 1

        vec = embedding.astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm

        best_cluster: Optional[QuestionCluster] = None
        best_sim = -1.0
        for c in self.clusters:
            sim = float(np.dot(vec, c.centroid))
            if sim > best_sim:
                best_sim = sim
                best_cluster = c

        ts_labels = [lbl for lbl, _ in video_timestamps]

        if best_cluster is not None and best_sim >= self.similarity_threshold:
            n_prev = best_cluster.ask_count
            updated = (best_cluster.centroid * n_prev + vec) / (n_prev + 1)
            u_norm = float(np.linalg.norm(updated))
            if u_norm > 1e-12:
                best_cluster.centroid = (updated / u_norm).astype(np.float32)

            best_cluster.ask_count += 1
            best_cluster.unique_users.add(user_hash)
            best_cluster.likes_sum += max(0, int(likes))
            best_cluster.last_seen_ts = ts
            if is_confusion:
                best_cluster.is_confusion_cluster = True
            for lbl in ts_labels:
                if lbl not in best_cluster.video_timestamps:
                    best_cluster.video_timestamps.append(lbl)

            if len(best_cluster.sample_questions) < 8 and all(
                s["text"].lower() != text.lower() for s in best_cluster.sample_questions
            ):
                best_cluster.sample_questions.append(
                    {
                        "user_hash": user_hash,
                        "text": text,
                        "similarity": round(best_sim, 2),
                    }
                )

            if self._is_better_headline(text, best_cluster.representative_question):
                best_cluster.representative_question = text

            return best_cluster, False

        cid = f"q_{len(self.clusters) + 1:03d}"
        new_cluster = QuestionCluster(
            cluster_id=cid,
            centroid=vec,
            representative_question=text,
            ask_count=1,
            unique_users={user_hash},
            likes_sum=max(0, int(likes)),
            answered=False,
            is_confusion_cluster=is_confusion,
            video_timestamps=list(ts_labels),
            sample_questions=[{"user_hash": user_hash, "text": text, "similarity": 1.0}],
            first_seen_ts=ts,
            last_seen_ts=ts,
        )
        self.clusters.append(new_cluster)
        self._cluster_by_id[cid] = new_cluster
        return new_cluster, True

    @staticmethod
    def _is_better_headline(candidate: str, current: str) -> bool:
        c_ok = 22 <= len(candidate) <= 115 and "?" in candidate
        cur_ok = 22 <= len(current) <= 115 and "?" in current
        return c_ok and not cur_ok

    def set_answered(self, cluster_id: str, answered: bool) -> Optional[Dict[str, Any]]:
        c = self._cluster_by_id.get(cluster_id)
        if c is None:
            return None
        c.answered = bool(answered)
        return c.to_dict()

    def get_ranked_clusters(self, limit: int = 30) -> List[Dict[str, Any]]:
        ranked = sorted(
            self.clusters,
            key=lambda c: (c.answered, -c.priority_score(), -c.last_seen_ts),
        )
        return [c.to_dict() for c in ranked[:limit]]

    def deduplication_reduction_pct(self) -> float:
        total = self.total_clustered_questions
        unique = len(self.clusters)
        if total <= 1:
            return 0.0
        return round(max(0.0, (1.0 - unique / total) * 100.0), 1)


class EducationalSessionMonitor:
    """Tracks live session health, timestamp confusion hotspots, and HIL alerts."""

    def __init__(self, window_seconds: int = 600, bucket_seconds: int = 10) -> None:
        self.window_seconds = window_seconds
        self.bucket_seconds = bucket_seconds
        self.reset()

    def reset(self) -> None:
        self.total_messages = 0
        self.intent_counts: Counter = Counter()
        self.sentiment_counts: Counter = Counter()
        self.keyword_counts: Counter = Counter()
        self.user_counts: Counter = Counter()
        self.toxic_count = 0
        self.spam_count = 0

        self.timestamp_buckets: Dict[int, Dict[str, Any]] = {}
        self.volume_buckets: Deque[int] = deque(maxlen=30)
        self._current_bucket_id: int = int(time.time() // self.bucket_seconds)
        self._current_bucket_count: int = 0

        self._alert_cooldowns: Dict[str, float] = {}
        self.recent_alerts: Deque[Dict[str, Any]] = deque(maxlen=25)

    def _roll_bucket(self, now: float) -> None:
        bid = int(now // self.bucket_seconds)
        if bid > self._current_bucket_id:
            self.volume_buckets.append(self._current_bucket_count)
            gap = min(bid - self._current_bucket_id - 1, self.volume_buckets.maxlen or 30)
            for _ in range(gap):
                self.volume_buckets.append(0)
            self._current_bucket_id = bid
            self._current_bucket_count = 0

    def _maybe_emit_alert(
        self, now: float, alert_type: str, severity: str, message: str, metric_value: float
    ) -> Optional[Dict[str, Any]]:
        last = self._alert_cooldowns.get(alert_type, 0.0)
        if now - last < 20.0:
            return None
        self._alert_cooldowns[alert_type] = now
        alert = {
            "ts_iso": time.strftime("%H:%M:%S", time.localtime(now)),
            "severity": severity,
            "alert_type": alert_type,
            "message": message,
            "metric_value": round(float(metric_value), 3),
        }
        self.recent_alerts.appendleft(alert)
        return alert

    def record_event(
        self,
        *,
        user_hash: str,
        analysis: MessageAnalysis,
        raw_text: str,
        now: Optional[float] = None,
    ) -> None:
        ts = now if now is not None else time.time()
        self._roll_bucket(ts)
        self._current_bucket_count += 1
        self.total_messages += 1

        self.intent_counts[analysis.intent] += 1
        self.sentiment_counts[analysis.sentiment] += 1
        self.user_counts[user_hash] += 1
        if analysis.intent != "Spam_Toxic":
            self.keyword_counts.update(analysis.keywords)
        if analysis.is_toxic:
            self.toxic_count += 1
        if analysis.is_spam:
            self.spam_count += 1

        if analysis.video_timestamps and analysis.intent in ("Question", "Confusion"):
            for lbl, sec in analysis.video_timestamps:
                bucket_start = (sec // 120) * 120
                if bucket_start not in self.timestamp_buckets:
                    b_end = bucket_start + 120
                    b_label = f"{bucket_start // 60:02d}:00-{b_end // 60:02d}:00"
                    self.timestamp_buckets[bucket_start] = {
                        "bucket_sec": bucket_start,
                        "label": b_label,
                        "count": 0,
                        "exact_timestamps": [],
                        "sample_note": raw_text[:110],
                    }
                entry = self.timestamp_buckets[bucket_start]
                entry["count"] += 1
                if lbl not in entry["exact_timestamps"] and len(entry["exact_timestamps"]) < 5:
                    entry["exact_timestamps"].append(lbl)

    def compute_metrics(
        self, clusterer: OnlineQuestionClusterer, now: Optional[float] = None
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        ts = now if now is not None else time.time()
        self._roll_bucket(ts)

        n = max(self.total_messages, 1)
        tox_ratio = self.toxic_count / n
        spam_ratio = self.spam_count / n
        q_count = self.intent_counts["Question"] + self.intent_counts["Confusion"]
        feedback_count = self.intent_counts["Feedback"]
        spam_tox_count = self.intent_counts["Spam_Toxic"]

        unique_users = len(self.user_counts)
        top_user_share = (self.user_counts.most_common(1)[0][1] / n) if self.user_counts else 0.0
        spam_penalty = max(0.0, top_user_share - 0.35) if self.total_messages >= 10 else 0.0

        constructive_ratio = (q_count + feedback_count) / n
        raw_health = 100.0 * (
            0.55 + 0.42 * constructive_ratio - 1.25 * tox_ratio - 0.75 * spam_ratio - 0.25 * spam_penalty
        )
        health_score = round(max(0.0, min(100.0, raw_health)), 1) if self.total_messages > 0 else 85.0

        new_alerts: List[Dict[str, Any]] = []

        if len(self.volume_buckets) >= 5 and self._current_bucket_count >= 6:
            hist = np.array(self.volume_buckets, dtype=np.float64)
            z = (self._current_bucket_count - float(np.mean(hist))) / max(float(np.std(hist)), 1.0)
            if z >= 2.2:
                a = self._maybe_emit_alert(
                    ts,
                    "QUESTION_SURGE",
                    "info",
                    f"Sudden audience activity burst ({self._current_bucket_count} msgs/10s, z={z:.1f}).",
                    z,
                )
                if a:
                    new_alerts.append(a)

        ranked = clusterer.get_ranked_clusters(limit=30)
        unanswered_hot = [c for c in ranked if not c["answered"] and c["unique_askers"] >= 4]
        if unanswered_hot:
            top_q = unanswered_hot[0]
            a = self._maybe_emit_alert(
                ts,
                f"HOT_FAQ_{top_q['cluster_id']}",
                "warning",
                f"Repeated learner question ({top_q['ask_count']}x from {top_q['unique_askers']} attendees): \"{top_q['representative_question'][:75]}\"",
                float(top_q["ask_count"]),
            )
            if a:
                new_alerts.append(a)

        if self.total_messages >= 6 and tox_ratio >= 0.08:
            a = self._maybe_emit_alert(
                ts,
                "TOXICITY_ALERT",
                "critical",
                f"Elevated hostile language ({tox_ratio:.0%}). Advisory moderator review recommended.",
                tox_ratio,
            )
            if a:
                new_alerts.append(a)

        if self.total_messages >= 6 and spam_ratio >= 0.10:
            a = self._maybe_emit_alert(
                ts,
                "SPAM_FLOOD",
                "warning",
                f"Spam/scam-bot messages detected ({self.spam_count} flagged, {spam_ratio:.0%}). Filtered out of Q&A queue.",
                spam_ratio,
            )
            if a:
                new_alerts.append(a)

        hotspots = sorted(self.timestamp_buckets.values(), key=lambda x: x["bucket_sec"])
        answered_clusters = sum(1 for c in ranked if c["answered"])

        metrics = {
            "total_messages": self.total_messages,
            "unique_participants": unique_users,
            "question_count": q_count,
            "unique_question_clusters": len(clusterer.clusters),
            "answered_clusters": answered_clusters,
            "dedup_reduction_pct": clusterer.deduplication_reduction_pct(),
            "health_score": health_score,
            "toxicity_ratio": round(tox_ratio, 4),
            "spam_ratio": round(spam_ratio, 4),
            "toxic_count": self.toxic_count,
            "spam_count": self.spam_count,
            "intent_counts": {
                "Question": self.intent_counts["Question"],
                "Confusion": self.intent_counts["Confusion"],
                "Feedback": self.intent_counts["Feedback"],
                "Spam_Toxic": spam_tox_count,
            },
            "sentiment_counts": {
                "Positive": self.sentiment_counts["Positive"],
                "Neutral": self.sentiment_counts["Neutral"],
                "Negative": self.sentiment_counts["Negative"],
            },
            "top_keywords": self.keyword_counts.most_common(16),
            "top_participants": self.user_counts.most_common(8),
            "timestamp_hotspots": hotspots,
            "question_clusters": ranked,
            "alerts": list(self.recent_alerts)[:12],
        }
        return metrics, new_alerts
