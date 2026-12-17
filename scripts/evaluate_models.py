"""Quantitative Evaluation & Green AI Benchmarking Suite for EduQA Pulse.

Evaluates two core subsystems on reproducible educational benchmarks:

  1. Semantic Question Deduplication / Clustering (N = 100 paraphrased questions, 10 themes):
     Compares:
       - Exact Normalized String Match (naive baseline)
       - TF-IDF (word + char n-grams) Online Cosine Clustering
       - all-MiniLM-L6-v2 ONNX FP32 Online Cosine Clustering
       - all-MiniLM-L6-v2 ONNX INT8 (Green AI Production) Online Cosine Clustering
     Metrics: Adjusted Rand Index (ARI), Normalized Mutual Information (NMI),
     Pairwise Duplicate Precision / Recall / F1, Cognitive-Load Reduction, CPU Latency.

  2. Educational Intent & Advisory Safety Classification (N = 120 balanced messages):
     Evaluates 4-class intent (Question / Confusion / Feedback / Spam_Toxic)
     and advisory Toxicity Detection (Lexicon-only vs DistilBERT ONNX INT8 Hybrid).

Outputs:
  - benchmarks/evaluation_results.json
  - docs/clustering_benchmark.png
  - docs/green_ai_efficiency.png
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nlp_engine import (  # noqa: E402
    EduQANLPEngine,
    OnlineQuestionClusterer,
    QuantizedEmbeddingModel,
)

DATA_DIR = ROOT / "data"
BENCH_DIR = ROOT / "benchmarks"
DOCS_DIR = ROOT / "docs"
BENCH_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)

INTENT_LABELS = ["Question", "Confusion", "Feedback", "Spam_Toxic"]


def load_jsonl(path: Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pairwise_clustering_f1(y_true: List[str], y_pred: List[str]) -> Tuple[float, float, float]:
    """Compute pairwise precision, recall, F1 for duplicate question grouping."""
    n = len(y_true)
    tp = fp = fn = 0
    for i in range(n):
        for j in range(i + 1, n):
            same_true = y_true[i] == y_true[j]
            same_pred = y_pred[i] == y_pred[j]
            if same_true and same_pred:
                tp += 1
            elif (not same_true) and same_pred:
                fp += 1
            elif same_true and (not same_pred):
                fn += 1
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = (2 * p * r) / max(p + r, 1e-12)
    return round(p, 4), round(r, 4), round(f1, 4)


def run_online_clustering(texts: List[str], vectors: np.ndarray, threshold: float) -> Tuple[List[str], int, float]:
    """Run incremental centroid clustering in realistic interleaved arrival order."""
    # Interleave themes cleanly (round-robin) so arrival order mimics real webinars
    order = []
    # Group indices by stride 10 (10 themes x 10 questions)
    for k in range(10):
        for theme_idx in range(10):
            idx = theme_idx * 10 + k
            if idx < len(texts):
                order.append(idx)

    clusterer = OnlineQuestionClusterer(similarity_threshold=threshold)
    assigned = [""] * len(texts)
    for idx in order:
        c, _ = clusterer.add_question(
            text=texts[idx],
            embedding=vectors[idx],
            user_hash=f"anon_{idx:08x}",
        )
        assigned[idx] = c.cluster_id
    return assigned, len(clusterer.clusters), clusterer.deduplication_reduction_pct()


def evaluate_clustering() -> Dict:
    rows = load_jsonl(DATA_DIR / "eval_questions_clusters.jsonl")
    texts = [r["text"] for r in rows]
    y_true = [r["cluster_label"] for r in rows]

    results: Dict[str, Dict] = {}

    # 1. Exact normalized string match baseline
    t0 = time.perf_counter()
    norm_preds = [re.sub(r"[^a-z0-9]+", " ", t.lower()).strip() for t in texts]
    ms_exact = ((time.perf_counter() - t0) * 1000.0) / len(texts)
    p, r, f1 = pairwise_clustering_f1(y_true, norm_preds)
    results["exact_string_baseline"] = {
        "display_name": "Exact String Match (Baseline)",
        "ari": round(float(adjusted_rand_score(y_true, norm_preds)), 4),
        "nmi": round(float(normalized_mutual_info_score(y_true, norm_preds)), 4),
        "pairwise_precision": p,
        "pairwise_recall": r,
        "pairwise_f1": f1,
        "clusters_found": len(set(norm_preds)),
        "reduction_pct": round((1.0 - len(set(norm_preds)) / len(texts)) * 100.0, 1),
        "cpu_ms_per_msg": round(ms_exact, 3),
    }

    # 2. TF-IDF lexical cosine clustering (best threshold sweep in [0.18, 0.35])
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    t0 = time.perf_counter()
    tfidf_mat = vec.fit_transform(texts).toarray().astype(np.float32)
    ms_tfidf = ((time.perf_counter() - t0) * 1000.0) / len(texts)

    best_tfidf = None
    for thr in (0.10, 0.14, 0.18, 0.22, 0.26, 0.30):
        preds, k_found, red = run_online_clustering(texts, tfidf_mat, threshold=thr)
        ari = adjusted_rand_score(y_true, preds)
        if best_tfidf is None or ari > best_tfidf[0]:
            best_tfidf = (ari, thr, preds, k_found, red)
    ari, thr, preds, k_found, red = best_tfidf
    p, r, f1 = pairwise_clustering_f1(y_true, preds)
    results["tfidf_cosine"] = {
        "display_name": f"TF-IDF Cosine (thr={thr})",
        "ari": round(float(ari), 4),
        "nmi": round(float(normalized_mutual_info_score(y_true, preds)), 4),
        "pairwise_precision": p,
        "pairwise_recall": r,
        "pairwise_f1": f1,
        "clusters_found": k_found,
        "reduction_pct": red,
        "cpu_ms_per_msg": round(ms_tfidf, 3),
    }

    # 3 & 4. MiniLM ONNX FP32 and ONNX INT8
    for key, backend, label in [
        ("minilm_onnx_fp32", "onnx_fp32", "all-MiniLM-L6-v2 (ONNX FP32)"),
        ("minilm_onnx_int8", "onnx_int8", "all-MiniLM-L6-v2 (ONNX INT8)"),
    ]:
        emb_model = QuantizedEmbeddingModel(backend=backend)
        # Warmup
        emb_model.encode(texts[:4])
        t0 = time.perf_counter()
        vecs_chunks = []
        for i in range(0, len(texts), 16):
            vecs_chunks.append(emb_model.encode(texts[i : i + 16]))
        vecs = np.vstack(vecs_chunks)
        ms_emb = ((time.perf_counter() - t0) * 1000.0) / len(texts)

        preds, k_found, red = run_online_clustering(texts, vecs, threshold=0.44)
        p, r, f1 = pairwise_clustering_f1(y_true, preds)
        results[key] = {
            "display_name": label,
            "backend_used": emb_model.backend_name,
            "threshold": 0.44,
            "ari": round(float(adjusted_rand_score(y_true, preds)), 4),
            "nmi": round(float(normalized_mutual_info_score(y_true, preds)), 4),
            "pairwise_precision": p,
            "pairwise_recall": r,
            "pairwise_f1": f1,
            "clusters_found": k_found,
            "reduction_pct": red,
            "cpu_ms_per_msg": round(ms_emb, 3),
            "throughput_msg_per_sec": round(1000.0 / max(ms_emb, 0.001), 1),
        }

    return {"dataset_size": len(rows), "true_clusters": 10, "methods": results}


def evaluate_intent_and_safety() -> Dict:
    rows = load_jsonl(DATA_DIR / "eval_intent_safety.jsonl")
    texts = [r["text"] for r in rows]
    y_intent = [r["intent"] for r in rows]
    y_tox = [bool(r["is_toxic"]) for r in rows]

    out: Dict[str, Dict] = {}
    for key, backend in [
        ("fallback_lexicon", "fallback"),
        ("onnx_int8_production", "onnx_int8"),
    ]:
        eng = EduQANLPEngine(backend=backend)
        eng.analyze_batch(texts[:4])  # warmup

        analyses = []
        t0 = time.perf_counter()
        for i in range(0, len(texts), 16):
            analyses.extend(eng.analyze_batch(texts[i : i + 16]))
        ms_msg = ((time.perf_counter() - t0) * 1000.0) / len(texts)

        pred_intent = [a.intent for a in analyses]
        pred_tox = [a.is_toxic for a in analyses]

        acc = accuracy_score(y_intent, pred_intent)
        macro_f1 = f1_score(y_intent, pred_intent, labels=INTENT_LABELS, average="macro", zero_division=0)
        per_cls = precision_recall_fscore_support(y_intent, pred_intent, labels=INTENT_LABELS, zero_division=0)
        tox_p, tox_r, tox_f1, _ = precision_recall_fscore_support(
            y_tox, pred_tox, average="binary", zero_division=0
        )

        out[key] = {
            "backend": eng.backend_summary,
            "intent_accuracy": round(float(acc), 4),
            "intent_macro_f1": round(float(macro_f1), 4),
            "per_class_f1": {lbl: round(float(v), 4) for lbl, v in zip(INTENT_LABELS, per_cls[2])},
            "toxicity_precision": round(float(tox_p), 4),
            "toxicity_recall": round(float(tox_r), 4),
            "toxicity_f1": round(float(tox_f1), 4),
            "cpu_ms_per_msg": round(ms_msg, 3),
            "throughput_msg_per_sec": round(1000.0 / max(ms_msg, 0.001), 1),
        }

    return {"dataset_size": len(rows), "models": out}


def generate_charts(cluster_res: Dict, export_meta: Dict) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FAFAF8",
            "axes.edgecolor": "#D6D3CC",
            "axes.labelcolor": "#44403C",
            "text.color": "#1C1917",
            "xtick.color": "#44403C",
            "ytick.color": "#57534E",
            "grid.color": "#E7E5E0",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    )

    # Chart 1: Semantic Question Clustering Quality (Light Academic Style)
    methods = list(cluster_res["methods"].keys())
    labels = [
        "Exact String\nMatch",
        "TF-IDF\nCosine",
        "MiniLM-L6-v2\n(ONNX FP32)",
        "MiniLM-L6-v2\n(ONNX INT8)",
    ]
    ari_vals = [cluster_res["methods"][m]["ari"] * 100 for m in methods]
    nmi_vals = [cluster_res["methods"][m]["nmi"] * 100 for m in methods]
    f1_vals = [cluster_res["methods"][m]["pairwise_f1"] * 100 for m in methods]

    x = np.arange(len(methods))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.0, 4.9), dpi=180)
    b1 = ax.bar(x - w, ari_vals, w, label="Adjusted Rand Index (ARI)", color="#0F766E")
    b2 = ax.bar(x, nmi_vals, w, label="Normalized Mutual Info (NMI)", color="#4338CA")
    b3 = ax.bar(x + w, f1_vals, w, label="Pairwise Duplicate F1", color="#D97706")

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                fontweight="bold",
                color="#1C1917",
            )

    ax.set_ylabel("Clustering Quality (%)")
    ax.set_title("Webinar & Lecture Question Deduplication Benchmark (N=100, 10 Themes)", fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(facecolor="#FFFFFF", edgecolor="#E7E5E0", loc="upper left")
    fig.tight_layout()
    fig.savefig(DOCS_DIR / "clustering_benchmark.png", dpi=180)
    plt.close(fig)

    # Chart 2: Green AI Efficiency (Unified Single-Pass MiniLM Footprint & CPU Latency)
    if export_meta:
        m_meta = export_meta.get("minilm_embedding", {})
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3), dpi=180)

        sizes = [m_meta.get("fp32_size_mb", 87), m_meta.get("int8_size_mb", 22)]
        ba = ax1.bar(["ONNX FP32", "ONNX INT8 (Green AI)"], sizes, color=["#94A3B8", "#0F766E"], width=0.46)
        for b in ba:
            ax1.annotate(
                f"{b.get_height():.1f} MB",
                xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontweight="bold",
                color="#1C1917",
            )
        ax1.set_ylabel("Disk / RAM Size (MB)")
        ax1.set_title(
            f"Unified Backbone Size ({m_meta.get('compression_ratio', 3.9):.2f}x Compression)",
            fontweight="bold",
        )
        ax1.set_ylim(0, max(sizes) * 1.24)
        ax1.grid(axis="y", linestyle="--", alpha=0.8)
        ax1.set_axisbelow(True)

        fp32_lat = cluster_res["methods"].get("minilm_onnx_fp32", {}).get("cpu_ms_per_msg", m_meta.get("fp32_ms_per_msg", 10))
        int8_lat = cluster_res["methods"].get("minilm_onnx_int8", {}).get("cpu_ms_per_msg", m_meta.get("int8_ms_per_msg", 5))
        bb = ax2.bar(
            ["ONNX FP32\n(CPU Batch=16)", "ONNX INT8\n(CPU Batch=16)"],
            [fp32_lat, int8_lat],
            color=["#D97706", "#4338CA"],
            width=0.46,
        )
        for b in bb:
            tp = 1000.0 / max(b.get_height(), 0.01)
            ax2.annotate(
                f"{b.get_height():.2f} ms/msg\n(~{tp:.0f} msg/s)",
                xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                fontweight="bold",
                color="#1C1917",
            )
        speedup = fp32_lat / max(int8_lat, 0.01)
        ax2.set_ylabel("CPU Latency (ms / message)")
        ax2.set_title(f"Zero-GPU Laptop Speed ({speedup:.2f}x Faster)", fontweight="bold")
        ax2.set_ylim(0, max(fp32_lat, int8_lat) * 1.32)
        ax2.grid(axis="y", linestyle="--", alpha=0.8)
        ax2.set_axisbelow(True)

        fig.suptitle(
            "Green AI Optimization: Single-Pass all-MiniLM-L6-v2 FP32 vs. Dynamic INT8 on CPU",
            fontsize=11.5,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(DOCS_DIR / "green_ai_efficiency.png", dpi=180)
        plt.close(fig)


def main() -> None:
    cluster_res = evaluate_clustering()
    intent_res = evaluate_intent_and_safety()

    meta_path = ROOT / "models" / "export_metadata.json"
    export_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    report = {
        "onnx_export_metadata": export_meta,
        "question_clustering_benchmark": cluster_res,
        "intent_and_safety_benchmark": intent_res,
    }
    out_json = BENCH_DIR / "evaluation_results.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    generate_charts(cluster_res, export_meta)

    print("\n=== 1. SEMANTIC QUESTION CLUSTERING BENCHMARK (N=100, True Clusters=10) ===")
    for m in cluster_res["methods"].values():
        print(
            f"{m['display_name']:<32} | ARI={m['ari']:.1%} | NMI={m['nmi']:.1%} "
            f"| PairF1={m['pairwise_f1']:.1%} | Clusters={m['clusters_found']:<3} "
            f"| {m['cpu_ms_per_msg']:.2f} ms/msg"
        )

    print("\n=== 2. EDUCATIONAL INTENT & ADVISORY SAFETY BENCHMARK (N=120) ===")
    for name, m in intent_res["models"].items():
        print(
            f"{name:<22} | IntentAcc={m['intent_accuracy']:.1%} | MacroF1={m['intent_macro_f1']:.1%} "
            f"| ToxF1={m['toxicity_f1']:.1%} | {m['cpu_ms_per_msg']:.2f} ms/msg"
        )

    print(f"\nSaved benchmark report -> {out_json}")
    print(f"Saved charts -> {DOCS_DIR / 'clustering_benchmark.png'} & {DOCS_DIR / 'green_ai_efficiency.png'}")


if __name__ == "__main__":
    main()
