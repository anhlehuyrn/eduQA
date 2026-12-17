"""Export & Dynamically Quantize Unified Green AI Backbone (all-MiniLM-L6-v2) to ONNX INT8.

Converts `sentence-transformers/all-MiniLM-L6-v2` (~87 MB FP32) into a single
dynamic INT8 ONNX model (~22 MB, ~3.9x compression) that powers BOTH:
  1. Semantic deduplication / clustering of paraphrased webinar & lecture questions
  2. Single-pass semantic toxicity & covert-hostility scoring (zero extra Transformer)

Supports fast multi-chunk HTTP Range downloads across HuggingFace & mirrors.

Usage:
    python scripts/export_onnx.py
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import List

import numpy as np
import onnxruntime as ort
import requests
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
HF_CACHE_DIR = MODELS_DIR / "_hf_downloads"
MINILM_ID = os.getenv("EMBEDDING_MODEL_ID", "sentence-transformers/all-MiniLM-L6-v2")
MAX_LEN = 96

# Ordered mirror list (prefer sources returning exact Content-Length + Range support)
MIRROR_URLS = [
    os.getenv("HF_ENDPOINT", "").rstrip("/"),
    "https://hf-mirror.com/{repo}/resolve/main/{file}",
    "https://huggingface.co/{repo}/resolve/main/{file}",
    "https://modelscope.cn/models/{repo}/resolve/master/{file}",
]


def _resolve_url(repo_id: str, filename: str, require_size: bool = False) -> tuple[str, int]:
    candidates: List[str] = []
    for tmpl in MIRROR_URLS:
        if not tmpl:
            continue
        if "{repo}" in tmpl:
            candidates.append(tmpl.format(repo=repo_id, file=filename))
        else:
            candidates.append(f"{tmpl}/{repo_id}/resolve/main/{filename}")

    fallback = None
    for url in candidates:
        try:
            r = requests.head(url, allow_redirects=True, timeout=15)
            if r.status_code == 200:
                size = int(r.headers.get("content-length", "0") or 0)
                if size > 0 or not require_size:
                    return r.url, size
                if fallback is None:
                    fallback = (r.url, size)
        except Exception:
            continue
    if fallback is not None:
        return fallback
    raise RuntimeError(f"Could not locate {repo_id}/{filename} on any mirror.")


def _download_chunk(url: str, start: int, end: int, part_path: Path) -> None:
    expected = end - start + 1
    if part_path.exists() and part_path.stat().st_size == expected:
        return
    for attempt in range(1, 6):
        existing = part_path.stat().st_size if part_path.exists() else 0
        if existing >= expected:
            return
        req_start = start + existing
        try:
            with requests.get(
                url,
                headers={"Range": f"bytes={req_start}-{end}"},
                stream=True,
                timeout=35,
            ) as r:
                r.raise_for_status()
                mode = "ab" if (existing > 0 and r.status_code == 206) else "wb"
                with open(part_path, mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 128):
                        if chunk:
                            f.write(chunk)
            if part_path.stat().st_size >= expected:
                return
        except Exception as exc:
            print(f"    Chunk {start}-{end} retry {attempt}/5 ({exc})")
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"Chunk {start}-{end} failed after retries.")


def _fast_download(repo_id: str, filename: str, dest: Path, required: bool = True) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    is_weight = filename.endswith((".safetensors", ".bin"))
    if dest.exists() and not is_weight and dest.stat().st_size > 0:
        return True
    try:
        url, total_size = _resolve_url(repo_id, filename, require_size=is_weight)
    except Exception:
        if required:
            raise
        return False

    if dest.exists() and total_size > 0 and dest.stat().st_size == total_size:
        return True

    # Small files: single request
    if total_size == 0 or total_size < 4 * 1024 * 1024:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        dest.write_bytes(r.content)
        return True

    # Large weight file: 8 parallel HTTP Range chunks
    print(f"    Downloading {filename} ({total_size / (1024 * 1024):.1f} MB) with 8 parallel streams...")
    n_chunks = 8
    chunk_size = (total_size + n_chunks - 1) // n_chunks
    parts: List[tuple[int, int, Path]] = []
    for i in range(n_chunks):
        s = i * chunk_size
        e = min(total_size - 1, s + chunk_size - 1)
        if s <= e:
            parts.append((s, e, dest.with_suffix(f".chunk{i}")))

    t0 = time.perf_counter()
    done_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_chunks) as ex:
        futs = [ex.submit(_download_chunk, url, s, e, p) for s, e, p in parts]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
            done_count += 1
            print(f"    Chunk {done_count}/{len(parts)} complete ({time.perf_counter() - t0:.1f}s)")

    # Assemble cleanly
    tmp_full = dest.with_suffix(".assembled")
    with open(tmp_full, "wb") as out:
        for _, _, p in parts:
            out.write(p.read_bytes())
    os.replace(tmp_full, dest)
    for _, _, p in parts:
        p.unlink(missing_ok=True)
    # Clean stale single-stream partial file if any
    dest.with_suffix(dest.suffix + ".part").unlink(missing_ok=True)

    elapsed = time.perf_counter() - t0
    print(f"    Finished {filename} in {elapsed:.1f}s ({(total_size / (1024 * 1024)) / max(elapsed, 0.1):.2f} MB/s)")
    return True


def _ensure_local_hf_repo(repo_id: str) -> Path:
    local_dir = HF_CACHE_DIR / repo_id.replace("/", "__")
    local_dir.mkdir(parents=True, exist_ok=True)
    if (local_dir / "config.json").exists() and (local_dir / "model.safetensors").exists():
        return local_dir
    _fast_download(repo_id, "config.json", local_dir / "config.json", required=True)
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.txt", "special_tokens_map.json"):
        _fast_download(repo_id, f, local_dir / f, required=False)
    if not (local_dir / "model.safetensors").exists():
        _fast_download(repo_id, "model.safetensors", local_dir / "model.safetensors", required=True)
    return local_dir


class _BertOnnxWrapper(torch.nn.Module):
    """Explicit keyword wrapper for clean ONNX tracing across transformers v4/v5."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        return out.last_hidden_state


def _mean_pool_norm(token_embs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mask[:, :, np.newaxis].astype(np.float32)
    pooled = np.sum(token_embs * m, axis=1) / np.maximum(np.sum(m, axis=1), 1e-9)
    norms = np.maximum(np.linalg.norm(pooled, axis=-1, keepdims=True), 1e-12)
    return pooled / norms


def export_minilm() -> dict:
    out_dir = MODELS_DIR / "minilm_onnx_int8"
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "model_fp32.onnx"
    int8_path = out_dir / "model_int8.onnx"

    print(f"[1/4] Fetching & loading {MINILM_ID}...")
    local_repo = _ensure_local_hf_repo(MINILM_ID)
    tokenizer = AutoTokenizer.from_pretrained(str(local_repo), local_files_only=True)
    model = AutoModel.from_pretrained(
        str(local_repo), local_files_only=True, attn_implementation="eager"
    )
    model.eval()
    tokenizer.save_pretrained(str(out_dir))

    print(f"[2/4] Exporting FP32 ONNX -> {fp32_path}")
    dummy = tokenizer(
        ["Will the slides be shared after the webinar?", "Can we download the deck?"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt",
    )
    wrapper = _BertOnnxWrapper(model)
    wrapper.eval()

    # Export & quantize in a pure-ASCII temp directory so C++ ONNX shape
    # inference works reliably even when the project lives in a Unicode folder.
    with tempfile.TemporaryDirectory(prefix="eduqa_onnx_") as tmp_dir:
        tmp_fp32 = Path(tmp_dir) / "model_fp32.onnx"
        tmp_int8 = Path(tmp_dir) / "model_int8.onnx"
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (dummy["input_ids"], dummy["attention_mask"]),
                str(tmp_fp32),
                input_names=["input_ids", "attention_mask"],
                output_names=["last_hidden_state"],
                dynamic_axes={
                    "input_ids": {0: "batch_size", 1: "seq_len"},
                    "attention_mask": {0: "batch_size", 1: "seq_len"},
                    "last_hidden_state": {0: "batch_size", 1: "seq_len"},
                },
                opset_version=14,
                do_constant_folding=True,
                dynamo=False,
            )

        print(f"[3/4] Quantizing FP32 -> INT8 (Green AI CPU optimization) -> {int8_path}")
        quantize_dynamic(
            model_input=str(tmp_fp32),
            model_output=str(tmp_int8),
            weight_type=QuantType.QUInt8,
        )
        shutil.copy2(tmp_fp32, fp32_path)
        shutil.copy2(tmp_int8, int8_path)

    print("[4/4] Benchmarking FP32 vs INT8 embedding fidelity & CPU speed...")
    probes = [
        "Will the recording and slides be shared after the session?",
        "Can we download the presentation deck once the talk ends?",
        "Is IELTS mandatory if my degree is taught in English?",
        "Why do we divide the dot product by sqrt(d_k) in self-attention?",
        "Do we need a GPU to run this model on a laptop?",
        "How many works can we include in the skills portfolio?",
        "This speaker is completely incompetent and wasting everyone's time.",
        "Thank you for such a clear and helpful explanation!",
    ]
    enc = tokenizer(probes, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="np")
    inputs = {
        "input_ids": enc["input_ids"].astype(np.int64),
        "attention_mask": enc["attention_mask"].astype(np.int64),
    }

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(4, os.cpu_count() or 2)
    sess_fp32 = ort.InferenceSession(str(fp32_path), sess_options=opts, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), sess_options=opts, providers=["CPUExecutionProvider"])

    v_fp32 = _mean_pool_norm(sess_fp32.run(None, inputs)[0], inputs["attention_mask"])
    v_int8 = _mean_pool_norm(sess_int8.run(None, inputs)[0], inputs["attention_mask"])
    mean_cos = float(np.mean(np.sum(v_fp32 * v_int8, axis=-1)))

    t0 = time.perf_counter()
    for _ in range(20):
        sess_fp32.run(None, inputs)
    fp32_ms = ((time.perf_counter() - t0) / 20) * 1000.0 / len(probes)

    t0 = time.perf_counter()
    for _ in range(20):
        sess_int8.run(None, inputs)
    int8_ms = ((time.perf_counter() - t0) / 20) * 1000.0 / len(probes)

    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    int8_mb = int8_path.stat().st_size / (1024 * 1024)

    return {
        "model_id": MINILM_ID,
        "fp32_size_mb": round(fp32_mb, 2),
        "int8_size_mb": round(int8_mb, 2),
        "compression_ratio": round(fp32_mb / max(int8_mb, 0.01), 2),
        "fp32_ms_per_msg": round(fp32_ms, 2),
        "int8_ms_per_msg": round(int8_ms, 2),
        "speedup_ratio": round(fp32_ms / max(int8_ms, 0.01), 2),
        "fp32_vs_int8_cosine_fidelity": round(mean_cos, 4),
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    minilm_meta = export_minilm()

    summary = {
        "architecture": "Unified Single-Pass MiniLM-L6-v2 ONNX INT8 (Q&A Clustering + Semantic Safety)",
        "minilm_embedding": minilm_meta,
    }
    meta_path = MODELS_DIR / "export_metadata.json"
    meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== ONNX EXPORT & QUANTIZATION SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
