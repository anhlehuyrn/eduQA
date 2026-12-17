# EduQA Pulse — Privacy-Preserving Real-Time Q&A Clustering & Community Monitor for YouTube & Zoom

![Status](https://img.shields.io/badge/Status-Verified-22c55e)
![Python](https://img.shields.io/badge/Python-3.9%20to%203.13-38bdf8)
![GreenAI](https://img.shields.io/badge/Green%20AI-MiniLM%20ONNX%20INT8%20(21.8%20MB)-a78bfa)
![CPU](https://img.shields.io/badge/Hardware-Zero%20GPU%20(CPU%20Only)-f59e0b)
![Privacy](https://img.shields.io/badge/Privacy-GDPR%20Pseudonymized%20(HMAC--SHA256)-10b981)

A lightweight, privacy-first assistant for **independent YouTube educators, student clubs, and online webinar speakers**. When hundreds of learners post paraphrased versions of the same question in fast-moving YouTube chats, lecture comment sections, or Zoom webinars, speakers quickly get overwhelmed while legitimate questions get buried under spam.

**EduQA Pulse** runs a single **21.8 MB ONNX INT8** Transformer (`all-MiniLM-L6-v2`) locally on a standard laptop CPU (**~288 msgs/sec**, zero GPU or paid API fees) to:
1. **Deduplicate & Rank Paraphrased Questions:** Merges repeated questions (e.g., *"Will slides be shared?"* and *"Can we download the presentation deck?"*) into prioritized FAQ cards with a **Human-in-the-Loop `Mark Answered ✓`** speaker workflow.
2. **Surface Lecture Confusion Hotspots:** Extracts video timestamps (e.g., `12:40`, `12:52`) from YouTube lecture comments to visualize where students get stuck most often.
3. **Filter Spam & Hostility Without Auto-Banning:** Separates crypto/scam bots and hostile comments into advisory alerts so educators stay in control.
4. **Protect Learner Privacy by Design:** Hashes YouTube channel IDs and Zoom display names into irreversible deployment-salted `HMAC-SHA256` pseudonyms (`anon_<8-hex>`) and scrubs emails, phone numbers, and contact handles at ingestion.

---

## Architecture

```mermaid
flowchart LR
    subgraph Sources ["1. Multi-Source Privacy Ingestion (sources.py + privacy.py)"]
        YT["YouTube Video Comments<br/>& Live Chat"] --> PR["HMAC-SHA256 Hash<br/>+ International PII Scrub"]
        ZM["Zoom Saved Chat (.txt Watcher)<br/>& Webinar Q&A (.csv)"] --> PR
        RP["Offline Replay Demos<br/>(Webinar + Lecture)"] --> PR
    end

    subgraph Engine ["2. Single-Pass Green AI CPU Engine (nlp_engine.py)"]
        PR --> Q["Thread-Safe Micro-Batch Queue<br/>(+ Optional Apache Kafka Mirror)"]
        Q --> ML["all-MiniLM-L6-v2 (ONNX INT8 · 21.8 MB)<br/>Single CPU Forward Pass (~3.5 ms/msg)"]
        ML --> CL["OnlineQuestionClusterer<br/>Cosine Threshold 0.44 · Priority Ranking"]
        ML --> SF["Contrastive Semantic Safety<br/>+ Spam Bot & Intent Classifier"]
        SF --> TS["Timestamp Hotspot Aggregator<br/>& Z-Score / FAQ Surge Alerts"]
    end

    subgraph UI ["3. Persistence & Speaker Dashboard (storage.py + app.py)"]
        CL --> DB[("SQLite WAL Store<br/>eduqa_pulse.db")]
        TS --> DB
        DB --> API["Flask API + Markdown FAQ Export"]
        API --> DASH["Educator Dashboard (ECharts)<br/>Ranked FAQs · Mark Answered · Hotspots"]
    end
```

---

## Quantitative Benchmarks (Reproducible on CPU)

### 1. Semantic Question Deduplication (`data/eval_questions_clusters.jsonl`, N = 100 paraphrased questions across 10 themes)

| Method | ARI | NMI | Pairwise Precision | Pairwise Recall | Pairwise F1 | Clusters Found (True=10) | Load Reduction | CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exact String Match (Baseline) | 0.0% | 66.7% | 0.0% | 0.0% | 0.0% | 100 | 0.0% | 0.01 ms |
| TF-IDF Cosine (tuned `thr=0.10`) | 39.1% | 76.0% | 93.8% | 26.7% | 41.5% | 45 | 55.0% | 0.10 ms |
| `all-MiniLM-L6-v2` (ONNX FP32, `thr=0.44`) | 85.4% | 92.2% | **100.0%** | 76.2% | 86.5% | 20 | 80.0% | 4.54 ms |
| **`all-MiniLM-L6-v2` (ONNX INT8, `thr=0.44`)** | **85.2%** | **92.1%** | **100.0%** | **76.0%** | **86.4%** | **20** | **80.0%** | **3.46 ms** |

- **Precision-First Design (`thr=0.44`):** Chosen intentionally to achieve **100.0% Pairwise Precision** (zero accidental merging of distinct learner questions) while still reducing raw speaker question volume by **80.0%** (and **56%–58%** on realistic short webinar/Zoom chat sessions).
- **Green AI Footprint:** Dynamic INT8 quantization compresses `all-MiniLM-L6-v2` by **3.95x** (`86.21 MB` → **`21.84 MB`**), runs **1.31x faster on CPU** (`3.46 ms/msg`, **~289 msgs/sec**, zero GPU), and keeps **0.9802** cosine fidelity with FP32.

### 2. Educational Intent & Advisory Safety (`data/eval_intent_safety.jsonl`, N = 120 balanced messages)

| Configuration | 4-Class Intent Acc | 4-Class Macro-F1 | Toxicity Precision | Toxicity Recall | Toxicity F1 | CPU Speed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Lexicon + Regex Fallback | 96.7% | 96.7% | 100.0% | 73.3% | 84.6% | 0.27 ms |
| **Unified MiniLM ONNX INT8 (Single-Pass)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **3.47 ms** |

Reusing the same MiniLM embedding for contrastive semantic hostility scoring catches covert harassment without loading a second neural network (**+15.4 points Toxicity F1** over keyword matching alone).

![Semantic Question Clustering Benchmark](docs/clustering_benchmark.png)
![Green AI CPU Efficiency](docs/green_ai_efficiency.png)

---

## Quick Start

### 1. Local Run (Zero API Keys Required — Works Offline Out of the Box)

```bash
# 1. Install core dependencies
pip install -r requirements.txt

# 2. (One-time, if models/minilm_onnx_int8/model_int8.onnx is not present)
python scripts/export_onnx.py

# 3. Launch Educator & Webinar Speaker Dashboard
python app.py
```

Open **[http://localhost:8080](http://localhost:8080)** in your browser:
- **Webinar Q&A Demo:** Streams anonymized repeated webinar questions so you can watch semantic merging live and click **Mark Answered ✓**.
- **YouTube Lecture Demo:** Streams anonymized lecture comments with video timestamps (`04:15`, `12:40`, `26:10`) to populate the **Lecture Confusion Hotspots** chart.
- **Try Sample Zoom Webinar Chat / Zoom Chat (`.txt` / `.csv`):** Upload a saved Zoom `meeting_saved_chat.txt` or Q&A `.csv`, paste chat lines, or point to your local Zoom auto-save file for live tailing.
- **Export FAQ (`.md`):** Download a clean, pseudonymized post-session Q&A summary in Markdown.

### 2. Connecting Live YouTube Videos or Livestreams

Copy `.env.example` to `.env` and add a free **YouTube Data API v3** key (`YOUTUBE_API_KEY=...`), OR install the optional zero-key adapters:
```bash
pip install youtube-comment-downloader pytchat
```
Then paste any YouTube video or livestream URL into the top input bar on the dashboard.

### 3. Reproducing Benchmarks & End-to-End Verification

```bash
python scripts/build_datasets.py   # Rebuild anonymized demos & evaluation benchmarks
python scripts/evaluate_models.py  # Run clustering + intent/safety benchmarks & charts
python scripts/verify_e2e.py       # Run full integration test (Privacy + ONNX + Zoom + SQLite + Flask)
```

---

## Project Structure

```text
eduqa-pulse/
├── app.py                   # Flask API server & Educator/Speaker dashboard routes
├── pipeline.py              # Thread-safe micro-batching, live state & FAQ Markdown export
├── sources.py               # Adapters: YouTube Comments, YouTube Live, Zoom .txt/.csv watcher, Replay
├── nlp_engine.py            # Single-pass MiniLM ONNX INT8 engine, clustering, hotspots & HIL alerts
├── privacy.py               # GDPR-aligned salted HMAC-SHA256 pseudonymization & PII scrubbing
├── storage.py               # ACID SQLite WAL persistence for history, alerts & answered FAQs
├── templates/index.html     # XSS-safe ECharts Educator & Webinar Speaker Dashboard
├── data/                    # Anonymized webinar/lecture replays, Zoom sample & eval benchmarks
├── scripts/                 # Dataset builder, ONNX INT8 exporter, benchmark suite & E2E verifier
├── benchmarks/              # Machine-readable evaluation_results.json
├── docs/                    # clustering_benchmark.png & green_ai_efficiency.png
├── Dockerfile               # Lightweight Python 3.11 container
├── docker-compose.yml       # Optional Kafka + EduQA Pulse deployment
└── PORTFOLIO_AISS.md        # Self-contained Erasmus Mundus AISS portfolio case study
```

---

## Ethical Considerations & Honest Limitations

- **Advisory Human-in-the-Loop Moderation:** Spam and toxicity flags isolate noisy messages from the speaker's FAQ queue and surface advisory alerts, but never auto-delete comments or ban viewers.
- **Zoom Platform Boundaries:** Zoom restricts third-party live chat APIs for individual hosts; EduQA Pulse therefore respects Zoom's security model by reading host-saved `meeting_saved_chat.txt` files or Q&A CSV exports locally and hashing attendee names before processing.
- **English-Focused Evaluation & Benchmark Scope:** Current evaluation benchmarks (N = 100 questions; N = 120 intent/safety messages) are curated English educational datasets labeled by a single annotator. Production classroom deployment would benefit from swapping in a multilingual MiniLM model (`paraphrase-multilingual-MiniLM-L12-v2`) and co-designing cluster thresholds with real teachers and student moderators.
