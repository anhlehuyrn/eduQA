# AISS Erasmus Mundus Skills Portfolio Case Study

> **Packaging Note for AISS Submission:** Per official AISS guidelines (up to 5 self-contained works, understandable directly from the PDF), Sections 1 to 6 below can be exported into 2 formatted pages alongside `docs/clustering_benchmark.png`, `docs/green_ai_efficiency.png`, and one 16:9 screenshot of the live dashboard at `http://localhost:8080`. Freeze the GitHub repository once submitted.

---

## Project Title
**EduQA Pulse: Privacy-Preserving Real-Time Q&A Clustering & Community Monitor for YouTube and Zoom**
*A Zero-GPU (21.8 MB ONNX INT8), GDPR-Aligned Assistant Helping Independent Educators and Webinar Speakers Hear Every Learner*

| Attribute | Details |
| :--- | :--- |
| **Role & Authorship** | **Sole Author & Developer (100% Individual Project):** Problem Framing, Multi-Source Ingestion, Single-Pass ONNX INT8 Optimization, Semantic Clustering, Evaluation, Privacy Engineering, and Speaker UI |
| **Origin & Evolution** | Evolved from an individual Big Data Systems coursework prototype (real-time Bilibili danmaku monitor at SUSTech) into an educator-focused open-source tool for English YouTube lectures and Zoom webinars |
| **AISS Thematic Fit** | Sustainable Digital Societies (SDG 4 Quality Education), Frugal / Green AI (21.8 MB CPU-Only ONNX INT8), Privacy-by-Design (GDPR), Human-in-the-Loop Design |
| **Core Tech Stack** | Python, ONNX Runtime (INT8), `all-MiniLM-L6-v2`, Flask, ECharts, SQLite (WAL), YouTube Data API v3, Zoom Chat Watcher, Optional Apache Kafka & Docker |

---

## 1. Short Summary
During online webinars and self-learning YouTube lectures, dozens of students frequently ask the exact same question using different phrasing (e.g., *"Will slides be shared?"*, *"Can we download the presentation deck?"*, *"Where can I rewatch this?"*). Solo teachers, student organizations, and volunteer speakers without paid enterprise moderation software (such as Slido) or large TA teams quickly lose track of genuine learner doubts amid scrolling chat and bot spam.

**EduQA Pulse** addresses this everyday educational bottleneck using a single **21.8 MB quantized ONNX INT8** model (`all-MiniLM-L6-v2`) running locally on a standard laptop CPU (**~288 msgs/sec**, zero GPU or paid API fees). It automatically merges paraphrased learner questions into prioritized FAQ cards with a **Mark Answered ✓** speaker workflow, highlights **YouTube lecture timestamps** (e.g., `12:40`) where learners repeatedly get confused, filters scam/toxic noise into advisory alerts, and anonymizes all learner identities via salted `HMAC-SHA256` at ingestion.

---

## 2. Background, Context & Alignment with AISS
This project grew directly out of two student experiences: building a Chinese livestream analytics pipeline in my Big Data Systems course (MIS300), and noticing as an international student attending online webinars and YouTube tutorials how often important questions go unanswered simply because speakers cannot keep up with repeated chat messages.

Rather than chasing large cloud LLMs, I designed EduQA Pulse around three practical dimensions of sustainability aligned with **Artificial Intelligence for Sustainable Societies (AISS)**:
- **Equitable Access to Free Education (SDG 4):** Independent YouTube teachers and student-run webinars broaden free learning globally, yet suffer from moderator overload. Consolidating duplicate questions helps small educators sustain interactive teaching without burnout.
- **Frugal / Green AI (Economic & Environmental Sustainability):** Running a single **21.8 MB ONNX INT8** model on a normal laptop CPU eliminates both GPU energy overhead and recurring cloud API bills, keeping the tool free and maintainable for resource-constrained educators.
- **Privacy & Learner Agency (GDPR & Human-in-the-Loop):** Students—especially shy or younger learners—deserve safe spaces to ask questions without having their usernames logged or profiled. Pseudonymizing Zoom names and YouTube channel IDs into irreversible `anon_<8-hex>` tokens, scrubbing PII (emails, phones, handles), and keeping moderation strictly **advisory** (no automatic bans) ensures technology supports rather than overrides human teachers.

---

## 3. System Design & Key Engineering Decisions
1. **Multi-Source Privacy Boundary (`sources.py`, `privacy.py`):** Unifies **YouTube Video Comments**, **YouTube Live Chat**, **Zoom Saved Chat (`.txt` live file watcher & Q&A `.csv` upload)**, and **Offline Replay Demos** into one standardized schema. Raw usernames and Zoom display names are hashed immediately using deployment-salted `HMAC-SHA256`, while regex scrubbers redact personal contact details without mangling lecture timestamps (`12:40`).
2. **Unified Single-Pass Green AI Backbone (`nlp_engine.py`, `scripts/export_onnx.py`):** Instead of running separate Transformers for clustering and safety (which doubles RAM and CPU load), EduQA Pulse quantizes `all-MiniLM-L6-v2` from FP32 (**86.21 MB**) to dynamic ONNX INT8 (**21.84 MB**, **3.95x compression**) and reuses the same 384-dim unit embedding for both **online cosine-similarity question clustering** and **contrastive semantic toxicity scoring**.
3. **Precision-First Online Deduplication (`OnlineQuestionClusterer`):** In educational Q&A, accidentally merging two distinct student questions is more harmful than showing two related cards. Threshold calibration across `[0.36, 0.56]` led to selecting cosine threshold `0.44`, achieving **100.0% Pairwise Precision** (zero false merges) while consolidating **80.0%** of repeated questions on the benchmark (and **56%–58%** on realistic short webinar/Zoom chat sessions).
4. **Educator-Centered Dashboard & Persistence (`app.py`, `storage.py`, `templates/index.html`):** Renders live ranked FAQ cards (showing merged paraphrases transparently), **Lecture Timestamp Confusion Hotspots**, XSS-safe anonymized chat logs, one-click **Mark Answered ✓** toggles persisted in ACID SQLite WAL, and **Export FAQ (`.md`)** for post-session distribution.

---

## 4. Quantitative Evaluation & Green AI Efficiency

### Semantic Question Deduplication Benchmark (N = 100 Paraphrased Questions, 10 Themes)

| Method | ARI | NMI | Pairwise Precision | Pairwise Recall | Pairwise F1 | Load Reduction | CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exact String Match (Baseline) | 0.0% | 66.7% | 0.0% | 0.0% | 0.0% | 0.0% | 0.01 ms |
| TF-IDF Cosine (tuned `thr=0.10`) | 39.1% | 76.0% | 93.8% | 26.7% | 41.5% | 55.0% | 0.10 ms |
| `all-MiniLM-L6-v2` (ONNX FP32) | 85.4% | 92.2% | 100.0% | 76.2% | 86.5% | 80.0% | 4.54 ms |
| **`all-MiniLM-L6-v2` (ONNX INT8)** | **85.2%** | **92.1%** | **100.0%** | **76.0%** | **86.4%** | **80.0%** | **3.46 ms** |

### Educational Intent & Advisory Safety Benchmark (N = 120 Balanced Messages)
- **4-Class Intent (`Question`, `Confusion`, `Feedback`, `Spam_Toxic`):** Improved from **96.7%** Macro-F1 (lexicon fallback) to **100.0%** Macro-F1 with the unified MiniLM ONNX INT8 engine (`3.47 ms/msg`, **~288 msgs/sec** on CPU).
- **Covert Toxicity Detection:** Contrastive semantic scoring raised Toxicity F1 from **84.6%** (73.3% recall on keyword matching) to **100.0%** without loading a second neural network.
- **Quantization Fidelity:** Dynamic INT8 retained **0.9802** cosine similarity against FP32 embeddings while shrinking model size **3.95x** (`86.21 MB` → `21.84 MB`).

*(Include figures: `docs/clustering_benchmark.png`, `docs/green_ai_efficiency.png`, and a live dashboard screenshot showing clustered FAQs & Lecture Timestamp Hotspots.)*

---

## 5. Skill Set Demonstrated & Personal Contribution
As the **sole creator**, I personally designed, implemented, benchmarked, and verified every layer:
- **Applied NLP & Green AI Optimization:** PyTorch-to-ONNX export, dynamic INT8 quantization, threshold calibration trade-off analysis, incremental centroid clustering, and single-pass contrastive safety scoring.
- **Data Engineering & Privacy-by-Design:** Multi-source ingestion adapters (YouTube Data API v3, Zoom chat log parser & file watcher, offline replay), `HMAC-SHA256` pseudonymization, PII redaction, thread-safe micro-batching, optional Kafka mirroring, and SQLite WAL persistence.
- **Human-Centered Interaction & Verification:** Designed the speaker-facing ECharts dashboard (`Mark Answered`, transparent paraphrase lists, lecture confusion timeline, Markdown FAQ export) and automated end-to-end verification (`scripts/verify_e2e.py`).

---

## 6. Ethical Reflection & Honest Limitations
- **Respecting Platform & Consent Boundaries:** Rather than attempting brittle scraping of private Zoom live meetings, EduQA Pulse works with host-saved chat files and hashes names locally—demonstrating that useful analytics do not require invasive data collection.
- **Single-Annotator English Benchmarks:** The evaluation datasets (N = 100 clustering; N = 120 intent/safety) were constructed and labeled by one annotator in English. Extending this prototype for real classrooms requires multi-annotator validation, multilingual embeddings (e.g., `paraphrase-multilingual-MiniLM-L12-v2`), and **participatory co-design** with actual teachers and learners to refine alert thresholds and UI ergonomics—methods I look forward to practicing rigorously during the AISS programme.
