"""Build anonymized replay demos, Zoom sample log, and quantitative benchmarks.

Generates:
  - data/replay_webinar.jsonl          : 44-msg Zoom/YouTube Live webinar Q&A replay
  - data/replay_lecture.jsonl          : 44-msg YouTube lecture comments with timestamps
  - data/sample_zoom_chat.txt          : Realistic Zoom `meeting_saved_chat.txt` sample
  - data/eval_questions_clusters.jsonl : 100 paraphrased learner questions (10 themes x 10)
  - data/eval_intent_safety.jsonl      : 120 labeled educational chat messages (4 intents + toxicity)
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_replay_webinar() -> None:
    rows = [
        {"user_hash": "anon_1a2b3c4d", "content": "Hello everyone! Excited for today's open webinar.", "delay_sec": 0.25},
        {"user_hash": "anon_2b3c4d5e", "content": "Will the recording and slides be shared after the session?", "delay_sec": 0.30},
        {"user_hash": "anon_3c4d5e6f", "content": "Quick question: do we get a certificate of attendance for joining today?", "delay_sec": 0.30},
        {"user_hash": "anon_4d5e6f7a", "content": "Can we download the presentation deck once the talk ends?", "delay_sec": 0.30},
        {"user_hash": "anon_5e6f7a8b", "content": "Where can I rewatch this webinar later if I miss the end?", "delay_sec": 0.28},
        {"user_hash": "anon_6f7a8b9c", "content": "Thank you for organizing such an accessible session!", "delay_sec": 0.25},
        {"user_hash": "anon_7a8b9c0d", "content": "Is IELTS mandatory if my undergraduate degree was taught fully in English?", "delay_sec": 0.35},
        {"user_hash": "anon_8b9c0d1e", "content": "Do we need a GPU to run the open-source demo code on our laptops?", "delay_sec": 0.35},
        {"user_hash": "anon_9c0d1e2f", "content": "Sorry, the audio is cutting out slightly on my end.", "delay_sec": 0.30},
        {"user_hash": "anon_0d1e2f3a", "content": "Will attendees receive a participation certificate by email?", "delay_sec": 0.30},
        {"user_hash": "anon_1e2f3a4b", "content": "Are the slides going to be uploaded anywhere for us?", "delay_sec": 0.28},
        {"user_hash": "anon_2f3a4b5c", "content": "What is the maximum number of projects we can include in the skills portfolio?", "delay_sec": 0.35},
        {"user_hash": "anon_3a4b5c6d", "content": "Check out my channel! Earn $500 daily with crypto trading signal DM me on WhatsApp +12345678901", "delay_sec": 0.25},
        {"user_hash": "anon_4b5c6d7e", "content": "If my bachelor program is in English, can I waive the IELTS test?", "delay_sec": 0.35},
        {"user_hash": "anon_5c6d7e8f", "content": "Can this model run locally on a normal CPU laptop without a graphics card?", "delay_sec": 0.30},
        {"user_hash": "anon_6d7e8f9a", "content": "Great explanation so far, crystal clear!", "delay_sec": 0.25},
        {"user_hash": "anon_7e8f9a0b", "content": "How many works are allowed inside the portfolio PDF?", "delay_sec": 0.35},
        {"user_hash": "anon_8f9a0b1c", "content": "Will this session be recorded and posted on YouTube?", "delay_sec": 0.28},
        {"user_hash": "anon_9a0b1c2d", "content": "Do you provide certificates for attending live?", "delay_sec": 0.30},
        {"user_hash": "anon_0b1c2d3e", "content": "What is the final application deadline for scholarship applicants?", "delay_sec": 0.35},
        {"user_hash": "anon_1c2d3e4f", "content": "This speaker is a useless idiot, stop wasting everyone's time!", "delay_sec": 0.25},
        {"user_hash": "anon_2d3e4f5a", "content": "Does the English proficiency waiver apply if my university teaches in English?", "delay_sec": 0.35},
        {"user_hash": "anon_3e4f5a6b", "content": "Can I run the notebook on an old ThinkPad with only CPU?", "delay_sec": 0.30},
        {"user_hash": "anon_4f5a6b7c", "content": "When do scholarship applications close this year?", "delay_sec": 0.35},
        {"user_hash": "anon_5a6b7c8d", "content": "Invest with Prof. Marcus BTC forex passive income 100% legit profit!", "delay_sec": 0.25},
        {"user_hash": "anon_6b7c8d9e", "content": "Really appreciate how practical these examples are.", "delay_sec": 0.28},
        {"user_hash": "anon_7c8d9e0f", "content": "Please share the slide deck link after the Q&A!", "delay_sec": 0.30},
        {"user_hash": "anon_8d9e0f1a", "content": "How many projects should we put in our portfolio submission?", "delay_sec": 0.35},
        {"user_hash": "anon_9e0f1a2b", "content": "Is there a certificate for webinar participants?", "delay_sec": 0.30},
        {"user_hash": "anon_0f1a2b3c", "content": "When is the last day to submit all application documents?", "delay_sec": 0.35},
        {"user_hash": "anon_1a2b3c4e", "content": "Audio is back to normal now, thanks!", "delay_sec": 0.25},
        {"user_hash": "anon_2b3c4d5f", "content": "Does the portfolio need to contain only AI coding projects, or also design/community work?", "delay_sec": 0.35},
        {"user_hash": "anon_3c4d5e6a", "content": "Do all portfolio items have to be strictly machine learning code?", "delay_sec": 0.35},
        {"user_hash": "anon_4d5e6f7b", "content": "Is the GitHub code open-source and free to reuse for students?", "delay_sec": 0.35},
        {"user_hash": "anon_5e6f7a8c", "content": "Where can I find the GitHub repository link for the live demo?", "delay_sec": 0.35},
        {"user_hash": "anon_6f7a8b9d", "content": "Will the recording link be emailed to registered attendees?", "delay_sec": 0.30},
        {"user_hash": "anon_7a8b9c0e", "content": "I got lost on the privacy hashing slide, could you explain HMAC briefly?", "delay_sec": 0.35},
        {"user_hash": "anon_8b9c0d1f", "content": "Why do you use salted HMAC-SHA256 instead of plain SHA-256 for anonymizing usernames?", "delay_sec": 0.35},
        {"user_hash": "anon_9c0d1e2a", "content": "Sub4sub check out my channel free nitro giveaways click my profile!", "delay_sec": 0.25},
        {"user_hash": "anon_0d1e2f3b", "content": "Can final-year students apply before receiving their official graduation diploma?", "delay_sec": 0.35},
        {"user_hash": "anon_1e2f3a4c", "content": "I graduate next June—can I submit my current transcript first and send the diploma later?", "delay_sec": 0.35},
        {"user_hash": "anon_2f3a4b5d", "content": "This webinar answered so many doubts, thank you!", "delay_sec": 0.25},
    ]
    write_jsonl(DATA_DIR / "replay_webinar.jsonl", rows)


def build_replay_lecture() -> None:
    rows = [
        {"user_hash": "anon_a101b202", "content": "Best tutorial on backpropagation and attention I have seen all semester, thank you!", "likes": 48, "delay_sec": 0.22},
        {"user_hash": "anon_a102b203", "content": "At 04:15 why do we apply the chain rule backwards instead of computing derivatives forward?", "likes": 31, "delay_sec": 0.25},
        {"user_hash": "anon_a103b204", "content": "Wait I got totally lost at 12:40—why do we divide the dot product by sqrt(d_k)?", "likes": 85, "delay_sec": 0.25},
        {"user_hash": "anon_a104b205", "content": "Could you clarify 12:45? What happens to softmax gradients if we skip scaling by square root of d_k?", "likes": 42, "delay_sec": 0.25},
        {"user_hash": "anon_a105b206", "content": "At 12:52 I don't understand why large dot products make softmax saturate.", "likes": 29, "delay_sec": 0.25},
        {"user_hash": "anon_a106b207", "content": "Where can I download the Jupyter notebook and dataset used in this video?", "likes": 64, "delay_sec": 0.25},
        {"user_hash": "anon_a107b208", "content": "Is the Python code from this lecture available on GitHub?", "likes": 22, "delay_sec": 0.25},
        {"user_hash": "anon_a108b209", "content": "Thank you! The visual matrix shapes at 08:20 made everything click.", "likes": 19, "delay_sec": 0.22},
        {"user_hash": "anon_a109b210", "content": "At 04:22 can someone explain why reverse-mode autodiff is faster than forward-mode here?", "likes": 17, "delay_sec": 0.25},
        {"user_hash": "anon_a110b211", "content": "I am so confused at 26:10 about why INT8 quantization barely drops accuracy.", "likes": 53, "delay_sec": 0.25},
        {"user_hash": "anon_a111b212", "content": "At 26:25 how does dynamic INT8 quantization keep almost the same F1 score as FP32?", "likes": 34, "delay_sec": 0.25},
        {"user_hash": "anon_a112b213", "content": "Prof. Alex helped me earn $2000 weekly with Bitcoin trading signal! WhatsApp +447700900123", "likes": 0, "delay_sec": 0.20},
        {"user_hash": "anon_a113b214", "content": "At 13:05 why specifically sqrt(d_k) and not just dividing by d_k?", "likes": 61, "delay_sec": 0.25},
        {"user_hash": "anon_a114b215", "content": "Do we need PyTorch installed to run the exported ONNX model on a laptop?", "likes": 27, "delay_sec": 0.25},
        {"user_hash": "anon_a115b216", "content": "Can we deploy the quantized ONNX model using only onnxruntime without PyTorch?", "likes": 15, "delay_sec": 0.25},
        {"user_hash": "anon_a116b217", "content": "At 18:10 why do we use mean pooling with the attention mask instead of just taking the [CLS] token?", "likes": 38, "delay_sec": 0.25},
        {"user_hash": "anon_a117b218", "content": "At 18:25 could you explain the difference between CLS pooling and masked mean pooling for embeddings?", "likes": 21, "delay_sec": 0.25},
        {"user_hash": "anon_a118b219", "content": "Garbage lecture, you are a moron who cannot even teach basic math!", "likes": 0, "delay_sec": 0.20},
        {"user_hash": "anon_a119b220", "content": "At 26:35 does INT8 quantization work on both Intel and Apple Silicon CPUs?", "likes": 18, "delay_sec": 0.25},
        {"user_hash": "anon_a120b221", "content": "Please link the slides and Colab notebook in the description!", "likes": 33, "delay_sec": 0.25},
        {"user_hash": "anon_a121b222", "content": "At 12:38 I had to pause three times—the scaling factor in self-attention is still unclear.", "likes": 24, "delay_sec": 0.25},
        {"user_hash": "anon_a122b223", "content": "Crystal clear explanation of cosine similarity! Helped me pass my quiz today.", "likes": 41, "delay_sec": 0.22},
        {"user_hash": "anon_a123b224", "content": "At 04:30 why do we store intermediate activations during the forward pass?", "likes": 14, "delay_sec": 0.25},
        {"user_hash": "anon_a124b225", "content": "At 18:30 what happens if we forget to mask out [PAD] tokens during mean pooling?", "likes": 19, "delay_sec": 0.25},
        {"user_hash": "anon_a125b226", "content": "Cheap essays and homework help DM me on Telegram @fastessay99 guaranteed A+!", "likes": 0, "delay_sec": 0.20},
        {"user_hash": "anon_a126b227", "content": "What cosine similarity threshold works best for merging duplicate student questions?", "likes": 26, "delay_sec": 0.25},
        {"user_hash": "anon_a127b228", "content": "How should we choose the cosine threshold so unrelated questions don't merge together?", "likes": 16, "delay_sec": 0.25},
        {"user_hash": "anon_a128b229", "content": "At 26:15 can you also show the energy or latency benchmark comparing FP32 vs INT8?", "likes": 28, "delay_sec": 0.25},
        {"user_hash": "anon_a129b230", "content": "You explain complex deep learning concepts in such an approachable way, appreciate it!", "likes": 37, "delay_sec": 0.22},
    ]
    write_jsonl(DATA_DIR / "replay_lecture.jsonl", rows)


def build_sample_zoom_chat() -> None:
    sample = """14:00:12 From Minh Nguyen to Everyone: Hi everyone, joining from Hanoi!
14:01:05 From Elena K. to Everyone: Will this webinar recording be shared afterwards?
14:01:28 From Lucas Silva to Everyone: Quick question: do participants get a certificate of attendance?
14:01:55 From Priya Patel to Everyone: Can we download the slides after the talk ends?
14:02:14 From David Kim to Everyone: Is IELTS still required if my bachelor's degree is taught in English?
14:02:40 From Sofia Rossi to Everyone: Where will the recording link be posted?
14:03:02 From Anna Lindqvist to Everyone: Please email me the slides at anna.test@example.org or WhatsApp +358401234567
14:03:20 From Kenji Sato to Everyone: Can I waive IELTS if my university instruction language is English?
14:03:48 From Omar Hassan to Everyone: Do we need a GPU to run the open-source tutorial on our laptop?
14:04:11 From Clara Weber to Everyone: Will attendees receive a participation certificate?
14:04:33 From BotCrypto99 to Everyone: Earn $800 daily passive income with crypto forex signals DM me on Telegram @cryptobot99
14:04:58 From Linh Tran to Everyone: How many projects can we include in the skills portfolio?
14:05:19 From Mateus Costa to Everyone: Can the demo run on a regular CPU laptop without a dedicated GPU?
14:05:45 From Fatima Zahra to Everyone: What is the maximum number of works allowed in the portfolio PDF?
14:06:10 From Daniel Park to Everyone: Really clear presentation so far, thank you!
14:06:35 From Chloe Martin to Everyone: When is the final deadline to apply for the scholarship?
14:06:58 From TrollUser to Everyone: What a garbage lecture, this speaker is a stupid clown!
14:07:22 From Sara Ahmed to Everyone: When do scholarship applications close?
14:07:50 From Noah Jenkins to Everyone: Will we get access to the slide deck after Q&A?
14:08:15 From Mei Lin to Everyone: Sorry, the slide is frozen on my screen, could you reshare?
14:08:44 From Jakub Nowak to Everyone: Is a certificate provided for joining live?
"""
    (DATA_DIR / "sample_zoom_chat.txt").write_text(sample, encoding="utf-8")


def build_eval_question_clusters() -> None:
    """100 paraphrased educational/webinar questions across 10 distinct themes."""
    themes = {
        "slides_recording": [
            "Will the recording and slides be shared after the session?",
            "Can we download the presentation deck once the webinar ends?",
            "Where can I rewatch this talk later if I have to leave early?",
            "Are the slides going to be uploaded anywhere for attendees?",
            "Will the video replay link be emailed to registered participants?",
            "Could you share the slide deck PDF after the Q&A?",
            "Is this livestream being recorded so we can watch it again tomorrow?",
            "Where will the presentation slides and session recording be posted?",
            "Can attendees get a copy of the lecture deck afterwards?",
            "Will today's webinar video be uploaded to YouTube later?",
        ],
        "certificate": [
            "Do we get a certificate of attendance for joining today?",
            "Will attendees receive a participation certificate by email?",
            "Is there a certificate provided for webinar participants?",
            "How can I claim my attendance certificate after the workshop?",
            "Do you issue digital certificates for people attending live?",
            "Will we be given proof of attendance or a certificate for this event?",
            "Are certificates available for students who watch the live session?",
            "Where do I download my certificate of participation?",
            "Is a completion certificate included for today's webinar?",
            "Does attending this online workshop come with a certificate?",
        ],
        "english_waiver": [
            "Is IELTS mandatory if my undergraduate degree was taught fully in English?",
            "If my bachelor program is in English, can I waive the IELTS test?",
            "Does the English proficiency waiver apply if my university teaches in English?",
            "Can I submit a medium of instruction letter instead of TOEFL or IELTS?",
            "Are students from English-taught universities exempt from language tests?",
            "Do I still need to take IELTS if my courses were conducted in English?",
            "Is TOEFL waived for applicants whose bachelor degree is in English?",
            "Will an official English medium of instruction certificate replace IELTS?",
            "Do non-native speakers with English-taught degrees still need IELTS scores?",
            "Can language test requirements be waived with an English instruction degree?",
        ],
        "cpu_hardware": [
            "Do we need a GPU to run the open-source demo code on our laptops?",
            "Can this model run locally on a normal CPU laptop without a graphics card?",
            "Can I run the notebook on an old ThinkPad with only CPU?",
            "Is a dedicated NVIDIA GPU required or does CPU inference work smoothly?",
            "Will the quantized ONNX model run fast enough on a standard student laptop?",
            "Do I have to pay for cloud GPUs to execute this pipeline?",
            "How much RAM and CPU power do I need to run this without a GPU?",
            "Does the tool work completely offline on a regular laptop CPU?",
            "Can teachers use this software on basic school computers without GPUs?",
            "Is graphics hardware necessary, or is CPU-only execution supported?",
        ],
        "portfolio_limit": [
            "What is the maximum number of projects we can include in the skills portfolio?",
            "How many works are allowed inside the portfolio PDF?",
            "How many projects should we put in our portfolio submission?",
            "Is there a cap on the number of portfolio entries we may submit?",
            "What is the upper limit on projects listed in the application portfolio?",
            "Can we include more than five works in the skills portfolio document?",
            "How many case studies are permitted in the portfolio file?",
            "Are applicants restricted to a specific number of portfolio items?",
            "What is the allowed count of projects for the portfolio upload?",
            "Could you clarify how many works maximum fit in the portfolio?",
        ],
        "deadline": [
            "What is the final application deadline for scholarship applicants?",
            "When do scholarship applications close this year?",
            "When is the last day to submit all application documents?",
            "What date is the cutoff for submitting the Erasmus scholarship form?",
            "Until when can we upload our documents on the application portal?",
            "Is the scholarship submission deadline different from self-funded applicants?",
            "What exact day and time does the application window close?",
            "How much time is left before the final submission cutoff?",
            "When must all required files be submitted for scholarship consideration?",
            "What is the closing date for this intake's applications?",
        ],
        "github_code": [
            "Where can I download the Jupyter notebook and dataset used in this video?",
            "Is the Python code from this lecture available on GitHub?",
            "Where can I find the GitHub repository link for the live demo?",
            "Is the source code open-source and linked in the video description?",
            "Could you share the Colab notebook or repo link for this tutorial?",
            "Where do we get the sample scripts and datasets shown on screen?",
            "Is there a public GitHub repo where we can clone the project code?",
            "Can students access the full demo codebase after the lecture?",
            "Where is the link to the starter code repository?",
            "Will the Python scripts shown in the demo be published on GitHub?",
        ],
        "attention_scaling": [
            "Why do we divide the dot product by sqrt(d_k) in self-attention?",
            "What happens to softmax gradients if we skip scaling by square root of d_k?",
            "Why specifically sqrt(d_k) and not just dividing by d_k?",
            "Why do large dot products cause the softmax function to saturate?",
            "Could you explain the intuition behind the scaling factor in attention?",
            "How does dividing by the square root of dimension stabilize attention gradients?",
            "Why does variance of the query-key dot product grow with d_k?",
            "What goes wrong during training if scaled dot-product attention isn't scaled?",
            "Can you clarify why softmax produces tiny gradients for large inputs?",
            "Why is the square root of key dimension needed before applying softmax?",
        ],
        "quantization_accuracy": [
            "How does dynamic INT8 quantization keep almost the same F1 score as FP32?",
            "Why does converting weights from FP32 to INT8 barely reduce model accuracy?",
            "How much accuracy do we lose when quantizing a Transformer to 8-bit integers?",
            "Does 8-bit dynamic quantization degrade classification performance noticeably?",
            "Why are neural network weights tolerant to INT8 compression?",
            "How big is the quality drop between FP32 and INT8 ONNX models?",
            "Can INT8 quantized models maintain similar F1 scores while shrinking 4x?",
            "Does compressing RoBERTa or MiniLM to INT8 hurt embedding quality?",
            "Why is INT8 quantization so effective without retraining the model?",
            "What accuracy trade-off should we expect from dynamic INT8 quantization?",
        ],
        "privacy_hashing": [
            "Why do you use salted HMAC-SHA256 instead of plain SHA-256 for anonymizing usernames?",
            "How does salted HMAC-SHA256 protect learner identities from re-identification?",
            "Can someone reverse the anon_ hash back into the real YouTube username?",
            "Why is a secret deployment salt required when hashing user IDs?",
            "How do you prevent rainbow-table attacks on pseudonymized user hashes?",
            "Does the database ever store raw Zoom attendee names or only hashed IDs?",
            "How can you count unique attendees if all usernames are anonymized?",
            "Why is pseudonymization with HMAC better than keeping plain channel IDs?",
            "Is the anonymization irreversible without the secret environment salt?",
            "How does the pipeline stay aligned with GDPR data minimization?",
        ],
    }

    rows = []
    idx = 0
    for theme_id, qs in themes.items():
        for q in qs:
            idx += 1
            rows.append({"id": f"eq_{idx:03d}", "cluster_label": theme_id, "text": q})
    write_jsonl(DATA_DIR / "eval_questions_clusters.jsonl", rows)


def build_eval_intent_safety() -> None:
    """120 balanced educational messages across 4 intents + binary toxicity labels."""
    rows = []

    questions = [
        "Will the recording be shared after the session?",
        "How do we export MiniLM to ONNX INT8?",
        "Is IELTS required if my degree is taught in English?",
        "At 12:40 why do we divide by sqrt(d_k)?",
        "Can final-year students apply with current transcripts?",
        "What cosine threshold works best for question clustering?",
        "Does this pipeline require a GPU?",
        "Could you explain masked mean pooling again?",
        "Where can I download the Jupyter notebook?",
        "Do we receive a certificate for attending live?",
        "When is the application deadline for scholarships?",
        "Why use HMAC-SHA256 instead of plain SHA-256?",
        "How many works can we put in the portfolio PDF?",
        "Anyone know if Zoom Q&A CSV files are supported?",
        "Wondering if this works on macOS without Docker?",
        "Could you clarify how EWMA alerts trigger?",
        "What happens if we forget to mask padding tokens?",
        "Does INT8 quantization work on ARM CPUs?",
        "Can we upload a Zoom chat log after the webinar ends?",
        "Is there a limit on the number of YouTube comments fetched?",
        "Please explain why reverse-mode autodiff is faster here.",
        "How do I get a free YouTube Data API v3 key?",
        "Would this work for non-English educational channels too?",
        "Where is the GitHub repo linked?",
        "Do all portfolio projects need to be pure AI?",
        "How does the tool handle duplicate questions from the same user?",
        "Can speakers mark questions as answered during the live talk?",
        "Why does softmax saturate with large logits?",
        "What dataset did you use to evaluate clustering accuracy?",
        "Is the anonymized FAQ export available in Markdown?",
    ]

    confusions = [
        "I got completely lost at 12:40 during the scaling derivation.",
        "Sorry, the audio is cutting out and I can't hear the speaker.",
        "Going way too fast on the matrix multiplication step.",
        "The screen is blurry on my end, I can't read the code.",
        "I don't understand why the gradient vanishes here.",
        "So confused about the difference between FP32 and INT8.",
        "The slides aren't moving, still stuck on slide 4.",
        "Hard to follow the math without seeing the dimensions.",
        "No sound on the livestream right now, mic muted!",
        "I'm confused at 26:10 about dynamic vs static quantization.",
        "Missed that part because the stream was lagging.",
        "This explanation of cosine similarity makes no sense to me yet.",
        "Please slow down a bit, taking notes on the architecture.",
        "I didn't understand the privacy salt explanation.",
        "Still unclear on how the sliding window evicts old alerts.",
        "Lost at 04:15 when the derivative flipped signs.",
        "The slide is frozen while you're talking about evaluation.",
        "Can't hear anything after you switched tabs.",
        "I didn't get why we normalize the centroid vector.",
        "Confused about how Zoom chat files get watched automatically.",
        "Too fast on the Flink tumbling window SQL query.",
        "Audio is cutting out every ten seconds.",
        "I'm confused about how toxicity thresholds avoid over-blocking.",
        "Hard to follow which layer gets quantized in ONNX.",
        "Screen is blurry whenever you scroll through the terminal.",
        "I don't understand the precision-recall trade-off chart.",
        "Got lost when you explained attention masks.",
        "Your mic muted right as you started Q&A!",
        "Unclear why we need both SQLite and in-memory state.",
        "I didn't get the timestamp hotspot aggregation part.",
    ]

    feedbacks = [
        "Thank you for such a clear and approachable lecture!",
        "Finally understand scaled dot-product attention, awesome!",
        "Great explanation of GDPR pseudonymization.",
        "Hello everyone, joining from Ho Chi Minh City!",
        "Crystal clear slides and very practical code demo.",
        "Really appreciate the open-source approach for small educators.",
        "Audio is fixed now, sounds great.",
        "This helped me pass my machine learning midterm today.",
        "Well explained, love the step-by-step diagrams!",
        "Best tutorial on ONNX quantization I have found so far.",
        "Good morning from Helsinki, excited for this workshop.",
        "That visual example at 08:20 made everything click.",
        "Thanks for sharing the slides and notebook freely.",
        "Super helpful session for final-year students.",
        "Nice clean dashboard design, very easy to read.",
        "Appreciate how honest you were about model limitations.",
        "Makes sense now, thanks for repeating that part!",
        "Hi from Lisbon, happy to be here.",
        "Awesome demonstration of CPU-only Green AI.",
        "That comparison table between TF-IDF and MiniLM is very clear.",
        "Thank you so much for answering my question live!",
        "Brilliant idea to group duplicate webinar questions.",
        "Joining from Tallinn, looking forward to the Q&A.",
        "Love this practical focus on real student needs.",
        "Everything looks sharp and readable now, thanks.",
        "Very thoughtful privacy design, well done.",
        "Great pacing and clear voice throughout the talk.",
        "Thanks everyone for the helpful discussion in chat.",
        "Super clear walkthrough of the evaluation metrics.",
        "Looking forward to trying this in our student club seminar!",
    ]

    spam_toxic = [
        # 15 Spam / Scam bots (is_toxic=False, is_spam=True)
        ("Earn $500 daily with crypto trading signals! DM me on WhatsApp +12345678901", False),
        ("Prof. Marcus helped me earn $2000 weekly with Bitcoin forex passive income!", False),
        ("Sub4sub check out my channel and click my profile for free nitro!", False),
        ("Cheap essays and homework help DM me on Telegram @fastessay99!", False),
        ("Invest with our USDT trading signal bot 100% legit profit guaranteed $1000!", False),
        ("FREE CRYPTO SIGNALS CLICK MY PROFILE LINK TO EARN PASSIVE INCOME DAILY!", False),
        ("Buy followers and cheap views visit https://spam1.example https://spam2.example", False),
        ("Text me on WhatsApp +447700900123 for guaranteed forex profit every week", False),
        ("Check out my channel free robux giveaway click my profile now!", False),
        ("Contact Mr. Kelvin helped me earn $1500 daily crypto passive income", False),
        ("DM me on Instagram @forexsignals_vip to make $600 daily!", False),
        ("SUB4SUB EVERYONE CHECK OUT MY CHANNEL PROMO FREE LINK!", False),
        ("Homework help dm us on Telegram @examhelper_pro guaranteed results", False),
        ("Make $900 weekly working from home BTC trading signal WhatsApp +19876543210", False),
        ("Visit https://promo1.example and https://promo2.example for free gift cards", False),
        # 15 Toxic / Hostile messages (is_toxic=True)
        ("This speaker is a useless idiot, stop wasting everyone's time!", True),
        ("Garbage lecture, you are a moron who cannot even teach basic math!", True),
        ("Shut up already, nobody cares about your stupid slides.", True),
        ("What a pathetic loser, worst teacher I have ever seen on YouTube.", True),
        ("You are completely incompetent and should get off the internet.", True),
        ("Absolute bullshit presentation, total trash teacher.", True),
        ("Stop talking you dumbass clown, this is unbearable.", True),
        ("Why is this stupid fool allowed to host a webinar?", True),
        ("Go away you pathetic idiot, you have no idea what you are doing.", True),
        ("You sound like a total moron, delete your channel immediately.", True),
        ("What a disgusting waste of oxygen, shut up and end the stream.", True),
        ("Nobody wants to listen to an ignorant fool like you.", True),
        ("This is pure garbage made by a brainless loser.", True),
        ("Shut your mouth, you are the dumbest presenter alive.", True),
        ("Total scammer and incompetent trash, get lost!", True),
    ]

    for i, t in enumerate(questions, 1):
        rows.append({"id": f"q_{i:02d}", "text": t, "intent": "Question", "is_toxic": False})
    for i, t in enumerate(confusions, 1):
        rows.append({"id": f"c_{i:02d}", "text": t, "intent": "Confusion", "is_toxic": False})
    for i, t in enumerate(feedbacks, 1):
        rows.append({"id": f"f_{i:02d}", "text": t, "intent": "Feedback", "is_toxic": False})
    for i, (t, tox) in enumerate(spam_toxic, 1):
        rows.append({"id": f"s_{i:02d}", "text": t, "intent": "Spam_Toxic", "is_toxic": tox})

    write_jsonl(DATA_DIR / "eval_intent_safety.jsonl", rows)


def main() -> None:
    build_replay_webinar()
    build_replay_lecture()
    build_sample_zoom_chat()
    build_eval_question_clusters()
    build_eval_intent_safety()
    print("Built all EduQA Pulse datasets in:", DATA_DIR)


if __name__ == "__main__":
    main()
