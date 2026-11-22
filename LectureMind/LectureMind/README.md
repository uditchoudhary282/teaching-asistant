# 🎓 LectureMind: RAG Teaching Assistant for Lecture Videos

Upload a lecture video, or PDF notes if you don't have the video, and ask it questions. Every answer cites the
exact moment in the lecture (`[S1] · 04:10`) or the exact page of the PDF (`[S1] · p.4`). Click a citation and the video
jumps to that second, or the PDF opens on that page.

Built with **FastAPI · SQLite · Faster-Whisper · Sentence-Transformers · FAISS · Cross-Encoder · Groq / OpenAI / Ollama**.

Three ways to run the AI, switchable from the dropdown in the top bar:
- **⚡ Groq (cloud, free tier):** answers in ~1-2 s. Free key from [console.groq.com/keys](https://console.groq.com/keys).
- **💳 OpenAI (cloud, paid per use):** answers in ~1-3 s. Key from [platform.openai.com/api-keys](https://platform.openai.com/api-keys); needs billing credit.
- **🏠 Ollama (local):** free, offline, no key; slower on a laptop CPU.

---

## What it does

- **Login:** username and password (bcrypt hash + JWT in an httpOnly cookie). Each user only sees their own lectures.
- **Lectures:** upload, rename, reprocess and delete lecture videos **or PDFs** (notes/slides with selectable text). Processing runs in the background with a live progress bar.
- **Pipeline (video):** FFmpeg audio → Faster-Whisper transcript with timestamps → 180-word chunks (45-word overlap) → MiniLM embeddings → FAISS index.
- **Pipeline (PDF):** pypdf text per page → ~150-word pieces that never cross a page → MiniLM embeddings → FAISS index. Same Chat, Summary, Quiz and Evaluation, with page numbers instead of timestamps.
- **Chat (ChatGPT-style):** the answer types out word by word (streamed). FAISS top-15 → Cross-Encoder rerank → top-6 → LLM answer with `[S1]` citations.
  Clickable chips seek the video and highlight the transcript. Includes suggested questions, Copy and Stop buttons, and a sources panel.
- **Summary + Quiz:** reads the *whole* lecture in parts (map), then combines them (reduce). Every point links to its timestamp.
  The quiz shows one question at a time with instant right/wrong colours, a score bar and confetti at the end.
- **Interface:** dark/light theme, drag-and-drop upload, a live pipeline animation (Audio → Whisper → Chunks → FAISS → Ready),
  and a **Recents sidebar** (like a chat app) to jump between lectures and PDFs. Each shows its last question; ☰ hides it.
- **AI switch:** a dropdown in the top bar chooses Groq, OpenAI or Ollama. `LLM_PROVIDER=auto` uses Groq if its key is set, else OpenAI, else Ollama.
  Providers without a key are shown greyed out.
- **Evaluation:** Hit@1/3/6 and MRR on your own test questions. Compares **FAISS only vs FAISS + reranker**, and optionally checks whether answers cite the right moment.
- **Logs:** logins, uploads, processing times, questions with latency, and evaluations.
- **One-click start:** `START_HERE.bat`

## Architecture

```
 Browser (HTML + JS)
      │  login / upload / ask
      ▼
 FastAPI ──────────────► SQLite  (users, lectures, transcript, chunks, questions, logs)
      │
      ├─ Background task (after upload)
      │     video ─► FFmpeg ─► Faster-Whisper ─► chunks ─► MiniLM embeddings ─► FAISS index (data/indexes/<id>.faiss)
      │     PDF   ─► pypdf page text ─► page pieces ─┘
      │
      └─ Ask
            question ─► MiniLM ─► FAISS top-15 ─► Cross-Encoder rerank ─► top-6 [S1..S6]
                     ─► LLM: Groq / OpenAI (cloud) or Ollama (local) ─► answer with [S#] citations ─► check which sources were cited
```

## Run it (Windows)

1. Install **Python 3.11** (tick *Add python.exe to PATH*).
2. Double-click **`START_HERE.bat`**. It will:
   - install FFmpeg and [Ollama](https://ollama.com) with winget if they're missing (it then asks you to run it once more),
   - download the free local model `llama3.2:3b` (~2 GB, first time only),
   - create `.venv` and install packages (first time only, ~5-10 min),
   - start the server and open http://127.0.0.1:8000.
3. Click **Create account** and upload a lecture.

The first upload is slower because Whisper and the embedding models download once.
A 1-hour lecture on a laptop CPU takes roughly 10-20 minutes with `WHISPER_MODEL=small`.
Use `base` or `tiny` in `.env` for faster (less accurate) transcripts.

### Fast answers with OpenAI (optional, paid)
Paste your key (starts with `sk-`) into `.env` after `OPENAI_API_KEY=`, save, and restart. The default model `gpt-5.4-nano`
is the cheapest; set `OPENAI_MODEL=gpt-5.4-mini` for better answers. Never commit `.env` or share screenshots of it.

### Fast answers with Groq (optional, free)
1. Get a free key at [console.groq.com/keys](https://console.groq.com/keys) (no credit card).
2. Paste it into `.env` after `GROQ_API_KEY=`, save, and restart `START_HERE.bat`.
3. Groq is now used automatically. Switch between Groq and Ollama any time with the dropdown in the top bar.

### Better local answers
`llama3.2:3b` runs on 8 GB RAM. With 16 GB RAM, run `ollama pull llama3.1:8b`, set `OLLAMA_MODEL=llama3.1:8b` in `.env`, then restart.
For faster but simpler local answers, use `llama3.2:1b`.

### Run manually (any OS)
```bash
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # Mac/Linux: cp .env.example .env
ollama pull llama3.2:3b         # install Ollama first: https://ollama.com
uvicorn app.main:app --reload
```

## Evaluation

On the **Evaluation** page, choose a lecture and enter test questions with the moment where the answer is said:

```json
[{ "question": "What is the Reynolds number?", "timestamp": "04:10" }]
```

A retrieved chunk is a **hit** if it covers that timestamp (±5 s). For a PDF, put the page number in `timestamp`
(for example `"timestamp": 4`); it must match exactly. The page reports:

| Metric | Meaning |
|---|---|
| Hit@k | % of questions where the right moment is in the top-k chunks |
| MRR | average of 1/rank of the first correct chunk |
| Cites a source | % of answers that use at least one `[S#]` |
| Cites the correct moment | % of answers whose cited chunk covers the right timestamp |

The page also compares **FAISS only** with **FAISS + Cross-Encoder** on the same questions, so you can show what the reranker adds.
`eval/example_questions.json` shows the format. Write 20-30 questions for one of your own lectures to get numbers you can report.

## Project structure

```
LectureMind/
├── START_HERE.bat          one-click setup + run (Windows)
├── requirements.txt
├── .env.example            settings: optional Groq / OpenAI keys, model names
├── app/
│   ├── main.py             FastAPI routes + background processing
│   ├── pipeline.py         FFmpeg, Whisper, PDF reading, chunking, embeddings, FAISS, reranker
│   ├── llm.py              Groq / OpenAI / Ollama switch + answer / study guide / quiz prompts
│   ├── evaluation.py       Hit@k, MRR, FAISS vs reranker comparison
│   ├── auth.py             bcrypt + JWT
│   ├── db.py               SQLite schema + logging
│   └── config.py           settings from .env
├── static/                 HTML pages: login, lectures, lecture, evaluation, logs
├── eval/example_questions.json
└── tests/                  pytest (models faked, so tests run in seconds)
```

## Tests

```bash
pytest
```
These cover chunking, citation checking, evaluation metrics, login, user isolation, and the full
upload → process → ask → study guide → quiz → evaluation flow. FFmpeg, FAISS and SQLite are real; the ML
models and LLM are faked so nothing is downloaded.

## Design notes

- **Chunking:** Whisper segments are packed into ~180-word windows with ~45 words of overlap, always cut at segment
  boundaries so every chunk has exact start/end timestamps. Smaller chunks give more precise timestamps but lose context;
  larger chunks keep context but the citation lands further from the exact point.
- **Two-stage retrieval:** FAISS (fast bi-encoder) picks 15 candidates and the Cross-Encoder (slower, more accurate)
  re-scores them. The Evaluation page measures what the reranker adds.
- **Citation check:** the server checks which `[S#]` labels the answer used, ignores made-up labels, and flags answers that cite nothing.
- **Whole-lecture summaries:** the original notebook sampled only 10-15 chunks for the study guide and quiz.
  This version summarises every part, then combines the notes in rounds so it fits a small local model's context.
- **Three LLM providers, one client:** Groq, OpenAI and Ollama all expose an OpenAI-compatible API, so the same `openai`
  client talks to each one; only the base URL, key and model change. Cloud models are reasoning models, so they get
  extra token headroom, and settings a model rejects are dropped and the call retried. Ollama keeps everything on the laptop;
  the cloud options trade privacy for ~20x faster answers. Clear error messages cover the common failures: Ollama not running, a bad Groq key, or the rate limit.
