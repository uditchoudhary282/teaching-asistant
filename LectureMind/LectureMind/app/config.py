"""All settings come from the .env file (see .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
VIDEO_DIR = DATA_DIR / "videos"
AUDIO_DIR = DATA_DIR / "audio"
INDEX_DIR = DATA_DIR / "indexes"
DB_PATH = DATA_DIR / "lecturemind.db"
for d in (DATA_DIR, VIDEO_DIR, AUDIO_DIR, INDEX_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---- LLM: "auto" = Groq if its key is set, else OpenAI if its key is set, else local Ollama.
#      Also switchable any time with the dropdown in the app's top bar. ----
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto").strip().lower()  # auto / groq / openai / ollama

# Local, free, offline
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/v1")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")  # ~2 GB. Bigger/better: llama3.1:8b (needs 16 GB RAM)

# Cloud, free tier, fast (key from https://console.groq.com/keys)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")  # Groq retired llama-3.3-70b in Aug 2026

# Cloud, PAID per use (key from https://platform.openai.com/api-keys)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-nano")  # cheap + fast; better: gpt-5.4-mini

# ---- Models (same as the original notebook) ----
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")  # tiny / base / small (small = notebook default)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ---- Retrieval (same as the original notebook) ----
TOP_K_RETRIEVAL = 15
TOP_K_FINAL = 6
CHUNK_WORDS = 180
OVERLAP_WORDS = 45

# ---- Auth ----
JWT_SECRET = os.getenv("JWT_SECRET", "change-this-secret-in-your-env-file-please")
TOKEN_HOURS = 12
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "2048"))
