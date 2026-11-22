"""Lecture pipeline, taken from the original LectureMind notebook:

    video -> FFmpeg audio -> Faster-Whisper transcript (timestamps)
          -> chunks (180 words, 45 overlap) -> MiniLM embeddings -> FAISS index (saved to disk)

Question time:
    question -> MiniLM embedding -> FAISS top-15 -> Cross-Encoder rerank -> top-6 chunks
"""
import json
import subprocess
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config

# Only one lecture is processed at a time, so a laptop doesn't run out of RAM.
PROCESS_LOCK = threading.Lock()


# ------------------------------------------------------------------ models (loaded once)

@lru_cache(maxsize=1)
def get_whisper():
    from faster_whisper import WhisperModel

    try:
        import torch

        if torch.cuda.is_available():
            return WhisperModel(config.WHISPER_MODEL, device="cuda", compute_type="float16")
    except ImportError:
        pass
    return WhisperModel(config.WHISPER_MODEL, device="cpu", compute_type="int8")


@lru_cache(maxsize=1)
def get_embedding_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(config.RERANKER_MODEL)


# ------------------------------------------------------------------ helpers from the notebook

def timestamp(seconds: float) -> str:
    seconds = int(seconds)
    h, m, s = seconds // 3600, (seconds % 3600) // 60, seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def video_duration(path: str | Path) -> float:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
           "-of", "default=noprint_wrappers=1:nokey=1", str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0


def extract_audio(video: str | Path, lecture_id: int) -> Path:
    """16 kHz mono WAV, the format Whisper expects."""
    audio = config.AUDIO_DIR / f"{lecture_id}.wav"
    cmd = ["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", str(audio)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError("FFmpeg failed: " + result.stderr[-1500:])
    return audio


def load_wav(path: str | Path) -> np.ndarray:
    """Read the 16 kHz mono WAV made by extract_audio() into a float32 array.
    Passing the array to Whisper (instead of the file path) skips Whisper's own
    audio decoder (PyAV), whose newer versions break faster-whisper."""
    import wave

    with wave.open(str(path), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def transcribe(audio: str | Path, on_progress=None) -> tuple[list[dict], str]:
    """Faster-Whisper with VAD. on_progress(seconds_done) lets the UI show a progress bar."""
    segments, info = get_whisper().transcribe(
        load_wav(audio), beam_size=5, vad_filter=True, condition_on_previous_text=True
    )
    output = []
    for seg in segments:
        text = seg.text.strip()
        if text:
            output.append({"start": float(seg.start), "end": float(seg.end), "text": text})
        if on_progress:
            on_progress(float(seg.end))
    return output, info.language


def read_pdf(path: str | Path, piece_words: int = 150) -> tuple[list[dict], int]:
    """PDF -> text pieces that look like transcript segments, so the same chunking/FAISS code works.
    For PDFs, "start"/"end" hold the PAGE NUMBER instead of seconds. Long pages are split into
    ~150-word pieces so the embedding model (max ~256 tokens) sees all of the text."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    segments = []
    for page_no, page in enumerate(reader.pages, start=1):
        words = (page.extract_text() or "").split()
        for i in range(0, len(words), piece_words):
            segments.append({"start": float(page_no), "end": float(page_no), "text": " ".join(words[i:i + piece_words])})
    if not segments:
        raise RuntimeError("No text found in this PDF. It is probably scanned images; use a PDF with selectable text.")
    return segments, len(reader.pages)


def make_chunks(segments: list[dict], chunk_words: int = config.CHUNK_WORDS,
                overlap_words: int = config.OVERLAP_WORDS) -> list[dict]:
    """Pack Whisper segments into ~180-word chunks with ~45 words of overlap.
    Chunks always start/end on a segment boundary, so every chunk has exact timestamps."""
    chunks, i = [], 0
    while i < len(segments):
        start_i, words = i, 0
        while i < len(segments):
            words += len(segments[i]["text"].split())
            i += 1
            if words >= chunk_words:
                break
        selected = segments[start_i:i]
        chunks.append({
            "idx": len(chunks),
            "start": selected[0]["start"],
            "end": selected[-1]["end"],
            "text": " ".join(s["text"] for s in selected),
        })
        if i >= len(segments):  # last chunk done (fixes duplicate tail chunks in the notebook version)
            break
        overlap, j = 0, i - 1
        while j >= start_i and overlap < overlap_words:
            overlap += len(segments[j]["text"].split())
            j -= 1
        i = max(j + 1, start_i + 1)
    return chunks


# ------------------------------------------------------------------ FAISS (saved per lecture)

def embed(texts: list[str]) -> np.ndarray:
    vectors = get_embedding_model().encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    return np.asarray(vectors, dtype="float32")


def index_path(lecture_id: int) -> Path:
    return config.INDEX_DIR / f"{lecture_id}.faiss"


def build_index(lecture_id: int, chunks: list[dict]) -> None:
    import faiss

    vectors = embed([c["text"] for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])  # inner product on normalised vectors = cosine similarity
    index.add(vectors)
    faiss.write_index(index, str(index_path(lecture_id)))
    _load_index.cache_clear()


@lru_cache(maxsize=16)
def _load_index(path: str, mtime: float):
    import faiss

    return faiss.read_index(path)


def load_index(lecture_id: int):
    p = index_path(lecture_id)
    if not p.exists():
        return None
    return _load_index(str(p), p.stat().st_mtime)


def delete_index(lecture_id: int) -> None:
    index_path(lecture_id).unlink(missing_ok=True)
    (config.AUDIO_DIR / f"{lecture_id}.wav").unlink(missing_ok=True)
    _load_index.cache_clear()


def retrieve(lecture_id: int, question: str, chunks: list[dict], use_reranker: bool = True) -> list[dict]:
    """FAISS top-15 -> Cross-Encoder rerank -> top-6 (same as the notebook)."""
    index = load_index(lecture_id)
    if index is None or not chunks:
        return []
    k = min(config.TOP_K_RETRIEVAL, len(chunks))
    scores, ids = index.search(embed([question]), k)
    candidates = []
    for score, idx in zip(scores[0], ids[0], strict=False):
        if idx >= 0:
            candidates.append({**chunks[int(idx)], "retrieval_score": round(float(score), 4)})
    if use_reranker and len(candidates) > 1:
        rerank_scores = get_reranker().predict([[question, c["text"]] for c in candidates])
        for c, s in zip(candidates, rerank_scores, strict=False):
            c["rerank_score"] = round(float(s), 4)
        candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
    return candidates[: config.TOP_K_FINAL]


def to_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)
