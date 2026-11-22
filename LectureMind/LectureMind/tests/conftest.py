"""Tests use a temporary data folder and replace the ML models + LLM with small fakes,
so they run in seconds without downloading anything. FFmpeg, FAISS and SQLite are real."""
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="lecturemind_test_")
os.environ["JWT_SECRET"] = "test-secret-test-secret-test-secret-123"
os.environ["GROQ_API_KEY"] = ""  # tests never call a real API
os.environ["OPENAI_API_KEY"] = ""
os.environ["LLM_PROVIDER"] = "auto"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

LECTURE = [
    "Welcome to fluid mechanics lecture three.",
    "Today we define the Reynolds number.",
    "The Reynolds number is the ratio of inertial forces to viscous forces.",
    "At low Reynolds number the flow is laminar and smooth.",
    "At high Reynolds number the flow becomes turbulent and chaotic.",
    "The no-slip condition says fluid velocity is zero at a solid wall.",
    "Boundary layers form near the wall because of viscosity.",
    "Bernoulli equation applies along a streamline for inviscid flow.",
] * 6  # 48 segments of 10 s = 8 minutes


def words(text: str) -> list[str]:
    return [w.strip(".,?!").lower() for w in text.split() if len(w.strip(".,?!")) > 2]


def fake_embed(texts):
    out = np.zeros((len(texts), 384), dtype="float32")
    for i, t in enumerate(texts):
        for w in words(t):
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 384] += 1
        out[i] /= max(np.linalg.norm(out[i]), 1e-9)
    return out


class FakeReranker:
    def predict(self, pairs):
        return [len(set(words(q)) & set(words(t))) + 0.01 * len(t) / 1000 for q, t in pairs]


def fake_transcribe(audio, on_progress=None):
    segs = [{"start": i * 10.0, "end": (i + 1) * 10.0, "text": t} for i, t in enumerate(LECTURE)]
    for s in segs:
        if on_progress:
            on_progress(s["end"])
    return segs, "en"


def fake_chat(messages, max_tokens=1600, json_mode=False):
    prompt = messages[-1]["content"]
    if json_mode:
        return ('{"questions": [{"type": "mcq", "question": "Reynolds number is the ratio of?", '
                '"options": ["inertial to viscous forces", "pressure to density", "heat to work", "mass to volume"], '
                '"answer": "inertial to viscous forces", "explanation": "Definition.", "source": "C1"}]}')
    if "LECTURE EVIDENCE" in prompt:
        return "The Reynolds number is the ratio of inertial to viscous forces [S1]. Made-up label [S9]."
    if "study guide" in prompt.lower():
        return "# Lecture Overview\nReynolds number defined at [00:10].\n# Key Concepts\n- laminar vs turbulent [00:30]"
    return "- notes [00:10]"


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    from app import llm, pipeline

    monkeypatch.setattr(pipeline, "embed", fake_embed)
    monkeypatch.setattr(pipeline, "get_reranker", lambda: FakeReranker())
    monkeypatch.setattr(pipeline, "transcribe", fake_transcribe)
    monkeypatch.setattr(llm, "_chosen", None)  # reset the top-bar switch between tests
    monkeypatch.setattr(llm, "real_chat", llm.chat, raising=False)  # kept for the Ollama error test
    monkeypatch.setattr(llm, "chat", fake_chat)

    def fake_stream(question, sources, kind="video"):
        text = llm.answer(question, sources, kind)  # uses fake_chat
        for word in text.split(" "):
            yield word + " "

    monkeypatch.setattr(llm, "answer_stream", fake_stream)


@pytest.fixture(scope="session")
def sample_video() -> Path:
    path = Path(os.environ["DATA_DIR"]) / "sample.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=10:duration=480",
         "-f", "lavfi", "-i", "sine=frequency=300:duration=480", "-shortest", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    return path


def make_pdf(path: Path, pages: list[str]) -> Path:
    """Tiny text PDF (one line of Helvetica per page) without any extra library."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 11 Tf 40 760 Td ({safe}) Tj ET"
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        content_no = len(objs)
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_no} 0 R >>")
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(out)
    return path
