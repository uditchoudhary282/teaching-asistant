"""Full flow through the real API: register -> upload -> background processing -> ask -> docs -> eval -> logs."""
import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    from app.main import app

    with TestClient(app) as c:
        yield c


def register(client, name):
    r = client.post("/api/register", json={"username": name, "password": "secret123"})
    assert r.status_code == 200, r.text


def upload(client, video, title="ME331 Lecture 3"):
    with open(video, "rb") as f:
        r = client.post("/api/lectures", data={"title": title}, files={"file": ("lecture3.mp4", f, "video/mp4")})
    assert r.status_code == 200, r.text
    return r.json()["id"]


def test_login_flow_and_page_protection(client):
    assert client.get("/lectures", follow_redirects=False).headers["location"] == "/login"
    register(client, "udit")
    assert client.get("/lectures").status_code == 200
    client.post("/api/logout")
    client.cookies.clear()
    assert client.post("/api/login", json={"username": "udit", "password": "wrongpass"}).status_code == 401
    assert client.post("/api/login", json={"username": "UDIT", "password": "secret123"}).status_code == 200
    assert client.get("/api/me").json()["username"] == "udit"
    assert client.post("/api/register", json={"username": "udit", "password": "secret123"}).status_code == 409


def test_full_pipeline_ask_docs_eval_logs(client, sample_video):
    register(client, "student1")
    lid = upload(client, sample_video)

    # TestClient runs the background task right after the upload response
    lec = client.get(f"/api/lectures/{lid}").json()
    assert lec["status"] == "ready", lec
    assert 470 < lec["duration"] < 490 and lec["language"] == "en" and lec["progress"] == 1.0

    transcript = client.get(f"/api/lectures/{lid}/transcript").json()
    assert len(transcript) == 48 and transcript[1]["text"] == "Today we define the Reynolds number."

    # video supports Range requests (needed for seeking)
    r = client.get(f"/api/lectures/{lid}/video", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100

    # Ask: FAISS -> rerank -> LLM, citations checked
    r = client.post(f"/api/lectures/{lid}/ask", json={"question": "What is the Reynolds number ratio?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert 1 <= len(body["sources"]) <= 6  # top-6 after reranking (fewer if the lecture is short)
    assert body["sources"][0]["cited"] is True and body["sources"][0]["label"] == "S1"
    assert "reynolds" in body["sources"][0]["text"].lower()
    # streaming version (ChatGPT-style typing): sources first, then tokens, then done
    r = client.post(f"/api/lectures/{lid}/ask/stream", json={"question": "What is the Reynolds number ratio?"})
    events = [json.loads(x) for x in r.text.strip().splitlines()]
    assert events[0]["type"] == "sources" and events[-1]["type"] == "done"
    assert sum(e["type"] == "token" for e in events) > 3
    assert "".join(e["t"] for e in events if e["type"] == "token").startswith("The Reynolds number")
    assert events[-1]["sources"][0]["cited"] is True
    history = client.get(f"/api/lectures/{lid}/questions").json()
    assert len(history) == 2 and history[0]["sources"][0]["cited"]

    # Study guide + quiz (map over whole lecture, then reduce)
    guide = client.post(f"/api/lectures/{lid}/docs/study_guide").json()["content"]
    assert "# Lecture Overview" in guide
    quiz = client.post(f"/api/lectures/{lid}/docs/quiz").json()["content"]
    assert quiz[0]["type"] == "mcq" and quiz[0]["start"] is not None
    assert client.get(f"/api/lectures/{lid}/docs/quiz").json()["content"] == quiz

    # Evaluation: FAISS only vs FAISS + reranker, plus answer checks
    tests = [
        {"question": "What is the Reynolds number ratio of forces?", "timestamp": "00:25"},
        {"question": "What does the no-slip condition say about velocity at a wall?", "timestamp": "00:55"},
    ]
    r = client.post("/api/evaluation", json={"lecture_id": lid, "tests": tests, "test_answers": True})
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["questions"] == 2 and res["faiss_reranker"]["hit@6"] == 100.0
    assert "cited_any_source_%" in res["answers"]

    actions = [log["action"] for log in client.get("/api/logs").json()]
    for a in ("register", "upload", "transcribe", "processed", "ask", "study_guide", "quiz", "evaluation"):
        assert a in actions, a


def test_rename_reprocess_delete_and_isolation(client, sample_video):
    register(client, "owner1")
    lid = upload(client, sample_video, "Old title")
    assert client.patch(f"/api/lectures/{lid}", json={"title": "New title"}).json()["title"] == "New title"
    assert client.post(f"/api/lectures/{lid}/reprocess").status_code == 200
    assert client.get(f"/api/lectures/{lid}").json()["status"] == "ready"

    # another user cannot see or touch it
    client.cookies.clear()
    register(client, "intruder")
    assert client.get(f"/api/lectures/{lid}").status_code == 404
    assert client.post(f"/api/lectures/{lid}/ask", json={"question": "hi"}).status_code == 404
    assert client.delete(f"/api/lectures/{lid}").status_code == 404
    assert client.get("/api/lectures").json() == []

    client.cookies.clear()
    client.post("/api/login", json={"username": "owner1", "password": "secret123"})
    assert client.delete(f"/api/lectures/{lid}").status_code == 200
    assert client.get(f"/api/lectures/{lid}").status_code == 404


def test_rejects_bad_file_and_reports_failures(client, tmp_path, monkeypatch):
    register(client, "student2")
    bad = tmp_path / "notes.docx"
    bad.write_bytes(b"PK")
    with open(bad, "rb") as f:
        assert client.post("/api/lectures", data={"title": "x"}, files={"file": ("notes.docx", f)}).status_code == 400

    # a broken video ends as "failed" with the FFmpeg error shown, not a crash
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    lid = upload(client, broken, "Broken")
    lec = client.get(f"/api/lectures/{lid}").json()
    assert lec["status"] == "failed" and "FFmpeg" in lec["error"]


def test_pdf_instead_of_video(client, tmp_path):
    """No video? Upload the PDF notes: chat, summary, quiz and eval work with page numbers."""
    from conftest import make_pdf

    pdf = make_pdf(tmp_path / "notes.pdf", [
        "Chapter 1. Fluid mechanics studies fluids at rest and in motion.",
        "The Reynolds number is the ratio of inertial forces to viscous forces.",
        "The no-slip condition says fluid velocity is zero at a solid wall.",
    ])
    register(client, "pdfuser")
    with open(pdf, "rb") as f:
        r = client.post("/api/lectures", data={"title": "ME331 Notes"}, files={"file": ("notes.pdf", f, "application/pdf")})
    assert r.status_code == 200 and r.json()["kind"] == "pdf"
    lid = r.json()["id"]

    lec = client.get(f"/api/lectures/{lid}").json()
    assert lec["status"] == "ready", lec
    assert lec["duration"] == 3  # number of pages
    pages = client.get(f"/api/lectures/{lid}/transcript").json()
    assert [p["start"] for p in pages] == [1, 2, 3] and "Reynolds" in pages[1]["text"]

    r = client.get(f"/api/lectures/{lid}/video")
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"

    body = client.post(f"/api/lectures/{lid}/ask", json={"question": "Reynolds number ratio"}).json()
    assert body["sources"][0]["start"] == 2  # page 2

    res = client.post("/api/evaluation", json={"lecture_id": lid, "tests": [
        {"question": "Reynolds number ratio of forces", "timestamp": 2},
        {"question": "no-slip condition velocity wall", "timestamp": "3"},
    ]}).json()
    assert res["faiss_reranker"]["hit@1"] == 100.0


def test_scanned_pdf_without_text_fails_clearly(client, tmp_path):
    from conftest import make_pdf

    register(client, "scanuser")
    pdf = make_pdf(tmp_path / "scan.pdf", [""])
    with open(pdf, "rb") as f:
        lid = client.post("/api/lectures", data={"title": "Scan"}, files={"file": ("scan.pdf", f)}).json()["id"]
    lec = client.get(f"/api/lectures/{lid}").json()
    assert lec["status"] == "failed" and "No text found" in lec["error"]


def test_old_database_is_upgraded(tmp_path, monkeypatch):
    """Users who installed before PDF support keep their data: the kind column is added."""
    import sqlite3

    from app import db

    old = tmp_path / "old.db"
    con = sqlite3.connect(old)
    con.execute("CREATE TABLE lectures (id INTEGER PRIMARY KEY, user_id INT, title TEXT, filename TEXT, "
                "status TEXT, step TEXT, progress REAL, error TEXT, duration REAL, language TEXT, "
                "processing_seconds REAL, created_at TEXT)")
    con.execute("INSERT INTO lectures (id, title, filename, status) VALUES (1, 'old', 'a.mp4', 'ready')")
    con.commit()
    con.close()
    monkeypatch.setattr(db, "DB_PATH", old)
    db.init_db()
    with db.get_db() as conn:
        assert conn.execute("SELECT kind FROM lectures WHERE id = 1").fetchone()["kind"] == "video"
