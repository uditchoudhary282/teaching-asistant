"""LectureMind: FastAPI backend + simple HTML pages.

Run:  uvicorn app.main:app --reload     (or double-click START_HERE.bat)
"""
import json
import shutil
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, evaluation, llm, pipeline
from .auth import COOKIE, check_password, current_user, hash_password, make_token, user_from_request
from .db import get_db, init_db, log

STATIC = config.ROOT / "static"
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".mp3", ".wav", ".m4a"}
ALLOWED_EXT = VIDEO_EXT | {".pdf"}  # a PDF (notes/slides) works when there is no video


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    log("server_start", f"LLM provider: {'/'.join(llm.provider_info())}, Whisper: {config.WHISPER_MODEL}")
    yield


app = FastAPI(title="LectureMind", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


# ================================================================== pages

def page(name: str, request: Request):
    if not user_from_request(request):
        return RedirectResponse("/login")
    return FileResponse(STATIC / f"{name}.html")


@app.get("/", include_in_schema=False)
def home(request: Request):
    return RedirectResponse("/lectures" if user_from_request(request) else "/login")


@app.get("/login", include_in_schema=False)
def login_page():
    return FileResponse(STATIC / "login.html")


@app.get("/lectures", include_in_schema=False)
def lectures_page(request: Request):
    return page("lectures", request)


@app.get("/lecture/{lecture_id}", include_in_schema=False)
def lecture_page(lecture_id: int, request: Request):
    return page("lecture", request)


@app.get("/evaluation", include_in_schema=False)
def evaluation_page(request: Request):
    return page("evaluation", request)


@app.get("/logs", include_in_schema=False)
def logs_page(request: Request):
    return page("logs", request)


# ================================================================== auth API

class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=40)
    password: str = Field(min_length=6, max_length=100)


def _login_response(user_id: int, username: str) -> JSONResponse:
    resp = JSONResponse({"id": user_id, "username": username})
    resp.set_cookie(COOKIE, make_token(user_id, username), httponly=True, samesite="lax",
                    max_age=config.TOKEN_HOURS * 3600)
    return resp


@app.post("/api/register")
def register(body: Credentials):
    username = body.username.strip().lower()
    with get_db() as db:
        if db.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
            raise HTTPException(409, "Username already taken")
        cur = db.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)",
                         (username, hash_password(body.password)))
        user_id = cur.lastrowid
    log("register", "new account", username)
    return _login_response(user_id, username)


@app.post("/api/login")
def login(body: Credentials):
    username = body.username.strip().lower()
    with get_db() as db:
        row = db.execute("SELECT id, password_hash FROM users WHERE username = ?", (username,)).fetchone()
    if not row or not check_password(body.password, row["password_hash"]):
        log("login_failed", "wrong username or password", username)
        raise HTTPException(401, "Wrong username or password")
    log("login", "", username)
    return _login_response(row["id"], username)


@app.post("/api/logout")
def logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(COOKIE)
    return resp


@app.get("/api/me")
def me(user: dict = Depends(current_user)):
    provider, model = llm.provider_info()
    return {**user, "llm": f"{provider} · {model}", "whisper": config.WHISPER_MODEL}


# ================================================================== LLM switch (top bar)

def _llm_state() -> dict:
    current = llm.current_provider()
    return {
        "current": current,
        "options": [
            {"id": n, "label": p["label"], "model": llm.model_of(n), "available": n in llm.available(), "needs": p["key"]}
            for n, p in llm.PROVIDERS.items()
        ],
    }


@app.get("/api/llm")
def get_llm(user: dict = Depends(current_user)):
    return _llm_state()


class LLMIn(BaseModel):
    provider: str


@app.post("/api/llm")
def set_llm(body: LLMIn, user: dict = Depends(current_user)):
    try:
        llm.set_provider(body.provider)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    log("llm_switch", "now using " + " · ".join(llm.provider_info()), user["username"])
    return _llm_state()


# ================================================================== lectures API

def get_lecture(db, lecture_id: int, user: dict) -> dict:
    row = db.execute("SELECT * FROM lectures WHERE id = ? AND user_id = ?", (lecture_id, user["id"])).fetchone()
    if not row:
        raise HTTPException(404, "Lecture not found")
    return dict(row)


def video_path(lecture: dict) -> Path:
    return config.VIDEO_DIR / f"{lecture['id']}{Path(lecture['filename']).suffix.lower()}"


def load_chunks(db, lecture_id: int) -> list[dict]:
    rows = db.execute("SELECT idx, start, end, text FROM chunks WHERE lecture_id = ? ORDER BY idx", (lecture_id,))
    return [dict(r) for r in rows]


@app.get("/api/lectures")
def list_lectures(user: dict = Depends(current_user)):
    with get_db() as db:
        # newest activity first (like "Recents"): last question asked, or upload time
        rows = db.execute(
            """SELECT l.*,
                      (SELECT q.question FROM questions q WHERE q.lecture_id = l.id ORDER BY q.id DESC LIMIT 1) AS last_question,
                      COALESCE((SELECT MAX(q.created_at) FROM questions q WHERE q.lecture_id = l.id),
                               l.created_at) AS last_activity
               FROM lectures l WHERE l.user_id = ? ORDER BY last_activity DESC, l.id DESC""",
            (user["id"],),
        ).fetchall()
    return [dict(r) for r in rows]


@app.post("/api/lectures")
def upload_lecture(background: BackgroundTasks, title: str = Form(...), file: UploadFile = File(...),
                   user: dict = Depends(current_user)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Use: {', '.join(sorted(ALLOWED_EXT))}")
    kind = "pdf" if ext == ".pdf" else "video"
    with get_db() as db:
        cur = db.execute("INSERT INTO lectures (user_id, title, filename, kind) VALUES (?, ?, ?, ?)",
                         (user["id"], title.strip() or file.filename, file.filename, kind))
        lecture = get_lecture(db, cur.lastrowid, user)
    dest = video_path(lecture)
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out, length=1024 * 1024)
    size_mb = dest.stat().st_size / 1e6
    if size_mb > config.MAX_UPLOAD_MB:
        dest.unlink()
        with get_db() as db:
            db.execute("DELETE FROM lectures WHERE id = ?", (lecture["id"],))
        raise HTTPException(413, f"File too large (max {config.MAX_UPLOAD_MB} MB)")
    log("upload", f"lecture {lecture['id']} '{lecture['title']}' ({size_mb:.1f} MB)", user["username"])
    background.add_task(process_lecture, lecture["id"], user["username"])
    return lecture


@app.get("/api/lectures/{lecture_id}")
def lecture_detail(lecture_id: int, user: dict = Depends(current_user)):
    with get_db() as db:
        return get_lecture(db, lecture_id, user)


class TitleIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)


@app.patch("/api/lectures/{lecture_id}")
def rename_lecture(lecture_id: int, body: TitleIn, user: dict = Depends(current_user)):
    with get_db() as db:
        get_lecture(db, lecture_id, user)
        db.execute("UPDATE lectures SET title = ? WHERE id = ?", (body.title.strip(), lecture_id))
        lecture = get_lecture(db, lecture_id, user)
    log("rename", f"lecture {lecture_id} -> '{body.title}'", user["username"])
    return lecture


@app.post("/api/lectures/{lecture_id}/reprocess")
def reprocess(lecture_id: int, background: BackgroundTasks, user: dict = Depends(current_user)):
    with get_db() as db:
        lecture = get_lecture(db, lecture_id, user)
        if lecture["status"] == "processing":
            raise HTTPException(409, "Already processing")
        db.execute("UPDATE lectures SET status='uploaded', step='Waiting', progress=0, error=NULL WHERE id=?",
                   (lecture_id,))
    background.add_task(process_lecture, lecture_id, user["username"])
    return {"ok": True}


@app.delete("/api/lectures/{lecture_id}")
def delete_lecture(lecture_id: int, user: dict = Depends(current_user)):
    with get_db() as db:
        lecture = get_lecture(db, lecture_id, user)
        db.execute("DELETE FROM lectures WHERE id = ?", (lecture_id,))
    video_path(lecture).unlink(missing_ok=True)
    pipeline.delete_index(lecture_id)
    log("delete", f"lecture {lecture_id} '{lecture['title']}'", user["username"])
    return {"ok": True}


@app.get("/api/lectures/{lecture_id}/video")
def lecture_video(lecture_id: int, user: dict = Depends(current_user)):
    with get_db() as db:
        lecture = get_lecture(db, lecture_id, user)
    path = video_path(lecture)
    if not path.exists():
        raise HTTPException(404, "File missing")
    # video: Range requests let the player seek. PDF: shown inline in the browser's PDF viewer.
    return FileResponse(path, filename=lecture["filename"], content_disposition_type="inline")


@app.get("/api/lectures/{lecture_id}/transcript")
def transcript(lecture_id: int, user: dict = Depends(current_user)):
    with get_db() as db:
        get_lecture(db, lecture_id, user)
        rows = db.execute("SELECT idx, start, end, text FROM segments WHERE lecture_id = ? ORDER BY idx", (lecture_id,))
        return [dict(r) for r in rows]


# ================================================================== background processing

def set_status(lecture_id: int, **fields) -> None:
    cols = ", ".join(f"{k} = ?" for k in fields)
    with get_db() as db:
        db.execute(f"UPDATE lectures SET {cols} WHERE id = ?", (*fields.values(), lecture_id))


def process_lecture(lecture_id: int, username: str) -> None:
    """Runs after the upload response is sent, so the page never freezes.
    The lectures page polls /api/lectures every 2 s to show the progress bar."""
    set_status(lecture_id, status="processing", step="Waiting for previous lecture", progress=0.0, error=None)
    with pipeline.PROCESS_LOCK:
        started = time.perf_counter()
        try:
            with get_db() as db:
                lecture = dict(db.execute("SELECT * FROM lectures WHERE id = ?", (lecture_id,)).fetchone())
            video = video_path(lecture)

            if lecture["kind"] == "pdf":
                set_status(lecture_id, step="Reading PDF", progress=0.1)
                segments, pages = pipeline.read_pdf(video)
                set_status(lecture_id, duration=pages, language="pdf", step="Chunking", progress=0.6)
                log("read_pdf", f"lecture {lecture_id}: {pages} pages, {len(segments)} text pieces", username)
                _index_and_save(lecture_id, segments, username, started, f"{pages}-page PDF", kind="pdf")
                return

            set_status(lecture_id, step="Extracting audio (FFmpeg)", progress=0.03)
            duration = pipeline.video_duration(video)
            audio = pipeline.extract_audio(video, lecture_id)
            set_status(lecture_id, duration=duration, step="Transcribing (Whisper)", progress=0.08)

            last = [0.08]

            def on_progress(seconds_done: float) -> None:
                if duration:
                    p = 0.08 + 0.77 * min(seconds_done / duration, 1.0)
                    if p - last[0] >= 0.02:
                        last[0] = p
                        set_status(lecture_id, progress=round(p, 3))

            t = time.perf_counter()
            segments, language = pipeline.transcribe(audio, on_progress)
            log("transcribe", f"lecture {lecture_id}: {len(segments)} segments, language={language}, "
                f"{time.perf_counter() - t:.0f}s", username)

            set_status(lecture_id, language=language, step="Chunking", progress=0.88)
            (config.AUDIO_DIR / f"{lecture_id}.wav").unlink(missing_ok=True)  # WAV no longer needed
            _index_and_save(lecture_id, segments, username, started, f"{duration / 60:.1f} min video")
        except Exception as e:  # noqa: BLE001
            set_status(lecture_id, status="failed", step="Failed", error=str(e)[:500])
            log("process_failed", f"lecture {lecture_id}: {e}", username)


def _index_and_save(lecture_id: int, segments: list[dict], username: str, started: float, what: str,
                    kind: str = "video") -> None:
    """Shared by video and PDF: chunks -> embeddings -> FAISS, then save everything.
    Video: segments are packed into 180-word chunks with overlap.
    PDF: each ~150-word piece is already a chunk, so a chunk never spans two pages
    and every citation points to one exact page."""
    if kind == "pdf":
        chunks = [{"idx": i, **seg} for i, seg in enumerate(segments)]
    else:
        chunks = pipeline.make_chunks(segments)
    set_status(lecture_id, step="Embedding (FAISS)", progress=0.93)
    pipeline.build_index(lecture_id, chunks)
    with get_db() as db:
        db.execute("DELETE FROM segments WHERE lecture_id = ?", (lecture_id,))
        db.execute("DELETE FROM chunks WHERE lecture_id = ?", (lecture_id,))
        db.execute("DELETE FROM docs WHERE lecture_id = ?", (lecture_id,))
        db.executemany("INSERT INTO segments VALUES (?, ?, ?, ?, ?)",
                       [(lecture_id, i, s["start"], s["end"], s["text"]) for i, s in enumerate(segments)])
        db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
                       [(lecture_id, c["idx"], c["start"], c["end"], c["text"]) for c in chunks])
    took = round(time.perf_counter() - started, 1)
    set_status(lecture_id, status="ready", step="Ready", progress=1.0, processing_seconds=took)
    log("processed", f"lecture {lecture_id}: {len(chunks)} chunks, {what} processed in {took}s", username)


# ================================================================== RAG: ask

class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def _retrieve_for(lecture_id: int, question: str, user: dict) -> tuple[list[dict], str]:
    with get_db() as db:
        lecture = get_lecture(db, lecture_id, user)
        if lecture["status"] != "ready":
            raise HTTPException(409, "Lecture is not processed yet")
        chunks = load_chunks(db, lecture_id)
    return pipeline.retrieve(lecture_id, question, chunks), lecture["kind"]


def _save_answer(lecture_id: int, question: str, answer: str, sources: list[dict], t0: float, username: str) -> dict:
    cited = llm.cited_labels(answer, len(sources))
    for i, s in enumerate(sources, start=1):
        s["label"], s["cited"] = f"S{i}", i in cited
    latency = int((time.perf_counter() - t0) * 1000)
    with get_db() as db:
        cur = db.execute(
            "INSERT INTO questions (lecture_id, question, answer, sources, latency_ms) VALUES (?, ?, ?, ?, ?)",
            (lecture_id, question, answer, pipeline.to_json(sources), latency),
        )
    log("ask", f"lecture {lecture_id}: '{question[:80]}' -> {len(sources)} sources, "
        f"cited {[f'S{n}' for n in cited]}, {latency} ms", username)
    return {"id": cur.lastrowid, "question": question, "answer": answer, "sources": sources, "latency_ms": latency}


@app.post("/api/lectures/{lecture_id}/ask")
def ask(lecture_id: int, body: AskIn, user: dict = Depends(current_user)):
    t0 = time.perf_counter()
    sources, kind = _retrieve_for(lecture_id, body.question, user)
    try:
        answer = llm.answer(body.question, sources, kind)
    except Exception as e:  # noqa: BLE001
        log("ask_failed", str(e), user["username"])
        raise HTTPException(502, f"LLM error: {e}") from e
    return _save_answer(lecture_id, body.question, answer, sources, t0, user["username"])


@app.post("/api/lectures/{lecture_id}/ask/stream")
def ask_stream(lecture_id: int, body: AskIn, user: dict = Depends(current_user)):
    """Same as /ask but streams the answer word by word (one JSON object per line):
    {"type":"sources",...}  then many {"type":"token","t":"..."}  then {"type":"done",...}"""
    t0 = time.perf_counter()
    sources, kind = _retrieve_for(lecture_id, body.question, user)

    def line(obj) -> str:
        return json.dumps(obj, ensure_ascii=False) + "\n"

    def generate():
        yield line({"type": "sources", "sources": [{**s, "label": f"S{i}"} for i, s in enumerate(sources, 1)]})
        answer = ""
        try:
            for piece in llm.answer_stream(body.question, sources, kind):
                answer += piece
                yield line({"type": "token", "t": piece})
        except Exception as e:  # noqa: BLE001
            log("ask_failed", str(e), user["username"])
            yield line({"type": "error", "detail": str(e)})
            return
        yield line({"type": "done", **_save_answer(lecture_id, body.question, answer, sources, t0, user["username"])})

    return StreamingResponse(generate(), media_type="application/x-ndjson")


@app.get("/api/lectures/{lecture_id}/questions")
def question_history(lecture_id: int, user: dict = Depends(current_user)):
    with get_db() as db:
        get_lecture(db, lecture_id, user)
        rows = db.execute("SELECT * FROM questions WHERE lecture_id = ? ORDER BY id", (lecture_id,)).fetchall()
    return [{**dict(r), "sources": json.loads(r["sources"])} for r in rows]


# ================================================================== study guide + quiz

@app.get("/api/lectures/{lecture_id}/docs/{kind}")
def get_doc(lecture_id: int, kind: str, user: dict = Depends(current_user)):
    with get_db() as db:
        get_lecture(db, lecture_id, user)
        row = db.execute("SELECT content FROM docs WHERE lecture_id = ? AND kind = ?", (lecture_id, kind)).fetchone()
    return {"kind": kind, "content": json.loads(row["content"]) if row else None}


@app.post("/api/lectures/{lecture_id}/docs/{kind}")
def make_doc(lecture_id: int, kind: str, user: dict = Depends(current_user)):
    if kind not in ("study_guide", "quiz"):
        raise HTTPException(404, "Unknown kind")
    with get_db() as db:
        lecture = get_lecture(db, lecture_id, user)
        if lecture["status"] != "ready":
            raise HTTPException(409, "Lecture is not processed yet")
        chunks = load_chunks(db, lecture_id)
    t0 = time.perf_counter()
    try:
        content = llm.study_guide(chunks, lecture["kind"]) if kind == "study_guide" else llm.quiz(chunks, lecture["kind"])
    except Exception as e:  # noqa: BLE001
        log(f"{kind}_failed", str(e), user["username"])
        raise HTTPException(502, f"LLM error: {e}") from e
    with get_db() as db:
        db.execute("INSERT OR REPLACE INTO docs (lecture_id, kind, content) VALUES (?, ?, ?)",
                   (lecture_id, kind, pipeline.to_json(content)))
    log(kind, f"lecture {lecture_id} in {time.perf_counter() - t0:.0f}s", user["username"])
    return {"kind": kind, "content": content}


# ================================================================== evaluation + logs

class EvalIn(BaseModel):
    lecture_id: int
    tests: list[dict] = Field(min_length=1, max_length=200)
    test_answers: bool = False


@app.post("/api/evaluation")
def run_evaluation(body: EvalIn, user: dict = Depends(current_user)):
    with get_db() as db:
        lecture = get_lecture(db, body.lecture_id, user)
        if lecture["status"] != "ready":
            raise HTTPException(409, "Lecture is not processed yet")
        chunks = load_chunks(db, body.lecture_id)
    for t in body.tests:
        if "question" not in t or "timestamp" not in t:
            raise HTTPException(400, 'Each test needs "question" and "timestamp"')
    try:
        result = evaluation.run(body.lecture_id, chunks, body.tests, body.test_answers, lecture["kind"])
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"Evaluation failed: {e}") from e
    log("evaluation", f"lecture {body.lecture_id}, {result['questions']} questions: "
        f"FAISS hit@6={result['faiss_only']['hit@6']}%, +reranker hit@6={result['faiss_reranker']['hit@6']}%",
        user["username"])
    return result


@app.get("/api/logs")
def get_logs(limit: int = 300, user: dict = Depends(current_user)):
    with get_db() as db:
        rows = db.execute(
            "SELECT * FROM logs WHERE username = ? OR username IS NULL ORDER BY id DESC LIMIT ?",
            (user["username"], min(limit, 1000)),
        ).fetchall()
    return [dict(r) for r in rows]
