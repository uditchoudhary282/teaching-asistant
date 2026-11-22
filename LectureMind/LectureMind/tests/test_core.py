from app.evaluation import first_hit_rank, parse_time, summarise
from app.llm import cited_labels
from app.pipeline import make_chunks, timestamp


def segs(n, words=20):
    return [{"start": i * 6.0, "end": (i + 1) * 6.0, "text": " ".join(f"w{i}_{j}" for j in range(words))} for i in range(n)]


def test_timestamp():
    assert timestamp(65) == "01:05"
    assert timestamp(3725) == "01:02:05"


def test_chunks_have_exact_boundaries_and_cover_everything():
    s = segs(50)
    chunks = make_chunks(s)
    assert chunks[0]["start"] == 0 and chunks[-1]["end"] == s[-1]["end"]
    assert all(len(c["text"].split()) >= 180 for c in chunks[:-1])
    assert sum(1 for c in chunks if c["end"] == s[-1]["end"]) == 1  # no duplicate tail chunks
    assert [c["idx"] for c in chunks] == list(range(len(chunks)))


def test_chunks_overlap_about_45_words():
    chunks = make_chunks(segs(50))
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert 40 <= len(set(a["text"].split()) & set(b["text"].split())) <= 80


def test_empty_and_short():
    assert make_chunks([]) == []
    assert len(make_chunks(segs(2))) == 1


def test_cited_labels_ignores_made_up_sources():
    assert cited_labels("a [S2] b [S1] c [S2] d [S9]", n_sources=6) == [2, 1]


def test_eval_metrics():
    assert parse_time("01:05") == 65 and parse_time("1:00:00") == 3600 and parse_time(12) == 12
    results = [{"start": 0, "end": 60}, {"start": 60, "end": 120}]
    assert first_hit_rank(results, 90) == 2
    assert first_hit_rank(results, 500) is None
    m = summarise([1, 2, None, 4])
    assert m["hit@1"] == 25.0 and m["hit@3"] == 50.0 and m["hit@6"] == 75.0
    assert m["mrr"] == round((1 + 0.5 + 0.25) / 4, 3)


def test_long_lecture_study_guide_fits_small_model(monkeypatch):
    """60 chunks -> 10 parts -> notes are merged in rounds until <= 4, then one final call."""
    from app import llm

    calls = []

    def fake_chat(messages, max_tokens=1200, json_mode=False):
        calls.append(messages[-1]["content"][:30])
        return "- note [01:00]"

    monkeypatch.setattr(llm, "chat", fake_chat)
    chunks = [{"idx": i, "start": i * 60.0, "end": i * 60.0 + 70, "text": f"part {i}"} for i in range(60)]
    llm.study_guide(chunks)
    assert len(calls) == 10 + 3 + 1  # 10 summaries, 3 merges (10 -> 3 notes), 1 final guide


def test_clear_error_when_ollama_is_not_running(monkeypatch):
    import pytest

    from app import config, llm

    monkeypatch.setattr(config, "OLLAMA_URL", "http://127.0.0.1:9/v1")  # nothing listens here
    with pytest.raises(RuntimeError, match="Ollama is not running"):
        llm.real_chat([{"role": "user", "content": "hi"}])


def test_load_wav_reads_ffmpeg_audio(tmp_path):
    """Whisper gets a float array in [-1, 1] at 16 kHz, so it never needs PyAV."""
    import subprocess

    from app.pipeline import extract_audio, load_wav

    video = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                    "-f", "lavfi", "-i", "color=c=black:s=64x64:d=2", "-shortest", str(video)], check=True)
    audio = load_wav(extract_audio(video, 999))
    assert audio.dtype.name == "float32" and 31000 < len(audio) < 33000  # ~2 s * 16000
    assert 0.1 < abs(audio).max() <= 1.0
