"""Evaluation: how often does retrieval find the right moment of the lecture?

Test set = list of {"question": "...", "timestamp": "12:34"}, where timestamp is the moment
in the video where the answer is said. A retrieved chunk is a HIT if it covers that moment.
Using timestamps (not chunk IDs) means the test set still works if chunk size changes.

Compares two setups on the same questions:
    A) FAISS only           B) FAISS + Cross-Encoder reranker (what the app uses)
"""
import time

from . import llm
from .pipeline import retrieve

TOLERANCE_S = 5.0  # allow a few seconds of slack around chunk boundaries


def parse_time(value) -> float:
    if isinstance(value, int | float):
        return float(value)
    total = 0.0
    for part in str(value).strip().split(":"):
        total = total * 60 + float(part)
    return total


def covers(chunk: dict, t: float, tolerance: float = TOLERANCE_S) -> bool:
    return chunk["start"] - tolerance <= t <= chunk["end"] + tolerance


def first_hit_rank(results: list[dict], t: float, tolerance: float = TOLERANCE_S) -> int | None:
    for rank, chunk in enumerate(results, start=1):
        if covers(chunk, t, tolerance):
            return rank
    return None


def summarise(ranks: list[int | None]) -> dict:
    n = len(ranks) or 1
    return {
        "hit@1": round(sum(1 for r in ranks if r and r <= 1) / n * 100, 1),
        "hit@3": round(sum(1 for r in ranks if r and r <= 3) / n * 100, 1),
        "hit@6": round(sum(1 for r in ranks if r and r <= 6) / n * 100, 1),
        "mrr": round(sum(1 / r for r in ranks if r) / n, 3),
    }


def run(lecture_id: int, chunks: list[dict], tests: list[dict], test_answers: bool = False, kind: str = "video") -> dict:
    """For PDFs, "timestamp" in the test set is the page number and must match exactly."""
    tol = 0.0 if kind == "pdf" else TOLERANCE_S
    rows, ranks_faiss, ranks_rerank = [], [], []
    answered = cited = cited_right = refused = 0
    t0 = time.perf_counter()

    for item in tests:
        q, t = item["question"], parse_time(item["timestamp"])
        faiss_only = retrieve(lecture_id, q, chunks, use_reranker=False)
        reranked = retrieve(lecture_id, q, chunks, use_reranker=True)
        r_faiss, r_rerank = first_hit_rank(faiss_only, t, tol), first_hit_rank(reranked, t, tol)
        ranks_faiss.append(r_faiss)
        ranks_rerank.append(r_rerank)
        row = {"question": q, "timestamp": item["timestamp"], "rank_faiss": r_faiss, "rank_reranked": r_rerank}

        if test_answers:
            text = llm.answer(q, reranked, kind)
            labels = llm.cited_labels(text, len(reranked))
            answered += 1
            refused += llm.REFUSAL.lower()[:30] in text.lower()
            cited += bool(labels)
            right = any(covers(reranked[n - 1], t, tol) for n in labels)
            cited_right += right
            row.update(answer=text, cited=[f"S{n}" for n in labels], cited_right_moment=right)
        rows.append(row)

    result = {
        "questions": len(tests),
        "faiss_only": summarise(ranks_faiss),
        "faiss_reranker": summarise(ranks_rerank),
        "seconds": round(time.perf_counter() - t0, 1),
        "rows": rows,
    }
    if test_answers and answered:
        result["answers"] = {
            "cited_any_source_%": round(cited / answered * 100, 1),
            "cited_correct_moment_%": round(cited_right / answered * 100, 1),
            "refused_%": round(refused / answered * 100, 1),
        }
    return result
