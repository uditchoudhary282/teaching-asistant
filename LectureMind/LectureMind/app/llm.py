"""LLM calls + prompts. Three interchangeable providers, switchable in the top bar:

    groq    cloud, free tier, needs GROQ_API_KEY in .env   (~1-2 s per answer)
    openai  cloud, PAID per use, needs OPENAI_API_KEY      (~1-3 s per answer)
    ollama  local, free, offline, no key                   (slower on a laptop CPU)

All three speak the OpenAI API format, so one openai client works for all of them;
only the base URL, key and model change."""
import json
import re

from openai import (
    APIConnectionError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    OpenAI,
    RateLimitError,
)

from . import config
from .pipeline import timestamp

REFUSAL = "I couldn't find that information in the indexed lecture."
GROQ_URL = "https://api.groq.com/openai/v1"
OPENAI_URL = "https://api.openai.com/v1"

# id -> how to reach it. "key" is the .env variable that must be filled in (None = no key needed).
PROVIDERS = {
    "groq": {"label": "⚡ Groq (cloud, free tier)", "name": "Groq", "key": "GROQ_API_KEY", "model": "GROQ_MODEL"},
    "openai": {"label": "💳 OpenAI (cloud, paid)", "name": "OpenAI", "key": "OPENAI_API_KEY", "model": "OPENAI_MODEL"},
    "ollama": {"label": "🏠 Ollama (local, free)", "name": "Ollama", "key": None, "model": "OLLAMA_MODEL"},
}
AUTO_ORDER = ["groq", "openai", "ollama"]  # "auto" picks the first one that has a key

_chosen: str | None = None  # set from the top-bar switch; None = use .env setting


def _key(name: str) -> str:
    env = PROVIDERS[name]["key"]
    return getattr(config, env) if env else "ollama"


def model_of(name: str) -> str:
    return getattr(config, PROVIDERS[name]["model"])


def available() -> list[str]:
    return [n for n in AUTO_ORDER if PROVIDERS[n]["key"] is None or _key(n)]


def current_provider() -> str:
    """Top-bar choice first, then LLM_PROVIDER in .env. "auto" = Groq, else OpenAI, else Ollama."""
    choice = _chosen or config.LLM_PROVIDER
    if choice in available():
        return choice
    return available()[0]


def set_provider(name: str) -> None:
    global _chosen
    if name not in PROVIDERS:
        raise ValueError(f"Unknown provider '{name}'")
    if name not in available():
        raise ValueError(f"Add {PROVIDERS[name]['key']} to the .env file and restart to use {PROVIDERS[name]['name']}.")
    _chosen = name


def provider_info() -> tuple[str, str]:
    name = current_provider()
    return name, model_of(name)


def _create(messages: list[dict], max_tokens: int, **extra):
    name, model = provider_info()
    label = PROVIDERS[name]["name"]
    if name == "ollama":
        client = OpenAI(api_key="ollama", base_url=config.OLLAMA_URL)  # Ollama ignores the key
        params = {"temperature": 0.2, "max_tokens": max_tokens}
    else:
        client = OpenAI(api_key=_key(name), base_url=GROQ_URL if name == "groq" else OPENAI_URL, max_retries=4)
        # Cloud models (gpt-oss, GPT-5.x) are reasoning models: their hidden "thinking" counts against the
        # token limit, so give extra room and keep the thinking short. Unsupported options are dropped below.
        params = {"max_completion_tokens": max_tokens + 1500, "reasoning_effort": "low"}
        if name == "groq":
            params["temperature"] = 0.2
    params.update(extra)
    try:
        try:
            return client.chat.completions.create(model=model, messages=messages, **params)
        except BadRequestError:
            # a model may reject an optional setting (JSON mode, temperature, reasoning_effort): retry without them
            for optional in ("response_format", "temperature", "reasoning_effort"):
                params.pop(optional, None)
            return client.chat.completions.create(model=model, messages=messages, **params)
    except APIConnectionError:
        if name == "ollama":
            raise RuntimeError("Ollama is not running. Open the Ollama app (or run: ollama serve) and try again.") from None
        raise RuntimeError(f"Can't reach {label}. Check your internet, or switch to Ollama in the top bar.") from None
    except AuthenticationError:
        raise RuntimeError(f"{label} rejected the API key. Check {PROVIDERS[name]['key']} in .env and restart.") from None
    except RateLimitError:
        hint = "Check billing/credits on platform.openai.com" if name == "openai" else "Wait a minute"
        raise RuntimeError(f"{label} limit reached. {hint}, or switch to Ollama in the top bar.") from None
    except NotFoundError:
        if name == "ollama":
            raise RuntimeError(f"Model not downloaded. Run: ollama pull {model}") from None
        raise RuntimeError(f"{label} model '{model}' not found. Set {PROVIDERS[name]['model']} in .env.") from None
    except BadRequestError as e:
        raise RuntimeError(f"{label} refused the request: {e}") from None


def chat(messages: list[dict], max_tokens: int = 1200, json_mode: bool = False) -> str:
    extra = {"response_format": {"type": "json_object"}} if json_mode else {}
    response = _create(messages, max_tokens, **extra)
    return (response.choices[0].message.content or "").strip()


def where(item: dict, kind: str = "video") -> str:
    """Location label: '04:10' for videos, 'p.4' for PDFs (start holds the page number)."""
    return f"p.{int(item['start'])}" if kind == "pdf" else timestamp(item["start"])


# ------------------------------------------------------------------ Ask (prompt from the notebook)

ANSWER_SYSTEM = f"""You are LectureMind, an expert AI teaching assistant.

Answer using ONLY the supplied lecture evidence.

Rules:
1. Never invent information.
2. Never invent timestamps or page numbers.
3. Cite evidence using [S1], [S2], etc.
4. Explain technical concepts clearly.
5. If evidence is insufficient, say: "{REFUSAL}"
6. Keep answers educational and reasonably concise."""


def answer_messages(question: str, sources: list[dict], kind: str = "video") -> list[dict]:
    if kind == "pdf":
        evidence = "\n\n".join(f"[S{i}]\nPage: {int(s['start'])}\nText: {s['text']}" for i, s in enumerate(sources, 1))
    else:
        evidence = "\n\n".join(
            f"[S{i}]\nTimestamp: {timestamp(s['start'])} → {timestamp(s['end'])}\nTranscript: {s['text']}"
            for i, s in enumerate(sources, start=1)
        )
    prompt = f"STUDENT QUESTION:\n{question}\n\nLECTURE EVIDENCE:\n{evidence}\n\nAnswer the question using only the evidence."
    return [{"role": "system", "content": ANSWER_SYSTEM}, {"role": "user", "content": prompt}]


def answer(question: str, sources: list[dict], kind: str = "video") -> str:
    if not sources:
        return REFUSAL
    return chat(answer_messages(question, sources, kind))


def answer_stream(question: str, sources: list[dict], kind: str = "video"):
    """Same as answer(), but yields the text piece by piece (ChatGPT-style typing)."""
    if not sources:
        yield REFUSAL
        return
    for chunk in _create(answer_messages(question, sources, kind), 1200, stream=True):
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def cited_labels(text: str, n_sources: int) -> list[int]:
    """Which [S#] labels the answer actually used (ignores made-up ones like [S9])."""
    found = []
    for m in re.finditer(r"\[S(\d+)\]", text):
        n = int(m.group(1))
        if 1 <= n <= n_sources and n not in found:
            found.append(n)
    return found


# ------------------------------------------------------------------ Study guide + quiz
# The notebook used only 10-15 evenly spaced chunks. Here we read the WHOLE lecture
# in parts (map), then combine the notes (reduce), so nothing in the middle is skipped.

def _parts(chunks: list[dict], size: int = 6) -> list[list[dict]]:
    return [chunks[i:i + size] for i in range(0, len(chunks), size)]


def study_guide(chunks: list[dict], kind: str = "video") -> str:
    notes = []
    for part in _parts(chunks):
        text = "\n\n".join(f"[{where(c, kind)}] {c['text']}" for c in part)
        notes.append(chat([
            {"role": "system", "content": "You are an expert academic tutor."},
            {"role": "user", "content": "Summarise this part of a lecture into revision notes. Keep definitions, "
             "formulas and examples. Keep the [labels] (timestamps or pages) next to the points they support. "
             f"Use ONLY the transcript.\n\n{text}"},
        ], max_tokens=400))
    # combine notes in groups of 4 until they fit in one prompt (small local models have short memory)
    while len(notes) > 4:
        notes = [
            chat([{"role": "system", "content": "You are an expert academic tutor."},
                  {"role": "user", "content": "Merge these lecture notes into shorter notes. Keep the [labels] "
                   "(timestamps or pages).\n\n" + "\n\n---\n\n".join(group)}], max_tokens=500)
            for group in (notes[i:i + 4] for i in range(0, len(notes), 4))
        ]
    prompt = (
        "Create a concise study guide from these lecture notes. Use ONLY the notes and keep the [labels] "
        "(timestamps like [12:34] or pages like [p.4]).\n"
        "Sections: # Lecture Overview, # Key Concepts, # Important Definitions, # Important Formulas, # Examples, "
        "# Exam Important Points, # Common Mistakes, # Quick Revision Questions.\n\nNOTES:\n" + "\n\n---\n\n".join(notes)
    )
    return chat([{"role": "system", "content": "You are an expert academic tutor."},
                 {"role": "user", "content": prompt}], max_tokens=1500)


def quiz(chunks: list[dict], kind: str = "video") -> list[dict]:
    facts = []
    for part in _parts(chunks):
        text = "\n\n".join(f"[C{c['idx']}] {c['text']}" for c in part)
        facts.append(chat([
            {"role": "system", "content": "You are an expert technical educator."},
            {"role": "user", "content": "List the 3-5 most testable facts in this lecture part. End each line with "
             f"the [C#] label it came from. Use ONLY the transcript.\n\n{text}"},
        ], max_tokens=250))
    lines = [ln for f in facts for ln in f.splitlines() if ln.strip()]
    if len(lines) > 40:  # keep the prompt small: 40 facts spread over the whole lecture
        lines = [lines[round(i * (len(lines) - 1) / 39)] for i in range(40)]
    prompt = (
        "Create a 10-question quiz from the lecture facts below: 5 mcq, 3 conceptual, 2 application.\n"
        'Return ONLY JSON: {"questions": [{"type": "mcq|conceptual|application", "question": "...", '
        '"options": ["A","B","C","D"] (mcq only, else []), "answer": "exact correct option text or model answer", '
        '"explanation": "...", "source": "C<number>"}]}\n\nFACTS:\n' + "\n".join(lines)
    )
    raw = chat([{"role": "system", "content": "You are an expert technical educator."},
                {"role": "user", "content": prompt}], max_tokens=2000, json_mode=True)
    data = _parse_json(raw)
    by_idx = {c["idx"]: c for c in chunks}
    questions = []
    for q in data.get("questions", []):
        src = by_idx.get(_to_int(q.get("source")))
        questions.append({
            "type": q.get("type", "conceptual"),
            "question": q.get("question", ""),
            "options": q.get("options") or [],
            "answer": q.get("answer", ""),
            "explanation": q.get("explanation", ""),
            "start": src["start"] if src else None,
        })
    return questions


def _parse_json(raw: str) -> dict:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        return json.loads(m.group(0)) if m else {"questions": []}


def _to_int(value) -> int | None:
    try:
        return int(str(value).strip().lstrip("[C").rstrip("]"))
    except (TypeError, ValueError):
        return None
