"""Groq (cloud, free) / OpenAI (cloud, paid) / Ollama (local) switching."""
import pytest
from fastapi.testclient import TestClient

from app import config, llm


def test_auto_uses_groq_only_when_key_is_set(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "auto")
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    assert llm.current_provider() == "ollama" and llm.available() == ["ollama"]
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test")
    assert llm.current_provider() == "groq"
    assert llm.provider_info() == ("groq", config.GROQ_MODEL)


def test_env_and_switch_choices(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test")
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    assert llm.current_provider() == "ollama"
    llm.set_provider("groq")  # top-bar switch wins over .env
    assert llm.current_provider() == "groq"
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    assert llm.current_provider() == "ollama"  # key removed: falls back safely
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        llm.set_provider("groq")


def test_clear_error_when_groq_unreachable(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test")
    monkeypatch.setattr(llm, "GROQ_URL", "http://127.0.0.1:9/v1")
    with pytest.raises(RuntimeError, match="Can't reach Groq"):
        llm.real_chat([{"role": "user", "content": "hi"}])


def test_switch_api(monkeypatch):
    from app.main import app

    with TestClient(app) as c:
        c.post("/api/register", json={"username": "switcher", "password": "secret123"})
        state = c.get("/api/llm").json()
        assert state["current"] == "ollama"
        assert {o["id"]: o["available"] for o in state["options"]} == {"groq": False, "openai": False, "ollama": True}
        assert c.post("/api/llm", json={"provider": "groq"}).status_code == 400

        monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test")
        assert c.post("/api/llm", json={"provider": "groq"}).json()["current"] == "groq"
        assert c.get("/api/me").json()["llm"].startswith("groq")
        assert c.post("/api/llm", json={"provider": "ollama"}).json()["current"] == "ollama"
        assert "llm_switch" in [x["action"] for x in c.get("/api/logs").json()]


def test_openai_key_only(monkeypatch):
    """Only an OpenAI key: auto uses OpenAI; Groq stays unavailable; Ollama always available."""
    monkeypatch.setattr(config, "LLM_PROVIDER", "auto")
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    monkeypatch.setattr(config, "OPENAI_API_KEY", "sk-test")
    assert llm.available() == ["openai", "ollama"]
    assert llm.provider_info() == ("openai", config.OPENAI_MODEL)
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        llm.set_provider("groq")
    llm.set_provider("ollama")
    assert llm.current_provider() == "ollama"
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test")
    llm.set_provider("openai")
    assert llm.current_provider() == "openai"  # explicit choice beats auto order


def test_openai_request_shape_and_retry(monkeypatch):
    """Reasoning models get max_completion_tokens with headroom; rejected optional settings are dropped and retried."""
    import httpx
    from openai import BadRequestError

    calls = []

    class FakeCompletions:
        def create(self, **kw):
            calls.append(kw)
            if len(calls) == 1:
                raise BadRequestError("unsupported parameter: temperature",
                                      response=httpx.Response(400, request=httpx.Request("POST", "http://x")), body=None)
            msg = type("M", (), {"content": " hello "})()
            return type("R", (), {"choices": [type("C", (), {"message": msg})()]})()

    class FakeClient:
        def __init__(self, **kw):
            self.chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(config, "OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(llm, "OpenAI", FakeClient)
    llm.set_provider("openai")
    assert llm.real_chat([{"role": "user", "content": "hi"}], max_tokens=300, json_mode=True) == "hello"
    first, second = calls
    assert first["model"] == config.OPENAI_MODEL and first["max_completion_tokens"] == 1800
    assert "max_tokens" not in first and first["response_format"] == {"type": "json_object"}
    assert "response_format" not in second and "reasoning_effort" not in second


def test_clear_error_when_openai_unreachable(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(llm, "OPENAI_URL", "http://127.0.0.1:9/v1")
    llm.set_provider("openai")
    with pytest.raises(RuntimeError, match="Can't reach OpenAI"):
        llm.real_chat([{"role": "user", "content": "hi"}])
