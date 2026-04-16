from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from gpu_inference.api import app
from gpu_inference.inference import engine


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def mock_engine_lifecycle():
    """Prevent real vLLM model loading in all tests."""
    with patch.object(engine, "load", return_value=None), \
         patch.object(engine, "unload", return_value=None):
        yield


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


# ── Health ────────────────────────────────────────────────────────────────────

def test_health_returns_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model" in data


# ── Chat completions ───────────────────────────────────────────────────────────

MESSAGES = [{"role": "user", "content": "What is 2+2?"}]


def test_chat_non_stream(client: TestClient) -> None:
    with patch.object(engine, "generate", return_value="4") as mock_gen:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": MESSAGES, "stream": False},
        )
    assert response.status_code == 200
    data = response.json()
    assert data["choices"][0]["message"]["content"] == "4"
    assert data["choices"][0]["message"]["role"] == "assistant"
    mock_gen.assert_called_once()


def test_chat_passes_generation_params(client: TestClient) -> None:
    with patch.object(engine, "generate", return_value="ok") as mock_gen:
        client.post(
            "/v1/chat/completions",
            json={
                "messages": MESSAGES,
                "max_tokens": 256,
                "temperature": 0.1,
                "enable_thinking": False,
            },
        )
    _, kwargs = mock_gen.call_args
    assert kwargs["max_tokens"] == 256
    assert kwargs["temperature"] == 0.1
    assert kwargs["enable_thinking"] is False


def test_chat_empty_messages_returns_422(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={"messages": []},
    )
    assert response.status_code == 422


def test_chat_stream(client: TestClient) -> None:
    async def _fake_stream(*_args, **_kwargs):
        for token in ["Hello", " world"]:
            yield token

    with patch.object(engine, "stream_generate", side_effect=_fake_stream):
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={"messages": MESSAGES, "stream": True},
        ) as response:
            assert response.status_code == 200
            raw = b"".join(response.iter_bytes()).decode()

    assert "data:" in raw
    assert "[DONE]" in raw
    assert "Hello" in raw
    assert "world" in raw
