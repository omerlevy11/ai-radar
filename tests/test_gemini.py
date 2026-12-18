from types import SimpleNamespace
from typing import Any

import pytest

from ai_radar.classify import ProviderError
from ai_radar.gemini import DEFAULT_MODEL, GeminiProvider


class FakeModels:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.kwargs: dict[str, Any] = {}

    def generate_content(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if self.error is not None:
            raise self.error
        return self.response


def _response(text: str | None = "{}") -> Any:
    usage = SimpleNamespace(prompt_token_count=11, candidates_token_count=5, thoughts_token_count=2)
    return SimpleNamespace(text=text, usage_metadata=usage)


def test_missing_api_key_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ProviderError, match="GEMINI_API_KEY"):
        GeminiProvider.from_env()


def test_request_uses_json_schema_and_no_tools() -> None:
    models = FakeModels(response=_response('{"ok": true}'))
    provider = GeminiProvider(client=SimpleNamespace(models=models))

    reply = provider.complete("system text", "user data", {"type": "object"})

    config = models.kwargs["config"]
    assert models.kwargs["model"] == DEFAULT_MODEL
    assert models.kwargs["contents"] == "user data"
    assert config.system_instruction == "system text"
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == {"type": "object"}
    assert config.tools is None
    assert reply.text == '{"ok": true}'
    assert reply.input_tokens == 11
    assert reply.output_tokens == 7


def test_api_errors_become_provider_errors() -> None:
    from google.genai import errors

    models = FakeModels(error=errors.APIError(503, {"error": {"message": "overloaded"}}))
    provider = GeminiProvider(client=SimpleNamespace(models=models))

    with pytest.raises(ProviderError):
        provider.complete("s", "u", {})


def test_empty_response_text_is_a_provider_error() -> None:
    provider = GeminiProvider(client=SimpleNamespace(models=FakeModels(response=_response(None))))

    with pytest.raises(ProviderError, match="empty"):
        provider.complete("s", "u", {})
