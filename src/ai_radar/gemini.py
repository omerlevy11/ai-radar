"""Gemini provider for the classifier, using the google-genai SDK."""

import os
from typing import Any

from google import genai
from google.genai import errors, types

from ai_radar.classify import LLMResponse, ProviderError

DEFAULT_MODEL = "gemini-3.5-flash-lite"
API_KEY_ENV = "GEMINI_API_KEY"


class GeminiProvider:
    def __init__(self, client: Any, model: str = DEFAULT_MODEL) -> None:
        self._client = client
        self._model = model

    @classmethod
    def from_env(cls, model: str = DEFAULT_MODEL) -> "GeminiProvider":
        api_key = os.environ.get(API_KEY_ENV)
        if not api_key:
            raise ProviderError(f"set the {API_KEY_ENV} environment variable")
        return cls(genai.Client(api_key=api_key), model)

    def complete(self, system: str, user: str, schema: dict[str, object]) -> LLMResponse:
        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_json_schema=schema,
            temperature=0,
        )
        try:
            response = self._client.models.generate_content(
                model=self._model, contents=user, config=config
            )
        except errors.APIError as exc:
            retryable = exc.code == 429 or exc.code >= 500
            raise ProviderError(f"Gemini API error {exc.code}", retryable=retryable) from exc
        if not response.text:
            raise ProviderError("empty response from Gemini")
        usage = response.usage_metadata
        return LLMResponse(
            text=response.text,
            input_tokens=(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=(
                (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
                if usage
                else 0
            ),
        )
