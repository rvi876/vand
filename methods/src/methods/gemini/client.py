"""Thin OpenRouter client for Gemini, with exponential-backoff retries."""

from __future__ import annotations

import os

from openai import OpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)


DEFAULT_MODEL = "google/gemini-3.1-pro-preview"


def make_client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY env var is not set.")
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        default_headers={
            "HTTP-Referer": "https://github.com/cvpr-vand/vand-2026",
            "X-Title": "VAND 4.0 Retail OTS",
        },
    )


@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=2, min=2, max=60),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def call_vlm(
    client: OpenAI,
    messages: list[dict],
    *,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 10000,
    temperature: float | None = 0.0,
    reasoning_effort: str | None = None,
) -> tuple[str, dict]:
    """Send a chat completion request. Returns (assistant_text, usage_info).

    usage_info: prompt_tokens, completion_tokens, reasoning_tokens, cost.
    """
    kwargs: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    extra_body: dict = {}
    if reasoning_effort:
        extra_body["reasoning"] = {"effort": reasoning_effort}
    if extra_body:
        kwargs["extra_body"] = extra_body
    resp = client.chat.completions.create(**kwargs)
    content = resp.choices[0].message.content
    if not content:
        raise RuntimeError(f"Empty response from {model}")
    usage = resp.usage
    cost = 0.0
    cost_details = getattr(usage, "cost_details", None) or {}
    if cost_details:
        cost = float(cost_details.get("upstream_inference_cost", 0.0))
    info = {
        "prompt_tokens": getattr(usage, "prompt_tokens", 0),
        "completion_tokens": getattr(usage, "completion_tokens", 0),
        "reasoning_tokens": (
            getattr(
                getattr(usage, "completion_tokens_details", None),
                "reasoning_tokens",
                0,
            )
            or 0
        ),
        "cost": cost,
    }
    return content, info
