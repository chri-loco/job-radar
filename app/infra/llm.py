"""LLM client: OpenAI SDK pointed at llm-gateway, with job-radar's attribution headers."""

import time
from typing import Any

import openai
from openai import AsyncOpenAI

from app.domain.ports import LLMError, LLMReply, Message


class GatewayLLM:
    """``LLMClient`` port over llm-gateway's OpenAI-compatible API.

    Every call carries ``X-LLMGW-Feature`` (and ``X-LLMGW-Prompt-Version``), so the gateway ledger
    splits job-radar's cost by feature. The SDK's own retries are off: the gateway already retries,
    falls back and opens circuit breakers. The model reported is the one that actually answered
    (``X-LLMGW-Served-By``), so a gateway fallback never goes unnoticed.
    """

    def __init__(self, client: AsyncOpenAI, reasoning_effort: str = "low") -> None:
        """Bind the SDK client.

        Args:
            client: ``AsyncOpenAI`` with ``base_url`` = gateway ``/v1`` and the ``llmgw_`` key.
            reasoning_effort: Passed to reasoning models (gpt-oss): ``low`` keeps tokens down.
        """
        self._client = client
        self._reasoning_effort = reasoning_effort

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        feature: str,
        max_tokens: int,
        json_mode: bool = False,
        prompt_version: str = "",
    ) -> LLMReply:
        """Run one chat completion through the gateway.

        Args:
            messages: Conversation.
            model: Model id.
            feature: ``X-LLMGW-Feature``.
            max_tokens: Completion cap (reasoning included).
            json_mode: Ask for a JSON object (``response_format``).
            prompt_version: ``X-LLMGW-Prompt-Version`` (omitted when empty).

        Returns:
            The reply.

        Raises:
            LLMError: On any API, connection or timeout error, or a reply without choices.
        """
        headers = {"X-LLMGW-Feature": feature}
        if prompt_version:
            headers["X-LLMGW-Prompt-Version"] = prompt_version
        extra: dict[str, Any] = {"reasoning_effort": self._reasoning_effort}
        if json_mode:
            extra["response_format"] = {"type": "json_object"}
        started = time.perf_counter()
        try:
            raw = await self._client.chat.completions.with_raw_response.create(
                model=model,
                messages=[m.model_dump() for m in messages],  # type: ignore[misc]
                max_tokens=max_tokens,
                temperature=0,
                extra_headers=headers,
                extra_body=extra,
            )
        except openai.APIStatusError as exc:
            raise LLMError(f"gateway returned HTTP {exc.status_code}: {exc.message}") from exc
        except openai.APIError as exc:
            raise LLMError(f"gateway unreachable: {type(exc).__name__}") from exc
        latency_ms = (time.perf_counter() - started) * 1000
        completion = raw.parse()
        if not completion.choices:
            raise LLMError("gateway reply has no choices")
        served = raw.headers.get("x-llmgw-served-by", "")
        usage = completion.usage
        return LLMReply(
            text=completion.choices[0].message.content or "",
            model=served.split(":", 1)[1] if ":" in served else completion.model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            latency_ms=latency_ms,
            cache=raw.headers.get("x-llmgw-cache", ""),
        )
