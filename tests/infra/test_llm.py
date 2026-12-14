import json

import httpx2
import pytest
from openai import AsyncOpenAI

from app.domain.ports import LLMError, Message
from app.infra.llm import GatewayLLM

COMPLETION = {
    "id": "1",
    "object": "chat.completion",
    "created": 0,
    "model": "openai/gpt-oss-120b",
    "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "{}"}}
    ],
    "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
}


def _llm(handler, effort="low"):
    client = AsyncOpenAI(
        api_key="llmgw_test",
        base_url="http://gw.test/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    return GatewayLLM(client, effort)


MESSAGES = [Message(role="system", content="s"), Message(role="user", content="u")]


async def test_sends_attribution_headers_json_mode_and_reasoning_effort():
    seen = {}

    def handler(request):
        seen["headers"] = request.headers
        seen["body"] = json.loads(request.content)
        return httpx2.Response(
            200,
            json=COMPLETION,
            headers={"X-LLMGW-Cache": "miss", "X-LLMGW-Served-By": "groq:openai/gpt-oss-120b"},
        )

    reply = await _llm(handler, "medium").complete(
        MESSAGES,
        model="openai/gpt-oss-120b",
        feature="extraction",
        max_tokens=99,
        json_mode=True,
        prompt_version="extract.v1",
    )

    assert seen["headers"]["x-llmgw-feature"] == "extraction"
    assert seen["headers"]["x-llmgw-prompt-version"] == "extract.v1"
    assert seen["headers"]["authorization"] == "Bearer llmgw_test"
    body = seen["body"]
    assert (
        body["response_format"] == {"type": "json_object"} and body["reasoning_effort"] == "medium"
    )
    assert body["temperature"] == 0 and body["max_tokens"] == 99
    assert body["messages"] == [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
    ]
    assert (reply.text, reply.model, reply.prompt_tokens, reply.completion_tokens, reply.cache) == (
        "{}",
        "openai/gpt-oss-120b",
        120,
        30,
        "miss",
    )
    assert reply.latency_ms >= 0


async def test_reports_the_model_that_actually_served_after_a_fallback():
    def handler(request):
        body = json.loads(request.content)
        assert "response_format" not in body and "x-llmgw-prompt-version" not in request.headers
        return httpx2.Response(
            200, json=COMPLETION, headers={"X-LLMGW-Served-By": "groq:openai/gpt-oss-20b"}
        )

    reply = await _llm(handler).complete(
        MESSAGES, model="openai/gpt-oss-120b", feature="f", max_tokens=1
    )

    assert reply.model == "openai/gpt-oss-20b"


async def test_without_gateway_headers_uses_the_completion_model_and_no_usage():
    payload = dict(COMPLETION, usage=None)
    payload["choices"] = [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": None}}
    ]

    reply = await _llm(lambda r: httpx2.Response(200, json=payload)).complete(
        MESSAGES, model="m", feature="f", max_tokens=1
    )

    assert (reply.text, reply.model, reply.prompt_tokens, reply.cache) == (
        "",
        "openai/gpt-oss-120b",
        0,
        "",
    )


async def test_http_errors_become_llm_errors():
    def handler(request):
        return httpx2.Response(
            429, json={"error": {"message": "budget exceeded", "type": "insufficient_quota"}}
        )

    with pytest.raises(LLMError, match="HTTP 429"):
        await _llm(handler).complete(MESSAGES, model="m", feature="f", max_tokens=1)


async def test_connection_errors_become_llm_errors():
    def handler(request):
        raise httpx2.ConnectError("refused", request=request)

    with pytest.raises(LLMError, match="unreachable"):
        await _llm(handler).complete(MESSAGES, model="m", feature="f", max_tokens=1)


async def test_reply_without_choices_is_an_error():
    payload = dict(COMPLETION, choices=[])

    with pytest.raises(LLMError, match="no choices"):
        await _llm(lambda r: httpx2.Response(200, json=payload)).complete(
            MESSAGES, model="m", feature="f", max_tokens=1
        )
