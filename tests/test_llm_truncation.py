"""大模型「思考过程吃光 token 预算」的回归测试。

**不调用真实 API**（避免网络依赖与计费）。

背景：MiniMax 推理模型（M3.1-Flash / M3）把思考过程放在 ``reasoning_content``
字段，``content`` 才是最终答案。思考很长时 max_tokens 被吃光，响应变成
``finish_reason='length'`` + ``content=''``，旧实现直接报「响应结构异常」，
用户看到的就是「AI 点评失败」。
"""

from __future__ import annotations

import json

import pytest

from photocurator.llm.cache import ReviewService
from photocurator.llm.provider import (
    OpenAICompatProvider,
    ProviderError,
    TruncatedResponse,
    extract_json,
)


def _resp(content: str, reasoning: str = "", finish_reason: str = "stop") -> dict:
    return {
        "model": "MiniMax-M3.1-Flash",
        "choices": [{
            "index": 0,
            "finish_reason": finish_reason,
            "message": {
                "role": "assistant",
                "content": content,
                "reasoning_content": reasoning,
            },
        }],
        "usage": {"prompt_tokens": 100, "completion_tokens": 2000},
    }


def _provider(monkeypatch: pytest.MonkeyPatch, responses: list[dict]) -> OpenAICompatProvider:
    """构造一个 provider，其 ``_post`` 按顺序返回预设响应。"""
    p = OpenAICompatProvider(base_url="https://example.test/v1", api_key="k", model="m")
    calls: list[dict] = []

    def fake_post(payload: dict) -> dict:
        calls.append(payload)
        return responses[min(len(calls) - 1, len(responses) - 1)]

    monkeypatch.setattr(p, "_post", fake_post)
    p._test_calls = calls  # type: ignore[attr-defined]
    return p


# ---------------------------------------------------------------------------
# provider 层
# ---------------------------------------------------------------------------
def test_parse_falls_back_to_reasoning_content(monkeypatch: pytest.MonkeyPatch) -> None:
    """content 为空但 reasoning_content 里有 JSON 时，应能解析出来。"""
    payload = {
        "category": "cos",
        "dimensions": {"technical": 80, "perceptual": 78, "composition": 82, "aesthetic": 79},
        "comment": "造型完整", "issues": [], "post_process": [], "keep": True,
    }
    p = _provider(monkeypatch, [_resp("", reasoning=json.dumps(payload, ensure_ascii=False))])
    resp = p._parse(_resp("", reasoning=json.dumps(payload, ensure_ascii=False)), 1.0)
    obj = extract_json(resp.content)
    assert obj is not None
    assert obj["category"] == "cos"


def test_parse_raises_truncated_on_length_without_json(monkeypatch: pytest.MonkeyPatch) -> None:
    """finish_reason=length 且没有 JSON → 抛 TruncatedResponse（可重试）。"""
    p = _provider(monkeypatch, [_resp("", reasoning="还在思考…", finish_reason="length")])
    with pytest.raises(TruncatedResponse) as exc:
        p._parse(_resp("", reasoning="还在思考…", finish_reason="length"), 1.0)
    assert "截断" in str(exc.value)


def test_parse_length_with_valid_json_does_not_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    """截断但 JSON 已完整写出 → 不应报错（内容可用）。"""
    body = json.dumps({"category": "portrait"}, ensure_ascii=False)
    p = _provider(monkeypatch, [_resp(body, finish_reason="length")])
    resp = p._parse(_resp(body, finish_reason="length"), 1.0)
    assert extract_json(resp.content) is not None


def test_chat_with_image_retries_with_larger_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """被截断时应自动加倍 max_tokens 重试一次。"""
    good = json.dumps({"category": "cos"}, ensure_ascii=False)
    p = _provider(monkeypatch, [
        _resp("", reasoning="思考中", finish_reason="length"),
        _resp(good),
    ])
    resp = p.chat_with_image("prompt", "b64", detail="low")
    assert extract_json(resp.content) is not None
    calls = p._test_calls  # type: ignore[attr-defined]
    assert len(calls) == 2, "应发起两次请求"
    assert calls[1]["max_tokens"] == calls[0]["max_tokens"] * 2, "重试时应加倍预算"


def test_chat_with_image_default_budget_is_generous(monkeypatch: pytest.MonkeyPatch) -> None:
    """默认 max_tokens 必须够容纳思考过程 + JSON 正文。"""
    p = _provider(monkeypatch, [_resp('{"a":1}')])
    p.chat_with_image("prompt", "b64", detail="low")
    calls = p._test_calls  # type: ignore[attr-defined]
    assert calls[0]["max_tokens"] >= 8000


def test_parse_missing_choices_still_raises_provider_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """结构完全异常时仍抛 ProviderError（不是 TruncatedResponse）。"""
    p = _provider(monkeypatch, [_resp("")])
    with pytest.raises(ProviderError):
        p._parse({"choices": []}, 1.0)


# ---------------------------------------------------------------------------
# service 层
# ---------------------------------------------------------------------------
def test_review_photo_reports_empty_content(monkeypatch: pytest.MonkeyPatch) -> None:
    """模型返回空内容时，错误信息要明确（而不是「无法解析为 JSON」）。"""
    class FakeProvider:
        model = "m"

        def chat_with_image(self, prompt, image_b64, detail="low"):
            from photocurator.llm.provider import LLMResponse

            return LLMResponse(content="", raw="")

    svc = ReviewService(FakeProvider())  # type: ignore[arg-type]
    out = svc.review_photo(1, "sha", "b64")
    assert out.ok is False
    assert "空内容" in (out.error or "")


def test_review_photo_error_mentions_truncation_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    """截断导致的失败，错误信息要指向 max_tokens。"""
    class FakeProvider:
        model = "m"

        def chat_with_image(self, prompt, image_b64, detail="low"):
            raise TruncatedResponse("模型输出被 max_tokens 截断")

    svc = ReviewService(FakeProvider())  # type: ignore[arg-type]
    out = svc.review_photo(1, "sha", "b64")
    assert out.ok is False
    assert "截断" in (out.error or "")
