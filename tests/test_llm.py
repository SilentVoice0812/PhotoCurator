"""大模型层测试：JSON 提取、Prompt 校验、图片压缩、缓存。

**不调用真实 API**（避免网络依赖与计费）；真实连通性由 ``llm-check`` 命令验证。
"""

from __future__ import annotations

import io

import pytest
from PIL import Image

from photocurator.llm.cache import CostTracker, ReviewService
from photocurator.llm.imageprep import encode_prepared
from photocurator.llm.prompts import PROMPT_VERSION, build_prompt, validate_review
from photocurator.llm.provider import (
    OpenAICompatProvider,
    ProviderError,
    RateLimiter,
    extract_json,
    strip_thinking,
)


def test_strip_thinking_removes_reasoning() -> None:
    """MiniMax-M3 的 <think> 块必须被剥离。"""
    raw = '<think>We need answer only JSON. Let us think.</think>\n{"color":"蓝色"}'
    assert strip_thinking(raw).startswith("{")


def test_extract_json_plain() -> None:
    """标准 JSON。"""
    assert extract_json('{"a":1}') == {"a": 1}


def test_extract_json_with_thinking() -> None:
    """带推理块的 JSON。"""
    raw = '<think>reasoning here</think>{"category":"portrait","keep":true}'
    assert extract_json(raw)["category"] == "portrait"


def test_extract_json_with_code_fence() -> None:
    """带 markdown 代码围栏。"""
    raw = '```json\n{"a": 2}\n```'
    assert extract_json(raw) == {"a": 2}


def test_extract_json_with_trailing_text() -> None:
    """前后夹带说明文字。"""
    raw = '好的，这是结果：{"a": 3} 希望有帮助！'
    assert extract_json(raw) == {"a": 3}


def test_extract_json_with_nested_braces() -> None:
    """嵌套对象的平衡括号提取。"""
    raw = 'prefix {"a": {"b": 1}, "c": [1,2]} suffix'
    assert extract_json(raw)["a"]["b"] == 1


def test_extract_json_invalid_returns_none() -> None:
    """无法解析时返回 None 而不是抛异常。"""
    assert extract_json("完全不是 JSON") is None


def test_validate_review_accepts_good_payload() -> None:
    """结构完整的 JSON 应通过校验。"""
    obj = {
        "category": "portrait",
        "dimensions": {"technical": 82, "perceptual": 78, "composition": 74, "aesthetic": 88},
        "comment": "侧逆光，轮廓清晰。",
        "issues": ["背景杂乱"],
        "post_process": [{"tool": "Lightroom", "param": "曝光", "value": "+0.3EV"}],
        "keep": True,
    }
    ok, problems = validate_review(obj)
    assert ok, problems


def test_validate_review_accepts_bilingual_payload() -> None:
    """双语点评（中文字段 + 英文字段）应通过校验。"""
    obj = {
        "category": "portrait",
        "dimensions": {"technical": 82, "perceptual": 78, "composition": 74, "aesthetic": 88},
        "comment": "侧逆光，轮廓清晰。",
        "comment_en": "Rim light, clean silhouette.",
        "issues": ["背景杂乱"],
        "issues_en": ["Cluttered background"],
        "post_process": [
            {"tool": "Lightroom", "param": "曝光", "param_en": "Exposure",
             "value": "+0.3EV", "value_en": "+0.3EV"},
        ],
        "keep": True,
    }
    ok, problems = validate_review(obj)
    assert ok, problems


def test_validate_review_accepts_legacy_chinese_only_payload() -> None:
    """旧版纯中文 payload（无英文字段）仍须通过校验，兼容历史缓存。"""
    obj = {
        "category": "portrait",
        "dimensions": {"technical": 82, "perceptual": 78, "composition": 74, "aesthetic": 88},
        "comment": "侧逆光，轮廓清晰。",
        "issues": ["背景杂乱"],
        "post_process": [{"tool": "Lightroom", "param": "曝光", "value": "+0.3EV"}],
        "keep": True,
    }
    ok, problems = validate_review(obj)
    assert ok, problems


def test_validate_review_rejects_bad_english_types() -> None:
    """英文字段给了但类型错误时应校验失败。"""
    obj = {
        "category": "portrait",
        "dimensions": {"technical": 82, "perceptual": 78, "composition": 74, "aesthetic": 88},
        "comment": "x", "comment_en": 123, "issues": [], "post_process": [], "keep": True,
    }
    ok, problems = validate_review(obj)
    assert not ok
    assert any("comment_en" in p for p in problems)


def test_validate_review_rejects_missing_fields() -> None:
    """缺字段要报错。"""
    ok, problems = validate_review({"category": "portrait"})
    assert not ok
    assert problems


def test_validate_review_rejects_out_of_range() -> None:
    """维度超出 0~100 要报错。"""
    obj = {
        "category": "portrait",
        "dimensions": {"technical": 150, "perceptual": 78, "composition": 74, "aesthetic": 88},
        "comment": "x", "issues": [], "post_process": [], "keep": True,
    }
    ok, _ = validate_review(obj)
    assert not ok


def test_validate_review_allows_null_dimension() -> None:
    """允许模型对无法判断的维度给 null。"""
    obj = {
        "category": "general",
        "dimensions": {"technical": None, "perceptual": 78, "composition": None, "aesthetic": 88},
        "comment": "x", "issues": [], "post_process": [], "keep": True,
    }
    ok, problems = validate_review(obj)
    assert ok, problems


def test_encode_prepared_respects_max_bytes() -> None:
    """压缩后体积必须满足上限。"""
    img = Image.new("RGB", (3000, 2000), (120, 130, 140))
    prepared = encode_prepared(img, max_bytes=200_000)
    assert prepared.bytes_len <= 200_000
    assert prepared.edge <= 1568


def test_encode_prepared_small_image_stays_small() -> None:
    """小图不应被过度放大。"""
    img = Image.new("RGB", (100, 80), (10, 20, 30))
    prepared = encode_prepared(img)
    assert prepared.bytes_len < 50_000


def test_rate_limiter_serializes() -> None:
    """限流器应产生实际延迟。"""
    import time

    limiter = RateLimiter(qps=20.0)
    t0 = time.monotonic()
    for _ in range(3):
        limiter.acquire()
    assert time.monotonic() - t0 >= 0.05


def test_review_service_caches_result(tmp_path) -> None:
    """缓存命中时不应再次调用 provider。"""

    class FakeProvider(OpenAICompatProvider):
        def __init__(self) -> None:  # noqa: D107 - 测试替身
            self.calls = 0
            self.model = "fake"
            self.base_url = "http://fake"
            self.api_key = "x"

        def chat_with_image(self, prompt, image_b64, detail="low", max_tokens=1500, temperature=0.3):
            self.calls += 1
            payload = {
                "category": "landscape",
                "dimensions": {"technical": 80, "perceptual": 75, "composition": 70, "aesthetic": 85},
                "comment": "不错。", "issues": [], "post_process": [], "keep": True,
            }
            from photocurator.llm.provider import LLMResponse, LLMUsage
            import json as _json

            return LLMResponse(
                content=_json.dumps(payload, ensure_ascii=False),
                raw="{}",
                usage=LLMUsage(prompt_tokens=100, completion_tokens=50),
                model="fake",
            )

    from photocurator.storage.db import Database

    from pathlib import Path

    db = Database(tmp_path / "t.db")
    # llm_reviews 有外键指向 photos，必须先插入一条照片记录
    db.upsert_photo({
        "path": str(tmp_path / "a.jpg"),
        "rel_path": "a.jpg",
        "source_root": str(tmp_path),
        "size_bytes": 100,
        "mtime": 0.0,
        "sha256": "sha1",
    })
    photo_id = int(db.query_one("SELECT id FROM photos LIMIT 1")["id"])

    provider = FakeProvider()
    svc = ReviewService(provider, db)
    out1 = svc.review_photo(photo_id, "sha1", "b64")
    out2 = svc.review_photo(photo_id, "sha1", "b64")

    assert out1.ok and out2.ok, f"{out1.error} / {out2.error}"
    assert out2.cached is True, "第二次应命中缓存"
    assert provider.calls == 1, "缓存命中时不应再调用"
    db.close()


def test_review_service_survives_provider_error() -> None:
    """provider 抛异常时服务应返回失败而不是抛出（断网降级）。"""

    class BrokenProvider(OpenAICompatProvider):
        def __init__(self) -> None:  # noqa: D107
            self.model = "broken"
            self.base_url = "http://broken"
            self.api_key = "x"

        def chat_with_image(self, *a, **kw):
            raise ConnectionError("网络不可达")

    svc = ReviewService(BrokenProvider(), None)
    out = svc.review_photo(1, "sha", "b64")
    assert out.ok is False
    assert out.error and "网络不可达" in out.error


def test_cost_tracker_calculates_cost() -> None:
    """成本估算应正确。"""
    tracker = CostTracker(price_in_per_m=4.2, price_out_per_m=4.2)
    tracker.prompt_tokens = 1_000_000
    tracker.completion_tokens = 0
    assert tracker.estimated_cost == pytest.approx(4.2)


def test_prompt_version_exists() -> None:
    """Prompt 版本号必须存在（缓存 key 依赖它）。"""
    assert PROMPT_VERSION
    assert "JSON" in build_prompt()


def test_llm_categories_match_local_templates() -> None:
    """大模型类别枚举必须与本地模板一致，否则车辆等题材会被误判为 general。"""
    from photocurator.llm.prompts import REVIEW_PROMPT, REVIEW_SCHEMA
    from photocurator.scoring.templates import TEMPLATES

    enum = set(REVIEW_SCHEMA["properties"]["category"]["enum"])
    assert enum == set(TEMPLATES), f"LLM 类别 {enum} 与本地模板 {set(TEMPLATES)} 不一致"
    for category in TEMPLATES:
        assert category in REVIEW_PROMPT, f"Prompt 缺少类别说明：{category}"


def test_review_prompt_has_cos_vs_portrait_guidance() -> None:
    """Prompt 必须包含 Cos 判别特征（发色/头饰/妆容/美瞳），避免大模型把写真判成 Cos。"""
    from photocurator.llm.prompts import REVIEW_PROMPT

    for keyword in ("假发", "头饰", "妆容", "美瞳", "瞳色", "小众服装"):
        assert keyword in REVIEW_PROMPT, f"Prompt 缺少 Cos 判别关键词：{keyword}"
    # 必须明确「美瞳不能单独判 Cos」——现代写真也常戴美瞳
    assert "瞳色单独不足以判 cos" in REVIEW_PROMPT


def test_review_prompt_requires_bilingual_output() -> None:
    """Prompt 必须要求中英双语输出，且 schema 含英文字段、版本号已递增。"""
    from photocurator.llm.prompts import REVIEW_PROMPT, REVIEW_SCHEMA

    for keyword in ("comment_en", "issues_en", "param_en", "value_en", "语言要求"):
        assert keyword in REVIEW_PROMPT, f"Prompt 缺少双语要求：{keyword}"
    assert "comment_en" in REVIEW_SCHEMA["properties"]
    assert "issues_en" in REVIEW_SCHEMA["properties"]
    pp = REVIEW_SCHEMA["properties"]["post_process"]["items"]["properties"]
    assert "param_en" in pp and "value_en" in pp
    # 缓存 key 依赖版本号，双语化必须递增，否则旧缓存命中后仍是纯中文
    assert PROMPT_VERSION == "review-v6"


def test_quota_exhausted_is_not_retried() -> None:
    """额度耗尽的 429 必须立即失败并透传原因，不能无意义重试。"""

    class _Resp:
        status_code = 429
        text = '{"error":{"message":"已达到 Token Plan 用量上限"}}'

    class _Client:
        calls = 0

        def post(self, *a, **kw):
            self.calls += 1
            return _Resp()

    provider = OpenAICompatProvider("https://example.invalid/v1", "k")
    client = _Client()
    provider._client = client  # type: ignore[assignment]

    with pytest.raises(ProviderError, match="额度已用尽"):
        provider.chat([{"role": "user", "content": "hi"}])

    assert client.calls == 1, f"额度错误不应重试，实际调用 {client.calls} 次"
