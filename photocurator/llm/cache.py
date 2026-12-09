"""L4 缓存与成本统计。

缓存 key = ``sha256 + model + prompt_version``。同一张照片重复点评不重复计费。

成本估算：按模型名取单价（见 MODEL_PRICES），界面实时显示预估与实际消耗。
MiniMax-M3.1-Flash 输入 ¥1 / 输出 ¥4 每百万 token；MiniMax-M3 为 ¥4.2/¥4.2。
实际单价以账号账单为准。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .prompts import PROMPT_VERSION, validate_review
from .provider import LLMResponse, OpenAICompatProvider, extract_json

log = logging.getLogger(__name__)

#: 每百万 token 的价格（元），按输入/输出分别计
DEFAULT_PRICE_IN_PER_M = 4.2
DEFAULT_PRICE_OUT_PER_M = 4.2
#: 已知模型单价（输入, 输出）。未列出的模型沿用默认单价。
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "MiniMax-M3.1-Flash": (1.0, 4.0),
    "MiniMax-M3": (4.2, 4.2),
}


def prices_for_model(model: str) -> tuple[float, float]:
    """按模型名返回 (输入单价, 输出单价)，未知模型用默认值。"""
    return MODEL_PRICES.get(model, (DEFAULT_PRICE_IN_PER_M, DEFAULT_PRICE_OUT_PER_M))


@dataclass(slots=True)
class ReviewOutcome:
    """一次点评的结果。"""

    photo_id: int
    ok: bool
    review: dict[str, Any] | None = None
    error: str | None = None
    cached: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed: float = 0.0
    raw_response: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "photo_id": self.photo_id,
            "ok": self.ok,
            "review": self.review,
            "error": self.error,
            "cached": self.cached,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "elapsed": round(self.elapsed, 2),
        }


@dataclass
class CostTracker:
    """成本统计。"""

    price_in_per_m: float = DEFAULT_PRICE_IN_PER_M
    price_out_per_m: float = DEFAULT_PRICE_OUT_PER_M
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    requests: int = 0
    cached_hits: int = 0
    errors: int = 0

    def apply_model(self, model: str) -> None:
        """切换模型时同步单价，避免界面成本估算沿用旧模型价格。"""
        self.model = model
        self.price_in_per_m, self.price_out_per_m = prices_for_model(model)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def estimated_cost(self) -> float:
        return (
            self.prompt_tokens / 1_000_000 * self.price_in_per_m
            + self.completion_tokens / 1_000_000 * self.price_out_per_m
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "requests": self.requests,
            "cached_hits": self.cached_hits,
            "errors": self.errors,
            "estimated_cost": round(self.estimated_cost, 4),
            "model": self.model,
            "price_in_per_m": self.price_in_per_m,
            "price_out_per_m": self.price_out_per_m,
        }


class ReviewService:
    """大模型点评服务（带缓存、限流、降级）。

    **任何异常都不抛出**，只返回 ``ok=False``，保证主流程不中断。
    """

    def __init__(
        self,
        provider: OpenAICompatProvider,
        db=None,
        cost: CostTracker | None = None,
        prompt_version: str = PROMPT_VERSION,
    ) -> None:
        self.provider = provider
        self.db = db
        self.cost = cost or CostTracker()
        self.prompt_version = prompt_version
        # photo_id -> 题材类别，用于按题材注入评审侧重；缺省时 prompt 退化为通用版。
        # 用属性注入而非构造参数，避免破坏测试里的 FakeService mock。
        self.categories: dict[int, str] = {}

    # -- 单张点评 -------------------------------------------------------
    def review_photo(
        self,
        photo_id: int,
        sha256: str,
        image_b64: str | Callable[[], str],
        detail: str = "low",
        use_cache: bool = True,
        extra_prompt: str | None = None,
    ) -> ReviewOutcome:
        """对一张照片做点评。"""
        # 缓存命中
        if use_cache and self.db is not None:
            row = self.db.get_llm_review(photo_id, self.provider.model, self.prompt_version)
            if row is not None:
                import json as _json

                try:
                    payload = _json.loads(row["payload"])
                except (ValueError, TypeError):
                    payload = None
                if payload:
                    self.cost.cached_hits += 1
                    return ReviewOutcome(
                        photo_id=photo_id,
                        ok=True,
                        review=payload,
                        cached=True,
                        prompt_tokens=int(row["prompt_tokens"] or 0),
                        completion_tokens=int(row["completion_tokens"] or 0),
                    )

        prompt = self._build_prompt(extra_prompt, photo_id=photo_id)
        # 缓存未命中才真正准备图片：避免批量任务在开始等待模型前，
        # 先把几十张原图逐张解码/缩放/base64 造成长时间「点了没反应」。
        if callable(image_b64):
            image_b64 = image_b64()
        try:
            resp: LLMResponse = self.provider.chat_with_image(prompt, image_b64, detail=detail)
        except Exception as exc:
            self.cost.errors += 1
            log.warning("大模型调用失败（photo_id=%s）：%s", photo_id, exc)
            return ReviewOutcome(photo_id=photo_id, ok=False, error=f"{type(exc).__name__}: {exc}"[:300])

        # 响应里没有可解析的 JSON：把模型原始输出留一小段，
        # 便于在界面/日志里定位（空内容通常是思考过程吃光了 token 预算）。
        if not resp.content.strip():
            self.cost.errors += 1
            return ReviewOutcome(
                photo_id=photo_id, ok=False,
                error="模型返回空内容（可能被 max_tokens 截断）",
            )

        self.cost.requests += 1
        self.cost.prompt_tokens += resp.usage.prompt_tokens
        self.cost.completion_tokens += resp.usage.completion_tokens

        obj = extract_json(resp.content)
        if obj is None:
            self.cost.errors += 1
            return ReviewOutcome(
                photo_id=photo_id,
                ok=False,
                error="模型输出无法解析为 JSON",
                raw_response=resp.content[:2000],
                prompt_tokens=resp.usage.prompt_tokens,
                completion_tokens=resp.usage.completion_tokens,
            )

        valid, problems = validate_review(obj)
        if not valid:
            # 结构不合法也降级为失败，但保留解析结果供界面展示
            self.cost.errors += 1
            return ReviewOutcome(
                photo_id=photo_id,
                ok=False,
                error="JSON 结构校验失败：" + "；".join(problems[:3]),
                review=obj,
                raw_response=resp.content[:2000],
                prompt_tokens=resp.usage.prompt_tokens,
                completion_tokens=resp.usage.completion_tokens,
            )

        if self.db is not None:
            self.db.set_llm_review(
                photo_id, self.provider.model, self.prompt_version, obj,
                resp.content[:8000], resp.usage.prompt_tokens, resp.usage.completion_tokens,
            )

        return ReviewOutcome(
            photo_id=photo_id,
            ok=True,
            review=obj,
            raw_response=resp.content[:2000],
            prompt_tokens=resp.usage.prompt_tokens,
            completion_tokens=resp.usage.completion_tokens,
            elapsed=resp.elapsed,
        )

    def _build_prompt(self, extra: str | None, photo_id: int | None = None) -> str:
        from .prompts import build_prompt, build_schema_hint

        category = self.categories.get(photo_id) if photo_id is not None else None
        p = build_prompt(extra, category=category)
        return f"{p}\n\n{build_schema_hint()}"

    # -- 批量点评 -------------------------------------------------------
    def review_many(
        self,
        items: list[tuple[int, str, str | Callable[[], str]]],  # (photo_id, sha256, image_b64 或惰性加载器)
        detail: str = "low",
        progress=None,
        should_stop=None,
    ) -> list[ReviewOutcome]:
        """批量点评，逐张处理（限流在 provider 层做）。"""
        out: list[ReviewOutcome] = []
        for i, (photo_id, sha, b64) in enumerate(items):
            if should_stop is not None and should_stop():
                break
            outcome = self.review_photo(photo_id, sha, b64, detail=detail)
            out.append(outcome)
            if progress:
                progress(i + 1, len(items), outcome)
        return out
