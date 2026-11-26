"""L4 缓存与成本统计。

缓存 key = ``sha256 + model + prompt_version``。同一张照片重复点评不重复计费。

成本估算：MiniMax-M3 输入价格 ¥4.2 / 1M tokens（≤512K 区间），
实际单价可配置，界面实时显示预估与实际消耗。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from .prompts import PROMPT_VERSION, validate_review
from .provider import LLMResponse, OpenAICompatProvider, extract_json

log = logging.getLogger(__name__)

#: 每百万 token 的价格（元），按输入/输出分别计
DEFAULT_PRICE_IN_PER_M = 4.2
DEFAULT_PRICE_OUT_PER_M = 4.2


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
    prompt_tokens: int = 0
    completion_tokens: int = 0
    requests: int = 0
    cached_hits: int = 0
    errors: int = 0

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

    # -- 单张点评 -------------------------------------------------------
    def review_photo(
        self,
        photo_id: int,
        sha256: str,
        image_b64: str,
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

        prompt = self._build_prompt(extra_prompt)
        try:
            resp: LLMResponse = self.provider.chat_with_image(prompt, image_b64, detail=detail)
        except Exception as exc:
            self.cost.errors += 1
            log.warning("大模型调用失败（photo_id=%s）：%s", photo_id, exc)
            return ReviewOutcome(photo_id=photo_id, ok=False, error=f"{type(exc).__name__}: {exc}"[:300])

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

    def _build_prompt(self, extra: str | None) -> str:
        from .prompts import build_prompt, build_schema_hint

        p = build_prompt(extra)
        return f"{p}\n\n{build_schema_hint()}"

    # -- 批量点评 -------------------------------------------------------
    def review_many(
        self,
        items: list[tuple[int, str, str]],  # (photo_id, sha256, image_b64)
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
