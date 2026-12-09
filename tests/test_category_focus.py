"""题材评审侧重测试：不同题材注入不同 prompt，schema 不变。"""

from __future__ import annotations

from photocurator.llm.prompts import (
    CATEGORY_FOCUS,
    PROMPT_VERSION,
    REVIEW_SCHEMA,
    build_prompt,
)


def test_all_categories_have_focus() -> None:
    """10 个题材枚举都要有对应侧重。"""
    enum = set(REVIEW_SCHEMA["properties"]["category"]["enum"])
    assert enum <= set(CATEGORY_FOCUS)


def test_focus_injected_by_category() -> None:
    """人像与风景的侧重不同，且都出现在 prompt 里。"""
    portrait = build_prompt(category="portrait")
    landscape = build_prompt(category="landscape")
    assert "人像重点" in portrait
    assert "风景重点" in landscape
    assert portrait != landscape
    assert CATEGORY_FOCUS["portrait"] in portrait


def test_unknown_category_falls_back() -> None:
    """未知题材退化为通用 prompt，不报错。"""
    assert build_prompt(category="not-a-category") == build_prompt()


def test_extra_prompt_still_works() -> None:
    """调用方追加文本仍生效，且优先级最高（放最后）。"""
    p = build_prompt(extra="补充：注意天空过曝", category="landscape")
    assert "风景重点" in p
    assert p.endswith("补充：注意天空过曝")


def test_prompt_version_bumped() -> None:
    """题材侧重改变了 prompt 语义，缓存版本必须 >= v5。"""
    assert PROMPT_VERSION >= "review-v5"
