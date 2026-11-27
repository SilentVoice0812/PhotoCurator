"""L4 Prompt 与输出 JSON Schema。

点评 Prompt 的设计目标：
1. **可执行** —— 输出必须能直接映射成后期参数（Lightroom 语义），而不是"再调亮一点"；
2. **可解析** —— 强制 JSON，字段固定；
3. **克制** —— 不让模型自由发挥长篇大论，点评限 2~3 句；
4. **会认输** —— 允许模型对无法判断的维度给 null，而不是编造数字。
"""

from __future__ import annotations

import json
from typing import Any

#: Prompt 版本号（参与缓存 key，改 Prompt 必须递增）
PROMPT_VERSION = "review-v3"

#: 期望的输出 JSON Schema（用于文档与校验；Provider 层用宽松解析兜底）
REVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "category": {
            "type": "string",
            "enum": ["landscape", "portrait", "cos", "street", "architecture", "night", "macro", "flower", "vehicle", "general"],
            "description": "照片题材类别",
        },
        "dimensions": {
            "type": "object",
            "properties": {
                "technical": {"type": ["number", "null"], "minimum": 0, "maximum": 100},
                "perceptual": {"type": ["number", "null"], "minimum": 0, "maximum": 100},
                "composition": {"type": ["number", "null"], "minimum": 0, "maximum": 100},
                "aesthetic": {"type": ["number", "null"], "minimum": 0, "maximum": 100},
            },
            "required": ["technical", "perceptual", "composition", "aesthetic"],
            "additionalProperties": False,
        },
        "comment": {
            "type": "string",
            "description": "中文 2~3 句整体点评，具体指出优缺点，不要空泛赞美",
        },
        "issues": {
            "type": "array",
            "items": {"type": "string"},
            "description": "明确的问题清单，每条一句话",
        },
        "post_process": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "tool": {"type": "string", "description": "如 Lightroom / Capture One"},
                    "param": {"type": "string", "description": "如 曝光 / 高光 / 阴影 / 色温 / 清晰度 / 裁切"},
                    "value": {"type": "string", "description": "如 +0.3EV / -30 / 4:5 / 沿垂直线校正"},
                },
                "required": ["tool", "param", "value"],
                "additionalProperties": False,
            },
            "description": "参数级后期建议，给具体数值",
        },
        "keep": {"type": "boolean", "description": "是否建议保留"},
    },
    "required": ["category", "dimensions", "comment", "issues", "post_process", "keep"],
    "additionalProperties": False,
}


REVIEW_PROMPT = """你是一位资深摄影评审兼后期指导。请评审这张照片。

要求：
1. 先判断题材类别，从以下之一选择：landscape(风景)、portrait(人像)、cos(Cos照)、street(街拍)、architecture(建筑)、night(夜景)、macro(微距)、flower(花草)、vehicle(车辆)、general(通用)。注意：花瓣、花丛的橙红/粉色不等于肤色，只有画面中确实有人脸/人物时才选 portrait 或 cos。
2. 对四个维度各给 0~100 的整数分：
   - technical 技术：合焦是否准确、曝光是否正确、有无明显噪点、色温是否准确
   - perceptual 画质：整体清晰度、细节层次、压缩与画质损失
   - composition 构图：主体位置、留白、视觉引导、透视
   - aesthetic 美学：色彩、氛围、情绪、故事感
   若某个维度确实无法判断，填 null，不要编造。
3. comment：中文 2~3 句整体点评，先说优点再说缺点，具体到画面元素。
4. issues：明确的问题清单，每条一句话。
5. post_process：后期建议，必须是可直接照做的参数级建议（如 曝光 +0.3EV、高光 -30、色温 -200K、清晰度 +15、裁切 4:5）。给不出就少给，不要泛泛而谈。
6. keep：是否建议保留这张照片。

只输出一个 JSON 对象，不要 markdown 代码块，不要任何解释文字。"""


def build_prompt(extra: str | None = None) -> str:
    """构造完整 Prompt。"""
    base = REVIEW_PROMPT
    if extra:
        base = f"{base}\n\n补充要求：{extra}"
    return base


def build_schema_hint() -> str:
    """把 schema 概要写进 Prompt，提高 JSON 合法率。"""
    return (
        "输出格式示例："
        + json.dumps(
            {
                "category": "portrait",
                "dimensions": {
                    "technical": 82,
                    "perceptual": 78,
                    "composition": 74,
                    "aesthetic": 88,
                },
                "comment": "侧逆光下人物轮廓清晰，眼神到位；背景略杂乱，右上角有干扰元素。",
                "issues": ["右侧背景有杂乱物体", "肤色略偏黄"],
                "post_process": [
                    {"tool": "Lightroom", "param": "曝光", "value": "+0.3EV"},
                    {"tool": "Lightroom", "param": "色温", "value": "-200K"},
                    {"tool": "Lightroom", "param": "裁切", "value": "4:5 并右移主体"},
                ],
                "keep": True,
            },
            ensure_ascii=False,
        )
    )


def validate_review(obj: dict[str, Any]) -> tuple[bool, list[str]]:
    """校验解析出的 JSON 是否符合预期结构。

    返回 ``(是否合法, 问题列表)``。不合法时上层可降级为「仅本地评分」。
    """
    problems: list[str] = []
    if not isinstance(obj, dict):
        return False, ["不是 JSON 对象"]

    for key in ("category", "dimensions", "comment", "issues", "post_process", "keep"):
        if key not in obj:
            problems.append(f"缺少字段 {key}")

    dims = obj.get("dimensions")
    if not isinstance(dims, dict):
        problems.append("dimensions 不是对象")
    else:
        for d in ("technical", "perceptual", "composition", "aesthetic"):
            if d not in dims:
                problems.append(f"dimensions 缺少 {d}")
            else:
                v = dims[d]
                if v is not None and not isinstance(v, (int, float)):
                    problems.append(f"dimensions.{d} 不是数字")
                elif isinstance(v, (int, float)) and not (0 <= float(v) <= 100):
                    problems.append(f"dimensions.{d} 超出 0~100")

    if not isinstance(obj.get("issues", []), list):
        problems.append("issues 不是数组")
    pp = obj.get("post_process", [])
    if not isinstance(pp, list):
        problems.append("post_process 不是数组")
    else:
        for item in pp:
            if not isinstance(item, dict) or "param" not in item or "value" not in item:
                problems.append("post_process 项缺少 param/value")
                break

    return (not problems), problems
