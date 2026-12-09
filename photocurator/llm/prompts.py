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
#: v5：新增按题材差异化的评审侧重（CATEGORY_FOCUS）。
PROMPT_VERSION = "review-v5"

#: 按题材注入的评审侧重。只影响「看什么」，不改四维 schema 与输出格式。
#: 参考 HumanAesExpert（人像 12 维）与各题材摄影评审惯例，压缩成一句话。
CATEGORY_FOCUS: dict[str, str] = {
    "portrait": (
        "人像重点：先确认人脸/眼睛是否合焦（失焦是硬伤），再看肤色是否自然、"
        "表情与神态是否放松自然、主体与背景是否分离得当；背景适度虚化是艺术手法，不要当成画质缺陷。"
    ),
    "cos": (
        "Cos 重点：先确认角色还原度（妆造、假发/头饰、服装、瞳色是否符合角色设定），"
        "再看眼神光与表情是否入戏、舞台或漫展光线下的肤色与噪点控制、主体是否从杂乱背景中突出。"
    ),
    "landscape": (
        "风景重点：看光影方向与层次、天空与地面的曝光平衡（有无死白/死黑）、"
        "色彩是否自然不妖艳、前景中景远景的纵深感与视觉引导线。"
    ),
    "street": (
        "街拍重点：看决定性瞬间是否抓住、人物与环境的互动和故事感、"
        "光线与 shadow 的氛围、画面是否有清晰的视觉主体而非杂乱堆砌。"
    ),
    "architecture": (
        "建筑重点：看线条是否横平竖直（透视校正）、几何结构与对称/节奏感、"
        "光影对体积感的表现、画面是否有明确的建筑主体与留白。"
    ),
    "night": (
        "夜景重点：看暗部噪点与光污染控制、高光（霓虹/灯光）是否溢出、"
        "光源与暗部的动态范围、色彩氛围是否统一而不是多种色温打架。"
    ),
    "macro": (
        "微景重点：看焦点是否落在关键细节（如昆虫眼睛/花蕊）、景深是否足够覆盖主体、"
        "背景虚化是否干净、纹理细节是否保留到位。"
    ),
    "flower": (
        "花草重点：看花的主体是否清晰突出、背景是否适度虚化而不杂乱、"
        "色彩厚重与通透感、光线是否柔和（避免硬斑与过曝花瓣）。"
    ),
    "vehicle": (
        "车辆重点：看车身线条与反光是否干净、漆面质感与高光控制、"
        "主体是否完整且背景不喧宾夺主、构图是否突出车型特征。"
    ),
    "general": "通用重点：看主体是否明确、构图是否平衡、曝光与色彩是否自然、整体是否有表达意图。",
}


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
   portrait 与 cos 的区分依据（综合判断，不要只看单一特征）：
   - cos：鲜艳非黑色的假发/染发（蓝绿、粉、金、白等）、明显的头饰/发饰、夸张舞台妆容、日常生活中罕见的小众服装，常戴彩色美瞳使瞳色非常规棕黑色。以上特征通常同时出现多个。
   - portrait：自然发色、常规妆容、日常或常见写真服装；注意现代写真也常戴美瞳，瞳色单独不足以判 cos，需结合发色、头饰、服装一起判断。
   只拍花草、没有人物时选 flower，即使花色是粉红或橙色。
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


def build_prompt(extra: str | None = None, category: str | None = None) -> str:
    """构造完整 Prompt。

    ``category`` 命中题材时注入对应的评审侧重（只影响评审视角，不改输出 schema）。
    ``extra`` 是调用方追加的自由文本，优先级更高、放在最后。
    """
    base = REVIEW_PROMPT
    if category:
        focus = CATEGORY_FOCUS.get(category)
        if focus:
            base = f"{base}\n\n【本张题材的评审侧重】\n{focus}"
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
