"""分类 → 评分权重模板。

借鉴 Facet 的「按内容类别加权」思路：同一套维度，不同题材的权重不同。
风景照片重构图与动态范围，人像重对焦与肤色，cos/街拍重美学与决定性瞬间。

多标签混合：一张照片可以是「cos」且「人像」，此时按置信度做**加权混合**，
而不是硬性单选。
"""

from __future__ import annotations

from dataclasses import dataclass, field

TEMPLATE_VERSION = "T-v3"

#: 四个评分维度
DIMENSIONS: tuple[str, ...] = ("technical", "perceptual", "composition", "aesthetic")

DIMENSION_LABELS: dict[str, str] = {
    "technical": "技术",
    "perceptual": "画质",
    "composition": "构图",
    "aesthetic": "美学",
}


@dataclass(frozen=True, slots=True)
class CategoryTemplate:
    """一个类别的评分权重模板。

    ``weights`` 之和必须为 1.0；``focus`` 描述该类别的专属关注点，
    用于在点评与建议里解释「为什么这类照片这样评分」。
    """

    key: str
    label: str
    weights: dict[str, float]
    focus: tuple[str, ...] = ()
    #: 用于模板化建议的额外提示
    hints: tuple[str, ...] = ()

    def normalized(self) -> dict[str, float]:
        total = sum(self.weights.get(d, 0.0) for d in DIMENSIONS)
        if total <= 0:
            return {d: 0.25 for d in DIMENSIONS}
        return {d: self.weights.get(d, 0.0) / total for d in DIMENSIONS}


def _tpl(key: str, label: str, tech: float, perc: float, comp: float, aes: float,
         focus: tuple[str, ...] = (), hints: tuple[str, ...] = ()) -> CategoryTemplate:
    return CategoryTemplate(
        key=key,
        label=label,
        weights={"technical": tech, "perceptual": perc, "composition": comp, "aesthetic": aes},
        focus=focus,
        hints=hints,
    )


#: 类别模板表（权重单位为百分比，内部归一化）
TEMPLATES: dict[str, CategoryTemplate] = {
    "landscape": _tpl("landscape", "风景", 30, 20, 30, 20,
                      focus=("水平线", "动态范围", "地平线位置"),
                      hints=("建议检查地平线是否水平", "天空高光是否已裁切")),
    "portrait": _tpl("portrait", "人像", 35, 20, 20, 25,
                     focus=("眼部合焦", "肤色还原", "面部曝光"),
                     hints=("确认眼部是否实焦", "留意面部是否欠曝")),
    "cos": _tpl("cos", "Cos 照", 25, 20, 20, 35,
                focus=("妆造还原度", "背景干净度", "姿态自然度"),
                hints=("背景是否干扰主体", "服装细节是否清晰")),
    "street": _tpl("street", "街拍", 25, 15, 25, 35,
                   focus=("决定性瞬间", "主体清晰度", "故事感"),
                   hints=("是否捕捉到关键瞬间", "主体是否被遮挡")),
    "architecture": _tpl("architecture", "建筑", 30, 20, 35, 15,
                         focus=("透视校正", "垂直线", "对称性"),
                         hints=("垂直线是否需要校正", "画面是否对称")),
    "night": _tpl("night", "夜景", 35, 25, 20, 20,
                  focus=("高光溢出", "噪声控制", "动态范围"),
                  hints=("灯牌是否过曝", "暗部噪点是否明显")),
    "macro": _tpl("macro", "微距", 40, 20, 20, 20,
                  focus=("景深内合焦面积", "细节放大表现"),
                  hints=("主体是否落在景深内", "放大后细节是否可用")),
    "flower": _tpl("flower", "花草", 32, 22, 23, 23,
                   focus=("花瓣合焦", "背景虚化", "花色还原"),
                   hints=("花蕊是否实焦", "高光花瓣是否过曝", "背景虚化是否干净")),
    "vehicle": _tpl("vehicle", "车辆", 30, 20, 25, 25,
                    focus=("车身线条", "反光控制", "主体清晰度"),
                    hints=("检查车身反光是否过曝", "主体是否落在景深内")),
    "general": _tpl("general", "通用", 30, 20, 25, 25,
                    focus=("整体观感",),
                    hints=("未识别到明确题材，按通用标准评分",)),
}

#: CLIP zero-shot 分类用的类别 → 提示模板（**每类多条，做 prompt ensembling**）。
#:
#: 每条提示都写成「明确的视觉特征」，而不是题材名字 —— CLIP 对具体场景描述
#: 的响应远好于抽象类别词（实测：写 "a portrait photo of a person's face"
#: 比写 "portrait" 准确率高得多）。
#:
#: 为什么每类要写多条：单条提示对措辞极其敏感，一条写得不好就会把边界样本
#: 判反。OpenAI CLIP 官方的 Prompt_Engineering_for_ImageNet 笔记用 80 条模板
#: 集成，ImageNet top-1 比单模板高 3.5 个百分点。这里每类 3~5 条，编码后
#: 先各自 L2 归一化、再取平均并重新归一化（见 ClipClassifier._probe）。
CLASS_PROMPTS: dict[str, tuple[str, ...]] = {
    "landscape": (
        "a wide landscape photograph of mountains and sky, outdoor nature scenery, no people",
        "a scenic nature photograph of a valley, lake or forest, wide angle, nobody in frame",
        "a travel landscape photo of open countryside under a big sky, no people",
    ),
    "portrait": (
        "a close-up portrait photograph of one person's face and head, studio portrait, face filling the frame",
        "a casual portrait photo of a person in everyday clothes with natural hair",
        "a beauty portrait of a woman with natural black hair and light makeup",
        "a fashion portrait of a model in a dress, natural hair color, posed",
    ),
    "cos": (
        "a cosplay portrait of an anime or game character, brightly colored wig or ornate hair accessory, elaborate theatrical costume, heavy dramatic makeup, colored contact lenses with non-brown iris, convention cosplay photography",
        "a cosplayer wearing a fantasy character costume with armor, cape and props at a comic convention",
        "a person in a maid outfit or gothic lolita dress with a wig and hair accessories, cosplay",
        "a cosplayer with dyed pink, blue, silver or blonde hair holding a prop weapon, anime convention",
        "a group of cosplayers in anime character costumes posing together at a convention",
    ),
    "street": (
        "a candid street photograph of everyday life in a city, pedestrians and shops, documentary photography",
        "a street scene with people walking on a sidewalk, urban documentary photo",
        "a candid photo of city life, passers-by and street vendors",
    ),
    "architecture": (
        "an architectural photograph of buildings and geometric structures, facade with windows",
        "a photo of a modern building exterior with repeating geometric patterns",
        "an urban architecture photo of bridges, towers or concrete structures",
    ),
    "night": (
        "a night photograph of a city at night, dark scene lit by neon signs and street lamps",
        "a dark night scene with glowing lights and illuminated signage",
        "a low-light photo of city streets after dark with bokeh lights",
    ),
    "macro": (
        "an extreme macro photograph of a single insect or small object filling the whole frame with microscopic detail",
        "a macro close-up of a tiny subject with shallow depth of field",
        "an extreme close-up photo of a small object showing fine surface texture",
    ),
    "flower": (
        "a photograph of flowers blooming on a plant, colorful petals and green leaves, floral close-up in a garden",
        "a close-up photo of a single flower with petals and a blurred green background",
        "a garden photo of blossoms and foliage, no people",
    ),
    "vehicle": (
        "an automotive photograph of a car or motorcycle, vehicle with wheels, car showroom or road scene, clear body shape",
        "a photo of a car on display at an auto show with shiny bodywork",
        "a vehicle photo showing a complete car body and wheels",
    ),
}

#: 反向提示（用于抑制误分类）。
#: 每条反向提示会**同时**应用到所有类别上，用 softmax 前的相似度做减法，
#: 这样「通用照片」不会因为缺少判别性特征而落到任意一个具体类别上。
CLASS_NEGATIVE_PROMPTS: dict[str, tuple[str, ...]] = {
    "landscape": (
        "a portrait of a person, a close-up of a face, a screenshot, a cartoon drawing",
        "a photo of a person standing in the foreground",
    ),
    "portrait": (
        "a wide landscape, a building, an empty room, a landscape panorama, a text document",
        "a photo of scenery with nobody in it",
    ),
    "cos": (
        "a plain daily portrait without costume, an elegant evening gown or red dress fashion portrait, a natural black hair beauty shot, a landscape photo, a screenshot",
        "a car show model in a dress, natural hair, no costume",
        "a casual snapshot of a person in ordinary street clothes",
    ),
    "street": (
        "a studio product shot, a posed indoor portrait, a plain sky, a screenshot",
        "a close-up portrait of one person posing for the camera",
    ),
    "architecture": (
        "a person close-up, a nature landscape, food photography, a pet portrait",
        "a photo of a person in costume",
    ),
    "night": (
        "a daytime outdoor scene, a bright studio photograph, a plain wall",
        "a well-lit indoor convention hall",
    ),
    "macro": (
        "a wide-angle landscape, a full-body photo, a distant subject, a plain wall",
        "a portrait of a person",
    ),
    "flower": (
        "a portrait of a person, a car, a building facade, a sunset sky, a screenshot",
        "a person wearing a costume",
    ),
    "vehicle": (
        "a person portrait, a building facade, a landscape panorama, a flower close-up",
        "a person standing next to a car",
    ),
}

#: 通用提示：仅用于判断「这张照片是否真的属于某个具体类别」，
#: **不参与**具体类别之间的竞争。CLIP 对通用描述（如 "a photograph"）的
#: 相似度天然高于具体描述，所以让它参与 softmax 会抢走所有样本
#: （实测准确率仅 6/16）。这里把它改成**判别提示**：
#: 一张真正属于某类的照片，与该类正向提示的相似度应显著高于这条通用提示。
CLASS_FALLBACK_PROMPT = "a random photo of an unrelated everyday subject"

# ---------------------------------------------------------------------------
# 分阶段判别用的独立提示组
# ---------------------------------------------------------------------------
# 做法参考同类项目的经验：把「有没有人」「是不是 cos」这类**二元判别**从
# 9 分类的 softmax 里拆出来单独跑。原因是不同标签组的相似度尺度差异很大，
# 混在同一个 softmax 里会互相干扰——一张漫展 cos 照在 9 分类里可能因为
# 「背景像展厅」输给 street，但单独做 cos/portrait 二分时优势非常明显。

#: 「画面里有人」的正向提示
PERSON_PROMPTS: tuple[str, ...] = (
    "a photograph of a person",
    "a photo containing a human being in the frame",
    "a portrait of a man or a woman",
    "a photo of people standing or posing",
    "a full-body photo of a person in clothes",
)

#: 「画面里没有人」的正向提示
NO_PERSON_PROMPTS: tuple[str, ...] = (
    "a photograph of scenery with no people at all",
    "an empty landscape photo with nobody in frame",
    "a close-up photo of an object or plant with no people",
    "a photo of flowers, buildings or nature without any person",
)

#: cos 判别的正向提示（与 :data:`PORTRAIT_BINARY_PROMPTS` 做二分）
COS_BINARY_PROMPTS: tuple[str, ...] = (
    "a cosplayer dressed as an anime or game character with a colorful wig",
    "a person wearing an elaborate character costume with props and accessories",
    "a cosplayer with dyed hair, hair ornaments and heavy stage makeup at a comic convention",
    "a person in a fantasy armor, maid dress or uniform costume posing for a photo",
    "a cosplayer seen from behind showing long colorful hair and a detailed costume",
    "a person holding a prop sword, staff or fake weapon in costume",
)

#: 普通人像判别的正向提示
PORTRAIT_BINARY_PROMPTS: tuple[str, ...] = (
    "a casual portrait of a person in everyday clothes with natural hair",
    "a fashion photo of a model in a dress or suit, natural hair color",
    "a studio portrait of a person with natural black or brown hair and light makeup",
    "a natural light portrait of a person in ordinary modern clothing",
    "a beauty shot of a woman with natural hair and minimal makeup",
    "a car show model posing next to a vehicle in a dress",
)

#: 中文显示名
CATEGORY_LABELS: dict[str, str] = {k: t.label for k, t in TEMPLATES.items()}


def get_template(category: str | None) -> CategoryTemplate:
    """按类别取模板，未知类别回落到 ``general``。"""
    if not category:
        return TEMPLATES["general"]
    return TEMPLATES.get(category, TEMPLATES["general"])


def mix_weights(categories: list[tuple[str, float]]) -> dict[str, float]:
    """多标签混合权重。

    ``categories`` 为 ``[(类别, 置信度), ...]``，按置信度加权混合各模板。
    置信度会被归一化，因此调用方无需自己处理。
    """
    if not categories:
        return get_template(None).normalized()

    total_conf = sum(max(0.0, c) for _, c in categories)
    if total_conf <= 1e-9:
        # 置信度全为 0 时按等权处理
        weights = {d: 0.0 for d in DIMENSIONS}
        for cat, _ in categories:
            tpl = get_template(cat).normalized()
            for d in DIMENSIONS:
                weights[d] += tpl[d] / len(categories)
        return weights

    weights = {d: 0.0 for d in DIMENSIONS}
    for cat, conf in categories:
        tpl = get_template(cat).normalized()
        w = max(0.0, conf) / total_conf
        for d in DIMENSIONS:
            weights[d] += tpl[d] * w
    return weights


def primary_category(categories: list[tuple[str, float]], threshold: float = 0.0) -> str:
    """取主类别（置信度最高且超过阈值，否则 general）。"""
    if not categories:
        return "general"
    cat, conf = max(categories, key=lambda x: x[1])
    if conf < threshold:
        return "general"
    return cat
