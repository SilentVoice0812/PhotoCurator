"""全局配置与运行期路径。

设计原则：
- **API Key 绝不落库落盘**，只从环境变量读取（``MINIMAX_API_KEY``）。
- 所有运行时产物（数据库、缩略图缓存、模型）集中在 ``工作目录`` 下，便于整体清理与 .gitignore。
- 配置可通过环境变量覆盖，便于测试与打包后调试。
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# 环境变量名
# ---------------------------------------------------------------------------
ENV_LLM_KEY = "MINIMAX_API_KEY"
ENV_LLM_BASE = "MINIMAX_BASE_URL"
ENV_LLM_MODEL = "MINIMAX_MODEL"
ENV_WORKDIR = "PHOTOCURATOR_HOME"

#: MiniMax 官方 OpenAI 兼容端点。国内使用 .com / .cn，海外 .io（部分账号未开通）。
MINIMAX_BASE_URLS: tuple[str, ...] = (
    "https://api.minimaxi.com/v1",
    "https://api.minimax.cn/v1",
    "https://api.minimax.io/v1",
)
DEFAULT_BASE_URL = MINIMAX_BASE_URLS[0]
DEFAULT_MODEL = "MiniMax-M3.1-Flash"

#: 图片送入大模型前的最大边长（像素）。MiniMax 单图上限 10MB，长边 1568 是
#: OpenAI 兼容协议里 detail=high 的推荐上限，在此之上收益递减。
MAX_IMAGE_EDGE = 1568
#: 送入大模型前的 JPEG 质量。
JPEG_QUALITY = 85
#: 单张图片 base64 后的字节上限，留出请求头余量（官方限制 10MB）。
MAX_IMAGE_BYTES = 8 * 1024 * 1024


def _env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    return Path(raw).expanduser().resolve() if raw else default


@dataclass(slots=True)
class AppConfig:
    """应用运行期配置。

    ``source_dir`` / ``target_dir`` 由用户在界面选择，此处只保存默认值。
    """

    # ---- 目录 ----
    source_dir: Path | None = None
    target_dir: Path | None = None
    copy_mode: str = "copy"  # copy | move

    # ---- 评分 ----
    use_models: bool = True  # 是否启用 L2 模型层（pyiqa / CLIP）
    use_subject_detection: bool = True  # YuNet 主体检测（人像构图 + 闭眼硬伤），零新增依赖
    use_rembg: bool = False  # U²-Net 主体分割兜底（通用主体，首次下载约 4.7MB）
    use_pyiqa: bool = False  # pyiqa 无参考质量指标（需装模型层依赖，失败自动降级）
    pyiqa_metric: str = "musiq"  # musiq（默认，100MB）/ clipiqa+（244MB）/ clipiqa
    #: **可同时启用多个** pyiqa 指标（如 musiq + clipiqa+），融合时取平均分。
    #: 保留 ``pyiqa_metric`` 是为了兼容旧配置：只有一个时它等于列表首项。
    pyiqa_metrics: list[str] = field(default_factory=list)
    use_llm: bool = False  # 是否启用 L4 大模型层
    llm_top_n: int = 30  # 手动批量点评时的 Top-N 候选数
    llm_threshold_band: float = 8.0  # 阈值附近 ±N 分也送审
    llm_score_weight: float = 0.5  # 大模型评分权重；本地算法权重 = 1 - 该值
    #: 本地评分基准：absolute（绝对分，跨批稳定，默认）| percentile（旧批内分位）
    score_mode: str = "absolute"
    #: 各本地画质模型的相对权重（metric -> 非负权重）。空字典 = 全部等权取平均。
    #: 例：{"musiq": 2, "clipiqa+": 1} 表示 MUSIQ 的影响是 CLIP-IQA+ 的两倍。
    model_weights: dict[str, float] = field(default_factory=dict)

    # ---- 大模型 Provider ----
    llm_base_url: str = DEFAULT_BASE_URL
    llm_model: str = DEFAULT_MODEL
    llm_api_key: str = field(default="", repr=False)

    # ---- 运行时 ----
    home: Path = field(default_factory=lambda: _env_path(ENV_WORKDIR, Path.home() / ".photocurator"))
    max_workers: int = max(1, (os.cpu_count() or 4) // 2)

    def __post_init__(self) -> None:
        self.home = Path(self.home)
        self.home.mkdir(parents=True, exist_ok=True)
        if not self.llm_api_key:
            self.llm_api_key = os.environ.get(ENV_LLM_KEY, "")

    # ---- 派生路径 ----
    @property
    def db_path(self) -> Path:
        return self.home / "photocurator.db"

    @property
    def thumb_dir(self) -> Path:
        return self.home / "thumbs"

    @property
    def models_dir(self) -> Path:
        return self.home / "models"

    @property
    def default_target_dir(self) -> Path | None:
        """默认输出目录：源路径下的 ``like/``（需求 1）。

        未选源目录时返回 None（前端显示为空而不是 "None"）。
        """
        if self.source_dir is None:
            return None
        return Path(self.source_dir) / "like"

    def ensure_dirs(self) -> None:
        for d in (self.home, self.thumb_dir, self.models_dir):
            d.mkdir(parents=True, exist_ok=True)


def load_config(**overrides: object) -> AppConfig:
    """从环境变量加载配置，允许关键字覆盖。"""
    cfg = AppConfig(
        llm_base_url=os.environ.get(ENV_LLM_BASE, DEFAULT_BASE_URL),
        llm_model=os.environ.get(ENV_LLM_MODEL, DEFAULT_MODEL),
    )
    for k, v in overrides.items():
        if v is not None and hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


# ---------------------------------------------------------------------------
# 本机设置持久化
# ---------------------------------------------------------------------------
# 说明：默认「API Key 不落盘」。只有用户在设置弹窗里主动勾选「记住 API Key」
# 时，才把 Key 连同界面配置写入 ~/.photocurator/settings.json（本机文件，
# 权限 0600）。这是为了让桌面版重启后 AI 点评按钮仍可点击——否则每次启动
# 都要重新填 Key，按钮一直是灰的。环境变量始终优先于该文件。
import json as _json

_SETTINGS_FILE = "settings.json"
_PERSIST_KEYS = (
    "source_dir", "target_dir", "copy_mode", "use_models", "use_subject_detection",
    "use_rembg", "use_pyiqa", "pyiqa_metric", "pyiqa_metrics", "use_llm",
    "llm_base_url", "llm_model", "llm_top_n",
    "llm_score_weight", "llm_api_key", "score_mode", "model_weights",
)


def settings_path(home: Path | None = None) -> Path:
    base = Path(home) if home else _env_path(ENV_WORKDIR, Path.home() / ".photocurator")
    return base / _SETTINGS_FILE


def load_settings(home: Path | None = None) -> dict[str, object]:
    """读取本机设置文件；不存在或损坏时返回空字典。"""
    p = settings_path(home)
    if not p.exists():
        return {}
    try:
        data = _json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(values: dict[str, object], home: Path | None = None) -> Path:
    """写入本机设置（仅保存白名单字段）。文件权限 0600。"""
    import os as _os
    import stat as _stat

    p = settings_path(home)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in values.items() if k in _PERSIST_KEYS}
    p.write_text(_json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        p.chmod(_stat.S_IRUSR | _stat.S_IWUSR)
    except OSError:  # Windows 上 chmod 可能无效，忽略
        pass
    return p


#: 历史上把 None 序列化成字符串写进了 settings.json（str(None) == "None"），
#: 读回来会被当成真实路径，导致界面显示 "None" 且目录操作全部失败。
_NULLISH = {"", "none", "null"}


def _is_nullish(v: object) -> bool:
    """判断设置值是否等价于「空」。"""
    if v is None:
        return True
    if isinstance(v, str):
        return v.strip().lower() in _NULLISH
    return False


def apply_settings(cfg: AppConfig, home: Path | None = None) -> AppConfig:
    """把本机设置覆盖到配置对象（环境变量里已有的 Key 优先）。"""
    settings = load_settings(home)
    for k, v in settings.items():
        if k not in _PERSIST_KEYS:
            continue
        if _is_nullish(v):
            # 空值：把配置复位为 None（而不是塞进字符串 "None"）
            if k in ("source_dir", "target_dir"):
                setattr(cfg, k, None)
            continue
        if k == "llm_api_key" and cfg.llm_api_key:
            continue  # 环境变量优先
        if k == "pyiqa_metrics":
            # 多模型列表：旧配置只有 pyiqa_metric，这里做兼容迁移
            if not isinstance(v, list):
                continue
            cfg.pyiqa_metrics = [str(x) for x in v if isinstance(x, str) and x]
            continue
        if k in ("source_dir", "target_dir"):
            p = Path(str(v)).expanduser()
            # 目录不存在（磁盘未挂载/路径写错）时按空处理，避免后续操作全部失败
            if not p.is_dir():
                continue
            v = p
        setattr(cfg, k, v)
    try:
        cfg.llm_score_weight = min(1.0, max(0.0, float(cfg.llm_score_weight)))
    except (TypeError, ValueError):
        cfg.llm_score_weight = 0.5
    if getattr(cfg, "score_mode", None) not in ("absolute", "percentile"):
        # 配置写错时安全回落到绝对分，不让分数体系意外切换
        cfg.score_mode = "absolute"
    cfg.model_weights = sanitize_model_weights(getattr(cfg, "model_weights", None))
    # settings.json 里若显式写了 pyiqa_metrics（哪怕是空列表），说明用户主动
    # 管理过多选状态，不应再用旧的单值 pyiqa_metric 兜底；只有旧配置（根本没有
    # 这个键）才需要迁移。
    _sync_pyiqa_metrics(cfg, legacy_fallback=("pyiqa_metrics" not in settings))
    return cfg


def sanitize_model_weights(raw: object) -> dict[str, float]:
    """清洗本地模型权重：只保留正数有限值；空字典表示等权取平均。"""
    cleaned: dict[str, float] = {}
    if isinstance(raw, dict):
        for name, val in raw.items():
            if not isinstance(name, str) or not name:
                continue
            try:
                w = float(val)
            except (TypeError, ValueError):
                continue
            if math.isfinite(w) and w > 0:
                cleaned[name] = w
    return cleaned


def _sync_pyiqa_metrics(cfg: AppConfig, legacy_fallback: bool = True) -> None:
    """保持 ``pyiqa_metrics`` 与 ``pyiqa_metric`` / ``use_pyiqa`` 三者一致。

    - 旧配置只有 ``pyiqa_metric``（单值）→ 迁移成单元素列表；
    - ``legacy_fallback=True`` 且列表为空但 ``use_pyiqa`` 为 True → 用
      ``pyiqa_metric`` 兜底（兼容老版本配置）；
    - ``legacy_fallback=False`` 且列表为空 → 视为用户主动全部取消，关闭；
    - 列表非空 → ``pyiqa_metric`` 同步为列表首项（兼容旧代码路径）。
    """
    metrics = [m for m in (cfg.pyiqa_metrics or []) if isinstance(m, str) and m]
    if not metrics and legacy_fallback and cfg.use_pyiqa and cfg.pyiqa_metric:
        metrics = [cfg.pyiqa_metric]
    cfg.pyiqa_metrics = metrics
    if metrics:
        cfg.use_pyiqa = True
        cfg.pyiqa_metric = metrics[0]
    elif cfg.use_pyiqa and not metrics:
        # 开启了但一个模型都没选：没有模型可跑，退回关闭更诚实
        cfg.use_pyiqa = False
