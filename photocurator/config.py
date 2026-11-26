"""全局配置与运行期路径。

设计原则：
- **API Key 绝不落库落盘**，只从环境变量读取（``MINIMAX_API_KEY``）。
- 所有运行时产物（数据库、缩略图缓存、模型）集中在 ``工作目录`` 下，便于整体清理与 .gitignore。
- 配置可通过环境变量覆盖，便于测试与打包后调试。
"""

from __future__ import annotations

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
DEFAULT_MODEL = "MiniMax-M3"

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
    use_llm: bool = False  # 是否启用 L4 大模型层
    llm_top_n: int = 30  # 大模型只处理 Top-N 候选
    llm_threshold_band: float = 8.0  # 阈值附近 ±N 分也送审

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
    def default_target_dir(self) -> Path:
        """默认输出目录：源路径下的 ``like/``（需求 1）。"""
        if self.source_dir is None:
            return Path.cwd() / "like"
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
