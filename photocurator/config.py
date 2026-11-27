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
    "source_dir", "target_dir", "copy_mode", "use_models", "use_llm",
    "llm_base_url", "llm_model", "llm_top_n", "llm_api_key",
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
    for k, v in load_settings(home).items():
        if k not in _PERSIST_KEYS:
            continue
        if _is_nullish(v):
            # 空值：把配置复位为 None（而不是塞进字符串 "None"）
            if k in ("source_dir", "target_dir"):
                setattr(cfg, k, None)
            continue
        if k == "llm_api_key" and cfg.llm_api_key:
            continue  # 环境变量优先
        if k in ("source_dir", "target_dir"):
            p = Path(str(v)).expanduser()
            # 目录不存在（磁盘未挂载/路径写错）时按空处理，避免后续操作全部失败
            if not p.is_dir():
                continue
            v = p
        setattr(cfg, k, v)
    return cfg
