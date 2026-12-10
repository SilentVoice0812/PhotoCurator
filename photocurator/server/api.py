"""L5 FastAPI 服务端。

对外提供：
- ``/api/config``：读写运行配置（**API Key 只在内存，不回传给前端明文**）
- ``/api/scan``：启动扫描（后台任务 + 进度轮询）
- ``/api/photos``：照片列表（分页、筛选）
- ``/api/photos/{id}``：单张详情（维度明细、雷达图数据、点评、建议）
- ``/api/override``：人工覆写
- ``/api/review``：触发大模型点评
- ``/api/export/plan``：dry-run 导出清单
- ``/api/export/run``：执行导出
- ``/api/status``：全局状态

前端与后端同机，通过 pywebview 打开；也可直接用浏览器访问。
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from ..config import AppConfig, load_config
from ..llm.cache import CostTracker, ReviewOutcome, ReviewService
from ..llm.imageprep import encode_prepared
from ..llm.provider import PROVIDER_PRESETS, OpenAICompatProvider
from ..llm.prompts import PROMPT_VERSION
from ..localmodels import InstallManager, detect_runtime, model_status as local_model_status
from ..pipeline.dedup import PhotoRef, group_similar, parse_exif_datetime
from ..pipeline.deleter import build_delete_plan, execute_delete
from ..pipeline.exporter import build_plan, execute_export, select_photo_rows
from ..pipeline.orchestrator import Pipeline
from ..pipeline.scanner import (
    RAW_EXTENSIONS,
    expand_formats,
    extract_exif,
    full_preview_path,
    make_full_preview,
    make_thumb,
    open_image,
)
from ..scoring.classifier import classifier_status
from ..scoring.deterministic import template_suggestions
from ..scoring.fusion import spearman
from ..scoring.iqa import iqa_status
from ..scoring.models import model_status
from ..scoring.subject import rembg_status
from ..scoring.templates import CATEGORY_LABELS, DIMENSION_LABELS, TEMPLATES
from ..storage.db import Database, score_status_sql

log = logging.getLogger(__name__)

#: 浏览器 <img> 原生可显示的格式——这些直接返回原文件，避免有损重编码。
#: 其余（RAW / TIFF / HEIC 等）在 /api/preview 里解码转成 JPEG 后再返回。
BROWSER_NATIVE_EXTENSIONS: frozenset[str] = frozenset({
    ".jpg", ".jpeg", ".jpe", ".png", ".webp", ".gif", ".bmp", ".avif",
})


def _full_exif(path_str: str, size_bytes: int | None) -> dict[str, Any]:
    """按需读取完整 EXIF（含快门次数）并附上文件大小。

    扫描阶段只缓存少量关键字段，详细参数在用户查看「图片详细信息」时实时读取；
    按 (路径, 大小) 做小缓存，避免详情面板反复切换时重复解析大文件。
    """
    out: dict[str, Any] = {
        "file_size": size_bytes,
        "shutter_count": None,
    }
    try:
        with Image.open(path_str) as im:
            out.update(extract_exif(Path(path_str), im))
    except Exception:
        pass  # 损坏/RAW 等无法用 Pillow 打开时，仍返回文件大小等已知信息
    return out


# ---------------------------------------------------------------------------
# 请求模型
# ---------------------------------------------------------------------------
class ConfigIn(BaseModel):
    source_dir: str | None = None
    target_dir: str | None = None
    copy_mode: str | None = None
    use_models: bool | None = None
    use_subject_detection: bool | None = None  # YuNet 人像构图 + 睁眼度
    use_rembg: bool | None = None              # U²-Net 通用主体分割兜底
    use_pyiqa: bool | None = None              # pyiqa 学术 NR-IQA
    pyiqa_metric: str | None = None            # clipiqa+ / musiq / clipiqa
    use_llm: bool | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_api_key: str | None = None
    llm_top_n: int | None = None
    llm_score_weight: float | None = None  # 0~1；本地算法权重自动为 1 - 该值
    score_mode: str | None = None          # absolute | percentile
    model_weights: dict[str, float] | None = None  # 本地画质模型相对权重
    #: 用户主动勾选才把配置（含 Key）写入本机 settings.json；默认不落盘
    remember_key: bool = False
    remember_config: bool = False


class OverrideIn(BaseModel):
    photo_id: int
    decision: str = "unset"   # keep | exclude | unset
    category: str | None = None
    total_score: float | None = None
    note: str | None = None


class ReviewIn(BaseModel):
    photo_ids: list[int] = Field(default_factory=list)
    #: 前端当前缩略列表的显示顺序。后端点评（含筛选模式）按这个顺序从头处理，
    #: 让进度动画从前到后依次亮起，而不是按 scores 表里的分数/id 乱跳。
    sort_ids: list[int] = Field(default_factory=list)
    detail: str = "low"
    top_n: int | None = None
    #: 批量入口：为 True 时按下面的筛选条件选取要点评的照片（与列表/导出一致）。
    #: photo_ids 非空时优先用显式 id（多选模式）。两者都空时走原有 Top-N 候选逻辑。
    use_filter: bool = False
    scope: str = "source"
    category: str | None = None
    min_score: float | None = None
    max_score: float | None = None
    date_from: str | None = None
    date_to: str | None = None
    formats: str | None = None
    search: str | None = None
    #: 评分状态筛选：unscored / local / ai（与列表一致）
    score_status: str | None = None


class ExportPlanIn(BaseModel):
    target_dir: str | None = None
    mode: str | None = None
    min_score: float | None = None
    max_score: float | None = None
    selected_ids: list[int] | None = None
    #: 连拍组是否只导出组内最优（plan 与 run 必须用同一值，否则数量对不上）
    keep_only_best_in_group: bool = True
    #: 导出范围：source（当前源目录）/ history（全库已评分）/ favorite（收藏）
    scope: str = "source"
    #: 与列表一致的筛选条件（按筛选条件导出时传入）
    category: str | None = None
    date_from: str | None = None
    date_to: str | None = None
    formats: str | None = None
    #: 文件名模糊搜索（匹配相对路径，大小写不敏感）
    search: str | None = None
    #: RAW 底片目录：按主文件名匹配，匹配到的底片与照片一起导出
    #: 评分状态筛选：unscored / local / ai（与列表一致）
    score_status: str | None = None
    raw_source_dir: str | None = None
    #: 底片单独的目标目录；留空时落到照片目标目录的 RAW 子目录
    raw_target_dir: str | None = None
    #: 是否保留源目录层级；默认 False（平铺导出到目标目录根下）
    preserve_structure: bool = False


class ExportRunIn(BaseModel):
    target_dir: str
    mode: str = "copy"
    min_score: float | None = None
    max_score: float | None = None
    selected_ids: list[int] | None = None
    write_sidecar: bool = True
    write_reports: bool = True
    keep_only_best_in_group: bool = True
    scope: str = "source"
    category: str | None = None
    date_from: str | None = None
    date_to: str | None = None
    formats: str | None = None
    search: str | None = None
    #: 评分状态筛选：unscored / local / ai（与列表一致）
    score_status: str | None = None
    raw_source_dir: str | None = None
    raw_target_dir: str | None = None
    preserve_structure: bool = False


class DeleteIn(BaseModel):
    """物理删除请求：筛选条件与导出一致，delete_raw 控制是否连底片一起删。"""

    min_score: float | None = None
    max_score: float | None = None
    selected_ids: list[int] | None = None
    keep_only_best_in_group: bool = True
    scope: str = "source"
    category: str | None = None
    date_from: str | None = None
    date_to: str | None = None
    formats: str | None = None
    #: 文件名模糊搜索（匹配相对路径，大小写不敏感）
    search: str | None = None
    #: 评分状态筛选：unscored / local / ai（与列表一致）
    score_status: str | None = None
    #: 是否同时删除 RAW 底片（按主文件名在 raw_source_dir 内匹配）
    delete_raw: bool = False
    raw_source_dir: str | None = None
    #: 物理删除不可逆，必须显式确认为 True
    confirm: bool = False


# ---------------------------------------------------------------------------
# 应用状态
# ---------------------------------------------------------------------------
class AppState:
    """全局状态（单进程内存）。"""

    def __init__(self) -> None:
        self.cfg: AppConfig = load_config()
        self.cfg.ensure_dirs()
        # 载入用户主动保存的本机设置（含可选记住的 API Key）。
        # 环境变量里的 Key 优先，保证 CI/服务器部署不被本机文件覆盖。
        from ..config import apply_settings
        apply_settings(self.cfg, self.cfg.home)
        self.db = Database(self.cfg.db_path)
        self.pipeline = Pipeline(self.cfg, self.db)
        self.provider: OpenAICompatProvider | None = None
        self.cost = CostTracker()
        self.cost.apply_model(self.cfg.llm_model)
        self.job: dict[str, Any] = {"running": False, "stage": "", "done": 0, "total": 0, "detail": ""}
        self.job_lock = threading.Lock()
        self.source_root: str | None = None
        self.installer: InstallManager | None = None
        # 必须放在最后：cfg 可能刚被 create_app 覆盖，源目录要按最终配置解析
        self.sync_source_root()

    def sync_source_root(self) -> None:
        """按当前 ``cfg.source_dir`` 解析 ``source_root``。

        旧实现在 ``__init__`` 里先赋值、紧接着又把它重置成 ``None``，
        结果重启后列表的「当前源目录」视图丢掉过滤条件。放在独立方法里，
        ``create_app`` 覆盖 cfg 之后也能重新同步一次。
        """
        src = getattr(self.cfg, "source_dir", None)
        self.source_root = str(Path(src).resolve()) if src and Path(src).is_dir() else None

    def get_installer(self) -> InstallManager:
        """懒创建安装管理器（cfg 可能在 create_app 里被覆盖）。"""
        if self.installer is None or self.installer.models_dir != self.cfg.models_dir:
            def _auto_config(metric: str) -> None:
                from ..config import load_settings, save_settings
                # 安装完成只启用「刚装好的这一个」，不覆盖用户已经勾选的其他模型。
                # 否则下载第二个模型时，已启用的第一个会被挤掉，与多选取平均冲突。
                current = list(getattr(self.cfg, "pyiqa_metrics", []) or [])
                if not current and self.cfg.use_pyiqa and self.cfg.pyiqa_metric:
                    current = [self.cfg.pyiqa_metric]  # 兼容旧配置
                if metric not in current:
                    current.append(metric)
                self.cfg.pyiqa_metrics = current
                self.cfg.pyiqa_metric = current[0]
                self.cfg.use_pyiqa = True
                saved = load_settings(self.cfg.home)
                saved["use_pyiqa"] = True
                saved["pyiqa_metric"] = self.cfg.pyiqa_metric
                saved["pyiqa_metrics"] = current
                save_settings(saved, self.cfg.home)
                log.info("本地模型安装完成，已自动启用 pyiqa=%s（共 %d 个）", metric, len(current))

            self.installer = InstallManager(self.cfg.models_dir, on_success=_auto_config)
        return self.installer

    def set_provider(self) -> OpenAICompatProvider | None:
        """按当前配置创建 provider（无 Key 返回 None）。"""
        if not self.cfg.llm_api_key:
            self.provider = None
            return None
        self.provider = OpenAICompatProvider(
            base_url=self.cfg.llm_base_url,
            api_key=self.cfg.llm_api_key,
            model=self.cfg.llm_model,
        )
        # 单价跟随当前模型，界面成本估算不会沿用旧模型价格。
        self.cost.apply_model(self.cfg.llm_model)
        return self.provider

    def update_job(self, **kw: Any) -> None:
        with self.job_lock:
            self.job.update(kw)

    def job_snapshot(self) -> dict[str, Any]:
        with self.job_lock:
            return dict(self.job)


def create_app(cfg: AppConfig | None = None) -> FastAPI:
    """创建 FastAPI 应用。"""
    state = AppState()
    if cfg is not None:
        state.cfg = cfg
        state.cfg.ensure_dirs()
        state.db = Database(state.cfg.db_path)
        state.pipeline = Pipeline(state.cfg, state.db)
        # cfg 被覆盖，源目录过滤条件要按新配置重新解析
        state.sync_source_root()

    app = FastAPI(title="PhotoCurator", version="0.1.0")
    app.state.pc = state

    # ---- 配置 ----
    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        c = state.cfg
        from ..config import load_settings
        saved = load_settings(c.home)
        return {
            "remember_key": bool(saved.get("llm_api_key")),
            "remember_config": bool(saved),
            "source_dir": str(c.source_dir) if c.source_dir else None,
            "target_dir": str(c.target_dir) if c.target_dir else None,
            "default_target_dir": str(c.default_target_dir) if c.default_target_dir else None,
            "copy_mode": c.copy_mode,
            "use_models": c.use_models,
            "use_subject_detection": c.use_subject_detection,
            "use_rembg": c.use_rembg,
            "use_pyiqa": c.use_pyiqa,
            "pyiqa_metric": c.pyiqa_metric,
            "pyiqa_metrics": list(getattr(c, "pyiqa_metrics", []) or []),
            "score_mode": c.score_mode,
            "model_weights": dict(getattr(c, "model_weights", {}) or {}),
            "use_llm": c.use_llm,
            "llm_base_url": c.llm_base_url,
            "llm_model": c.llm_model,
            "llm_has_key": bool(c.llm_api_key),
            "llm_top_n": c.llm_top_n,
            "llm_score_weight": c.llm_score_weight,
            "local_score_weight": round(1.0 - c.llm_score_weight, 4),
            "home": str(c.home),
            "presets": PROVIDER_PRESETS,
            "categories": CATEGORY_LABELS,
            "dimensions": DIMENSION_LABELS,
            "templates": {
                k: {"label": t.label, "weights": t.normalized(), "focus": list(t.focus)}
                for k, t in TEMPLATES.items()
            },
            "model_status": model_status(),
            "classifier_status": classifier_status(),
            "iqa_status": iqa_status(),
            "rembg_status": rembg_status(),
            "prompt_version": PROMPT_VERSION,
        }

    @app.post("/api/config")
    def set_config(payload: ConfigIn) -> dict[str, Any]:
        c = state.cfg
        if payload.source_dir:
            p = Path(payload.source_dir).expanduser()
            if not p.is_dir():
                raise HTTPException(400, f"源目录不存在：{p}")
            c.source_dir = p.resolve()
            state.source_root = str(c.source_dir)
        if payload.target_dir:
            c.target_dir = Path(payload.target_dir).expanduser().resolve()
        if payload.copy_mode in ("copy", "move"):
            c.copy_mode = payload.copy_mode
        if payload.use_models is not None:
            c.use_models = payload.use_models
        if payload.use_subject_detection is not None:
            c.use_subject_detection = payload.use_subject_detection
        if payload.use_rembg is not None:
            c.use_rembg = payload.use_rembg
        if payload.use_pyiqa is not None:
            c.use_pyiqa = payload.use_pyiqa
        if payload.pyiqa_metric in ("clipiqa+", "clipiqa", "musiq"):
            c.pyiqa_metric = payload.pyiqa_metric
        if payload.use_llm is not None:
            c.use_llm = payload.use_llm
        if payload.llm_base_url:
            c.llm_base_url = payload.llm_base_url.rstrip("/")
        if payload.llm_model:
            c.llm_model = payload.llm_model
        if payload.llm_api_key:
            c.llm_api_key = payload.llm_api_key
        if payload.llm_top_n is not None:
            c.llm_top_n = max(1, payload.llm_top_n)
        if payload.llm_score_weight is not None:
            c.llm_score_weight = min(1.0, max(0.0, float(payload.llm_score_weight)))
        if payload.score_mode in ("absolute", "percentile"):
            c.score_mode = payload.score_mode
        if payload.model_weights is not None:
            from ..config import sanitize_model_weights
            c.model_weights = sanitize_model_weights(payload.model_weights)
        state.set_provider()
        # 用户显式勾选「记住」才落盘；Key 未勾选时从待保存字典剔除。
        if payload.remember_key or payload.remember_config:
            from ..config import load_settings, save_settings
            saved = load_settings(c.home)
            for k in ("source_dir", "target_dir", "copy_mode", "use_models",
                      "use_subject_detection", "use_rembg", "use_pyiqa", "pyiqa_metric",
                      "pyiqa_metrics", "score_mode", "model_weights",
                      "use_llm", "llm_base_url", "llm_model", "llm_top_n", "llm_score_weight"):
                val = getattr(c, k)
                # 目录为空时写 null，绝不能写字符串 "None"（那会被当成真实路径）
                if k in ("source_dir", "target_dir"):
                    saved[k] = str(val) if val else None
                else:
                    saved[k] = val
            if payload.remember_key:
                saved["llm_api_key"] = c.llm_api_key
            save_settings(saved, c.home)
        return {"ok": True, "llm_has_key": bool(c.llm_api_key)}

    # ---- 状态 ----
    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        # 界面左侧「本地增强」显示的是用户勾选的 pyiqa 画质模型，
        # 而 model_status.available 反映的是内置 torch 模型层，两者不是一回事。
        active_metrics = list(getattr(state.cfg, "pyiqa_metrics", []) or [])
        if state.cfg.use_pyiqa and not active_metrics and state.cfg.pyiqa_metric:
            active_metrics = [state.cfg.pyiqa_metric]
        installed_metrics = {
            m["metric"] for m in local_model_status(state.cfg.models_dir) if m["installed"]
        }
        ready_metrics = [m for m in active_metrics if m in installed_metrics]
        pending_metrics = [m for m in active_metrics if m not in installed_metrics]
        return {
            "job": state.job_snapshot(),
            "db": state.db.stats(),
            "source_root": state.source_root,
            "cost": state.cost.as_dict(),
            "model_status": model_status(),
            "classifier_status": classifier_status(),
            "local_enhance": {
                "enabled": bool(ready_metrics),
                "active_metrics": active_metrics,
                "ready_metrics": ready_metrics,
                "pending_metrics": pending_metrics,
            },
            # 让用户能确认当前分数体系（absolute=跨批稳定，percentile=旧批内分位）
            "score_mode": getattr(state.cfg, "score_mode", "absolute"),
        }

    @app.get("/api/progress")
    def get_progress() -> dict[str, Any]:
        return state.job_snapshot()

    # ---- 本地模型（自主下载/安装） ----
    @app.get("/api/local-models")
    def get_local_models() -> dict[str, Any]:
        models = local_model_status(state.cfg.models_dir)
        # 可同时启用多个指标（musiq + clipiqa+），融合时取平均分。
        # 兼容旧配置：只有 pyiqa_metric 时视作单元素列表。
        active_metrics = list(getattr(state.cfg, "pyiqa_metrics", []) or [])
        if state.cfg.use_pyiqa and not active_metrics and state.cfg.pyiqa_metric:
            active_metrics = [state.cfg.pyiqa_metric]
        for m in models:
            m["active"] = bool(m["installed"] and m["metric"] in active_metrics)
        return {
            "models": models,
            "runtime": detect_runtime(state.cfg.models_dir),
            "job": state.get_installer().snapshot(),
            "active_metric": (active_metrics[0] if active_metrics else None),
            "active_metrics": active_metrics,
        }

    @app.post("/api/local-models/install")
    def install_local_model(payload: dict[str, Any]) -> dict[str, Any]:
        model_id = str(payload.get("model_id") or "")
        try:
            started = state.get_installer().start(model_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        if not started:
            raise HTTPException(409, "已有本地模型正在安装，请等待完成")
        return {"ok": True, "model_id": model_id}

    @app.post("/api/local-models/activate")
    def activate_local_model(payload: dict[str, Any]) -> dict[str, Any]:
        """启用/停用已安装的模型，并持久化到 settings.json。

        **支持同时启用多个**（如 MUSIQ + CLIP-IQA+）：勾选/取消勾选只影响
        该模型本身，其它已启用的模型保持不变。评分时多个模型的分数取平均。
        """
        from ..config import load_settings, save_settings
        from ..localmodels import MODELS

        model_id = str(payload.get("model_id") or "")
        enabled = bool(payload.get("enabled", True))
        if model_id and model_id not in MODELS:
            raise HTTPException(400, f"未知模型：{model_id}")

        # 启用前确认该模型确实已完成验证安装
        if enabled and model_id:
            from ..localmodels import model_status
            item = next((m for m in model_status(state.cfg.models_dir) if m["id"] == model_id), None)
            if not item or not item["installed"]:
                raise HTTPException(409, "模型尚未安装完成，无法启用")

        # 当前已启用的 metric 列表（兼容旧配置）
        current = list(getattr(state.cfg, "pyiqa_metrics", []) or [])
        if state.cfg.use_pyiqa and not current and state.cfg.pyiqa_metric:
            current = [state.cfg.pyiqa_metric]

        if enabled and model_id:
            metric = MODELS[model_id].metric
            if metric not in current:
                current.append(metric)
        elif model_id:
            metric = MODELS[model_id].metric
            current = [m for m in current if m != metric]

        state.cfg.pyiqa_metrics = current
        state.cfg.use_pyiqa = bool(current)
        if current:
            state.cfg.pyiqa_metric = current[0]

        saved = load_settings(state.cfg.home)
        saved["use_pyiqa"] = state.cfg.use_pyiqa
        saved["pyiqa_metric"] = state.cfg.pyiqa_metric
        saved["pyiqa_metrics"] = current
        save_settings(saved, state.cfg.home)
        state.get_installer().clear_error()  # 启用成功后清掉上次失败的残留提示
        return {
            "ok": True,
            "active_metric": current[0] if current else None,
            "active_metrics": current,
            "enabled": enabled,
            "model_id": model_id,
        }

    @app.post("/api/local-models/clear-error")
    def clear_local_model_error() -> dict[str, Any]:
        """清除上一次失败提示（用户已知晓或准备重试时）。"""
        state.get_installer().clear_error()
        return {"ok": True}

    @app.get("/api/local-models/progress")
    def local_model_progress() -> dict[str, Any]:
        return state.get_installer().snapshot()

    @app.post("/api/local-models/cancel")
    def cancel_local_model() -> dict[str, Any]:
        return {"ok": state.get_installer().cancel()}

    # ---- 扫描 ----
    @app.post("/api/scan")
    def start_scan(payload: ConfigIn) -> dict[str, Any]:
        if state.job_snapshot()["running"]:
            raise HTTPException(409, "已有任务在运行")
        source = Path(payload.source_dir).expanduser() if payload.source_dir else state.cfg.source_dir
        if source is None or not Path(source).is_dir():
            raise HTTPException(400, "源目录无效")

        state.cfg.source_dir = Path(source).resolve()
        state.source_root = str(state.cfg.source_dir)

        def _progress(stage: str, done: int, total: int, detail: str) -> None:
            state.update_job(stage=stage, done=done, total=total, detail=detail)

        def _run() -> None:
            state.update_job(running=True, stage="scan", done=0, total=0, detail="")
            # 复位中止标志：上一次任务被中止后 _stop 会一直为 True，
            # 不复位的话这次任务会立刻退出（表现为「点了没反应」）。
            state.pipeline.resume()
            try:
                result = state.pipeline.run_all(
                    state.cfg.source_dir,
                    use_models=state.cfg.use_models,
                    provider=state.set_provider() if state.cfg.use_llm else None,
                    top_n=state.cfg.llm_top_n,
                    progress=_progress,
                )
                state.update_job(running=False, stage="done", detail=json.dumps(result.as_dict(), ensure_ascii=False))
            except Exception as exc:
                log.exception("管线失败")
                state.update_job(running=False, stage="error", detail=str(exc))

        threading.Thread(target=_run, daemon=True).start()
        return {"ok": True, "source": str(state.cfg.source_dir)}

    @app.post("/api/stop")
    def stop_job() -> dict[str, Any]:
        state.pipeline.stop()
        return {"ok": True}

    @app.post("/api/resume")
    def resume_job() -> dict[str, Any]:
        """清除中止标志，让下一次任务能正常启动。

        ``Pipeline.stop()`` 置的 ``_stop`` 是常驻标志，之前没有任何地方复位，
        导致中止一次之后**再点扫描会立刻退出**（看起来就是「点不动」）。
        """
        state.pipeline.resume()
        return {"ok": True}

    @app.post("/api/rescore")
    def rescore(payload: ConfigIn) -> dict[str, Any]:
        """重新评分：清空当前目录的旧本地评分并重跑（不重扫文件）。

        与 ``/api/scan`` 的区别：不重新扫描、不重复生成缩略图，
        只清掉 L1/L2/L3 的结果重新算；大模型点评缓存保留，不重复计费。
        """
        if state.job_snapshot()["running"]:
            raise HTTPException(409, "已有任务在运行")
        source = Path(payload.source_dir).expanduser() if payload.source_dir else state.cfg.source_dir
        if source is None or not Path(source).is_dir():
            raise HTTPException(400, "源目录无效")

        state.cfg.source_dir = Path(source).resolve()
        state.source_root = str(state.cfg.source_dir)

        def _progress(stage: str, done: int, total: int, detail: str) -> None:
            state.update_job(stage=stage, done=done, total=total, detail=detail)

        def _run() -> None:
            state.update_job(running=True, stage="analyze", done=0, total=0, detail="")
            # 复位中止标志（见 start_scan 的同名注释）
            state.pipeline.resume()
            try:
                result = state.pipeline.rescore(
                    state.cfg.source_dir,
                    use_models=state.cfg.use_models,
                    progress=_progress,
                )
                state.update_job(running=False, stage="done", detail=json.dumps(result.as_dict(), ensure_ascii=False))
            except Exception as exc:
                log.exception("重新评分失败")
                state.update_job(running=False, stage="error", detail=str(exc))

        threading.Thread(target=_run, daemon=True).start()
        return {"ok": True, "source": str(state.cfg.source_dir)}

    # ---- 目录选择（浏览器模式下用 Tkinter 弹窗）----
    @app.get("/api/pick-folder")
    def pick_folder() -> dict[str, Any]:
        """打开系统文件夹选择对话框（阻塞调用，前端按钮触发）。"""
        try:
            import tkinter as tk
            from tkinter import filedialog
        except Exception as exc:
            raise HTTPException(500, f"无法打开目录选择器：{exc}") from exc
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            path = filedialog.askdirectory(title="选择照片目录")
            root.destroy()
            return {"path": path or None}
        except Exception as exc:
            raise HTTPException(500, f"目录选择器异常：{exc}") from exc

    @app.get("/api/reveal/{photo_id}")
    def reveal_file(photo_id: int) -> dict[str, Any]:
        """在系统文件管理器中打开照片所在目录并选中该文件。

        Windows 用 ``explorer /select,``；macOS 用 ``open -R``；
        Linux 退化到打开所在目录。文件缺失时返回 404。
        """
        row = state.db.query_one("SELECT path FROM photos WHERE id=?", (photo_id,))
        if row is None:
            raise HTTPException(404, "照片不存在")
        p = Path(row["path"])
        if not p.exists():
            raise HTTPException(404, "原图缺失")

        try:
            if sys.platform == "win32":
                subprocess.Popen(["explorer", f"/select,{p}"])
            elif sys.platform == "darwin":
                subprocess.Popen(["open", "-R", str(p)])
            else:
                subprocess.Popen(["xdg-open", str(p.parent)])
            return {"ok": True}
        except Exception as exc:
            raise HTTPException(500, f"打开文件位置失败：{exc}") from exc

    # ---- 照片列表 ----
    @app.get("/api/photos")
    def list_photos(
        limit: int = 200,
        offset: int = 0,
        category: str | None = None,
        min_score: float | None = None,
        max_score: float | None = None,
        decision: str | None = None,
        group_best_only: bool = False,
        sort: str = "total",
        order: str = "desc",
        scope: str = "source",
        date_from: str | None = None,
        date_to: str | None = None,
        formats: str | None = None,
        search: str | None = None,
        score_status: str | None = None,
        include_missing: bool = False,
    ) -> dict[str, Any]:
        """照片列表。

        ``scope``：
        - ``source``  ：仅当前源目录（扫描/筛选时，默认）；
        - ``history`` ：全库所有**已评分**照片，跨目录（历史评分入口）；
        - ``favorite``：全库所有**收藏**照片，跨目录。

        历史/收藏模式强制走 LIMIT/OFFSET 分页，前端只渲染当前页，
        避免照片量大时一次性载入全部导致卡顿或占用大内存。
        """
        where: list[str] = []
        params: list[Any] = []
        if scope == "favorite":
            where.append("p.favorite = 1")
        elif scope == "history":
            where.append("a.total IS NOT NULL")
        else:
            if state.source_root:
                where.append("p.source_root = ?")
                params.append(state.source_root)
        # 评分状态：未评分 / 已本地评分 / 已 AI 评分（与导出、点评、删除共用语义）
        status_sql, status_params = score_status_sql(score_status)
        if status_sql:
            where.append(status_sql)
            params.extend(status_params)
        if category:
            where.append("a.category = ?")
            params.append(category)
        if min_score is not None:
            where.append("a.total >= ?")
            params.append(min_score)
        if max_score is not None:
            where.append("a.total <= ?")
            params.append(max_score)
        if decision:
            where.append("o.decision = ?")
            params.append(decision)
        if group_best_only:
            where.append("COALESCE(a.is_group_best, 1) = 1")
        # 拍摄日期区间。EXIF 的 taken_at 形如 "2026:10:31 16:23:12"，
        # 冒号不是 SQL 里的转义问题，但为了让字符串比较成立，
        # 这里统一转成 "YYYY-MM-DD HH:MM:SS" 形式再比较。
        if date_from:
            where.append(
                "REPLACE(SUBSTR(p.taken_at,1,10), ':', '-') >= ?"
            )
            params.append(date_from[:10])
        if date_to:
            where.append(
                "REPLACE(SUBSTR(p.taken_at,1,10), ':', '-') <= ?"
            )
            params.append(date_to[:10])
        if formats:
            # 逗号分隔的格式列表，如 "jpg,png"；raw 聚合值展开为所有 RAW 扩展名
            flist = expand_formats(formats)
            if flist:
                where.append(
                    f"LOWER(p.format) IN ({','.join('?' for _ in flist)})"
                )
                params.extend(flist)
        if search and search.strip():
            # 文件名/相对路径模糊查询，大小写不敏感；转义 LIKE 通配符
            pat = search.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            where.append("LOWER(p.rel_path) LIKE LOWER(?) ESCAPE '\\'")
            params.append(f"%{pat}%")
        if sort == "total":
            sort_expr = "a.total"
        elif sort == "name":
            sort_expr = "p.rel_path"
        elif sort == "size":
            sort_expr = "p.size_bytes"
        elif sort == "taken":
            # 拍摄时间：EXIF 缺失的排在最后（空串比任何日期都小，升序时自然靠前，
            # 所以这里用 NULLS LAST 语义的反向写法：升序时空值排末尾）
            sort_expr = "CASE WHEN p.taken_at IS NULL OR p.taken_at='' THEN 1 ELSE 0 END"
            sort_expr += ", p.taken_at"
        elif sort == "scanned":
            sort_expr = "p.mtime"
        elif sort == "recent":
            sort_expr = "a.updated_at"
        else:
            sort_expr = "p.id"
        direction = "DESC" if order == "desc" else "ASC"
        order_by = f"{sort_expr} {direction}, p.id DESC"

        clause = (" WHERE " + " AND ".join(where)) if where else ""
        # 原图是否还在以真实文件系统为准：默认隐藏已删除/移走的记录，
        # 避免缩略图位被黑块占位；include_missing=true 供排错/历史查看。
        # 先只取 id+path 做存在性判断（不加载 dims/reasons 等大字段），
        # 再按分页 id 回表取完整行，保持大库下分页查询依然轻量。
        if not include_missing:
            id_rows = state.db.query(
                f"SELECT p.id, p.path FROM photos p "
                f"LEFT JOIN assessments a ON a.photo_id=p.id "
                f"LEFT JOIN overrides o ON o.photo_id=p.id{clause} "
                f"ORDER BY {order_by}",
                params,
            )
            visible_ids = [
                int(r["id"]) for r in id_rows
                if r["path"] and Path(r["path"]).exists()
            ]
            total = len(visible_ids)
            page_ids = visible_ids[max(0, offset):max(0, offset) + max(1, limit)]
            if page_ids:
                holes = ",".join("?" for _ in page_ids)
                page_clause = f"{clause} AND" if clause else " WHERE "
                rows = state.db.query(
                    f"""
                    SELECT p.id, p.path, p.rel_path, p.thumb_path, p.width, p.height, p.format,
                           p.size_bytes, p.taken_at, p.camera, p.iso, p.aperture, p.shutter, p.focal_length,
                           a.total, a.dims, a.category, a.reasons, a.group_id, a.is_group_best,
                           a.updated_at AS scored_at,
                           p.favorite, o.decision, o.category AS ov_category, o.note,
                           COALESCE(gm.cnt, 0) AS group_size
                    FROM photos p
                    LEFT JOIN assessments a ON a.photo_id=p.id
                    LEFT JOIN overrides o ON o.photo_id=p.id
                    LEFT JOIN (
                        SELECT m.photo_id, g.cnt
                        FROM group_members m
                        JOIN (
                            SELECT group_id, COUNT(*) AS cnt
                            FROM group_members GROUP BY group_id
                        ) g ON g.group_id = m.group_id
                    ) gm ON gm.photo_id=p.id
                    {page_clause} p.id IN ({holes})
                    ORDER BY {order_by}
                    """,
                    [*params, *page_ids],
                )
            else:
                rows = []
        else:
            total = int(state.db.scalar(
                f"SELECT COUNT(*) FROM photos p LEFT JOIN assessments a ON a.photo_id=p.id "
                f"LEFT JOIN overrides o ON o.photo_id=p.id{clause}", params) or 0)
            rows = state.db.query(
                f"""
                SELECT p.id, p.path, p.rel_path, p.thumb_path, p.width, p.height, p.format,
                       p.size_bytes, p.taken_at, p.camera, p.iso, p.aperture, p.shutter, p.focal_length,
                       a.total, a.dims, a.category, a.reasons, a.group_id, a.is_group_best,
                       a.updated_at AS scored_at,
                       p.favorite, o.decision, o.category AS ov_category, o.note,
                       COALESCE(gm.cnt, 0) AS group_size
                FROM photos p
                LEFT JOIN assessments a ON a.photo_id=p.id
                LEFT JOIN overrides o ON o.photo_id=p.id
                LEFT JOIN (
                    SELECT m.photo_id, g.cnt
                    FROM group_members m
                    JOIN (
                        SELECT group_id, COUNT(*) AS cnt
                        FROM group_members GROUP BY group_id
                    ) g ON g.group_id = m.group_id
                ) gm ON gm.photo_id=p.id
                {clause}
                ORDER BY {order_by}
                LIMIT ? OFFSET ?
                """,
                [*params, max(1, limit), max(0, offset)],
            )
        return {
            "total": total,
            "offset": offset,
            "limit": limit,
            "items": [_photo_brief(r) for r in rows],
        }

    # ---- 分类计数（不受当前过滤条件影响，供分类标签显示）----
    @app.get("/api/category-counts")
    def category_counts(scope: str = "source") -> dict[str, Any]:
        where: list[str] = []
        params: list[Any] = []
        if scope == "favorite":
            where.append("p.favorite = 1")
        elif scope == "history":
            where.append("a.total IS NOT NULL")
        elif state.source_root:
            where.append("p.source_root = ?")
            params.append(state.source_root)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        rows = state.db.query(
            f"""
            SELECT a.category AS category, COUNT(*) AS n
            FROM photos p JOIN assessments a ON a.photo_id = p.id
            {clause} GROUP BY a.category
            """,
            params,
        )
        return {str(r["category"]): int(r["n"]) for r in rows if r["category"]}

    # ---- 相似组：返回组内全部成员，供缩略图堆叠展开时加载 ----
    @app.get("/api/group/{group_id}")
    def get_group(group_id: str, include_missing: bool = False) -> dict[str, Any]:
        rows = state.db.query(
            """
            SELECT p.id, p.path, p.rel_path, p.thumb_path, p.width, p.height, p.format,
                   p.size_bytes, p.taken_at, p.favorite, p.camera,
                   a.total, a.dims, a.category, a.reasons, a.group_id, a.is_group_best,
                   o.decision, o.note
            FROM group_members gm
            JOIN photos p ON p.id = gm.photo_id
            LEFT JOIN assessments a ON a.photo_id = p.id
            LEFT JOIN overrides o ON o.photo_id = p.id
            WHERE gm.group_id = ?
            ORDER BY a.is_group_best DESC, a.total DESC, p.id ASC
            """,
            (group_id,),
        )
        if not include_missing:
            rows = [r for r in rows if r["path"] and Path(r["path"]).exists()]
        members = []
        for r in rows:
            brief = _photo_brief({
                **dict(r),
                "group_size": len(rows),
            })
            members.append(brief)
        return {"group_id": group_id, "count": len(members), "members": members}

    # ---- 相似组：把某张设为组内代表（缩略图置顶 / 导出代表）----
    @app.post("/api/group/{group_id}/best")
    def set_group_best(group_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        photo_id = payload.get("photo_id")
        if not isinstance(photo_id, int):
            raise HTTPException(400, "photo_id 必须是整数")
        if not state.db.set_group_best(group_id, photo_id):
            raise HTTPException(404, "照片不在该相似组，或尚未评分")
        return {"ok": True, "group_id": group_id, "photo_id": photo_id}

    # ---- 单张详情 ----
    @app.get("/api/photos/{photo_id}")
    def get_photo(photo_id: int) -> dict[str, Any]:
        row = state.db.query_one(
            "SELECT p.*, a.total, a.dims, a.category, a.reasons, a.group_id, a.is_group_best, "
            "a.score_source, a.local_dims, a.local_total, a.llm_dims, a.llm_total, "
            "o.decision, o.note FROM photos p "
            "LEFT JOIN assessments a ON a.photo_id=p.id "
            "LEFT JOIN overrides o ON o.photo_id=p.id WHERE p.id=?",
            (photo_id,),
        )
        if row is None:
            raise HTTPException(404, "照片不存在")

        scores = state.db.get_scores(photo_id)
        # 注意：外层查询结果也叫 row，这里用不同变量名避免遮蔽
        sub = {
            name: (s["raw_value"] if s["raw_value"] is not None else None)
            for name, s in scores.items()
        }

        # 模板化建议（离线兜底）：需要「批内分位数」上下文，
        # 因为绝对 Laplacian 值跨题材不可比，批内相对位置才有意义。
        # 注意这里只取当前算法版本的行：混进旧版本会把分布拉歪。
        suggestions = []
        raw = scores.get("sharpness")
        noise = scores.get("noise")
        if raw is not None:
            from ..scoring.deterministic import ALGO_VERSION, DeterministicMetrics
            from ..scoring.fusion import percentile_rank

            def _batch_percentile(metric: str, value: float | None) -> float:
                """该指标在全体照片中的分位数。"""
                if value is None:
                    return 0.5
                vals = [
                    float(r["raw_value"])
                    for r in state.db.query(
                        "SELECT s.raw_value FROM scores s "
                        "JOIN photos p ON p.id = s.photo_id "
                        "WHERE s.metric = ? AND s.version = ? AND s.raw_value IS NOT NULL",
                        (metric, ALGO_VERSION),
                    )
                ]
                if len(vals) < 2:
                    return 0.5
                ranks = percentile_rank(vals)
                return float(ranks[min(range(len(vals)), key=lambda i: abs(vals[i] - value))])

            def _sv(metric: str) -> float:
                row = scores.get(metric)
                return float(row["raw_value"] or 0.0) if row else 0.0

            m = DeterministicMetrics(
                sharpness=_sv("sharpness"),
                exposure=_sv("exposure"),
                noise=_sv("noise"),
                white_balance=_sv("white_balance"),
                level=_sv("level"),
                exposure_bias_ev=_sv("exposure_bias_ev"),
                tilt_degrees=_sv("tilt_degrees"),
                highlight_ratio=_sv("highlight_ratio"),
                shadow_ratio=_sv("shadow_ratio"),
                color_cast=_sv("color_cast"),
                focus_score=_sv("focus_score"),
                mean_luma=_sv("mean_luma"),
            )
            sharp_pct = _batch_percentile("sharpness", m.sharpness)
            noise_pct = _batch_percentile("noise", m.noise)
            suggestions = [
                s.as_dict() for s in template_suggestions(m, sharp_pct, noise_pct)
            ]

        llm_row = state.db.query_one(
            "SELECT * FROM llm_reviews WHERE photo_id=? ORDER BY created_at DESC LIMIT 1",
            (photo_id,),
        )
        llm = None
        if llm_row is not None:
            try:
                llm = json.loads(llm_row["payload"])
            except (ValueError, TypeError):
                llm = None

        return {
            "id": photo_id,
            "path": row["path"],
            "rel_path": row["rel_path"],
            "thumb_path": row["thumb_path"],
            "width": row["width"],
            "height": row["height"],
            "format": row["format"],
            "exif": _full_exif(row["path"], row["size_bytes"]),
            "total": row["total"],
            "dims": _loads_dict(row["dims"]),
            "score_source": row["score_source"] if "score_source" in row.keys() else "local",
            "local_dims": _loads_dict(row["local_dims"]),
            "local_total": row["local_total"],
            "llm_dims": _loads_dict(row["llm_dims"]),
            "llm_total": row["llm_total"],
            "category": row["category"],
            "reasons": _loads_list(row["reasons"]),
            "group_id": row["group_id"],
            "is_group_best": row["is_group_best"],
            "favorite": bool(row["favorite"]),
            "decision": row["decision"],
            "note": row["note"],
            "sub_scores": sub,
            "suggestions": suggestions,
            "llm_review": llm,
            "llm_tokens": {
                "prompt": int(llm_row["prompt_tokens"] or 0) if llm_row else 0,
                "completion": int(llm_row["completion_tokens"] or 0) if llm_row else 0,
            },
        }

    @app.get("/api/thumb/{photo_id}")
    def get_thumb(photo_id: int) -> FileResponse:
        row = state.db.query_one(
            "SELECT thumb_path, path, sha256 FROM photos WHERE id=?", (photo_id,)
        )
        if row is None:
            raise HTTPException(404, "照片不存在")
        p = Path(row["thumb_path"]) if row["thumb_path"] else None
        # 旧批次可能因为缺 scipy 没生成缩略图；这里按需补生成并回写缓存，
        # 用户无需重新扫描就能看到预览。
        if p is None or not p.exists():
            src = Path(row["path"])
            if not src.exists():
                raise HTTPException(404, "原图缺失")
            try:
                img = open_image(src)
                try:
                    p = Path(make_thumb(img, state.cfg.thumb_dir, row["sha256"]))
                finally:
                    img.close()
                state.db.execute(
                    "UPDATE photos SET thumb_path=? WHERE id=?", (str(p), photo_id)
                )
            except Exception as exc:
                raise HTTPException(404, f"生成缩略图失败：{exc}")
        return FileResponse(p, media_type="image/jpeg")

    @app.get("/api/preview/{photo_id}")
    def get_preview(photo_id: int) -> FileResponse:
        """大图预览（详情面板 + 全屏灯箱）。

        浏览器原生支持的格式（JPEG/PNG/WebP 等）直接返回原文件；
        RAW / TIFF / HEIC 等浏览器不认识的格式，用 open_image 解码后转 JPEG
        并缓存到 <thumbs>/preview 目录，避免每次切换重复解码 RAW。
        """
        row = state.db.query_one("SELECT path, sha256 FROM photos WHERE id=?", (photo_id,))
        if row is None:
            raise HTTPException(404, "照片不存在")
        p = Path(row["path"])
        if not p.exists():
            raise HTTPException(404, "原图缺失")

        ext = p.suffix.lower()
        if ext in BROWSER_NATIVE_EXTENSIONS:
            return FileResponse(p)

        # 浏览器无法直接显示：解码 → 转 JPEG → 缓存
        digest = row["sha256"] or f"photo_{photo_id}"
        preview_dir = state.cfg.thumb_dir / "preview"
        cached = full_preview_path(preview_dir, digest)
        if not cached.exists():
            try:
                img = open_image(p)
                try:
                    make_full_preview(img, preview_dir, digest)
                finally:
                    img.close()
            except Exception as exc:
                raise HTTPException(404, f"生成预览失败（{p.suffix} 无法解码）：{exc}")
        return FileResponse(cached, media_type="image/jpeg")

    # ---- 人工覆写 ----
    @app.post("/api/override")
    def set_override(payload: OverrideIn) -> dict[str, Any]:
        if payload.decision not in ("keep", "exclude", "unset"):
            raise HTTPException(400, "decision 必须是 keep/exclude/unset")
        state.db.set_override(
            payload.photo_id, payload.decision, payload.category,
            payload.total_score, payload.note,
        )
        # 人工改判类别后必须立即同步到 assessments，否则前端读到的仍是旧类别，
        # 且下次 fuse 时会被重新覆盖回去。
        if payload.category:
            state.db.execute(
                "UPDATE assessments SET category=?, updated_at=strftime('%s','now') WHERE photo_id=?",
                (payload.category, payload.photo_id),
            )
        # 人工覆写分数同样要落到 assessments（排序/导出/显示都读它），
        # 只写 overrides 表会导致界面分数不变、导出仍按旧分数筛选。
        if payload.total_score is not None:
            state.db.execute(
                "UPDATE assessments SET total=?, updated_at=strftime('%s','now') WHERE photo_id=?",
                (payload.total_score, payload.photo_id),
            )
        return {"ok": True}

    # ---- 收藏 ----
    @app.post("/api/favorite/{photo_id}")
    def toggle_favorite(photo_id: int) -> dict[str, Any]:
        row = state.db.query_one("SELECT id FROM photos WHERE id=?", (photo_id,))
        if row is None:
            raise HTTPException(404, "照片不存在")
        value = state.db.toggle_favorite(photo_id)
        return {"ok": True, "favorite": value}

    # ---- 历史评分统计（跨目录，供入口角标）----
    @app.get("/api/history/stats")
    def history_stats() -> dict[str, Any]:
        return {
            "scored": int(state.db.scalar(
                "SELECT COUNT(*) FROM assessments WHERE total IS NOT NULL"
            ) or 0),
            "favorite": int(state.db.scalar(
                "SELECT COUNT(*) FROM photos WHERE favorite=1"
            ) or 0),
        }

    # ---- 大模型 ----
    @app.get("/api/llm/health")
    def llm_health() -> dict[str, Any]:
        provider = state.provider or state.set_provider()
        if provider is None:
            return {"ok": False, "error": "未配置 API Key"}
        return provider.health_check()

    def _review_target_ids(payload: ReviewIn) -> list[int] | None:
        """解析批量点评目标 id：显式多选优先，其次按筛选条件；返回 None 表示走 Top-N。

        结果统一按前端缩略列表顺序（sort_ids）排列；未在列表中的 id（例如已加载
        之外的筛选结果）按原顺序追加在后面，保证进度动画与界面顺序一致。
        """
        def _in_display_order(ids: list[int]) -> list[int]:
            if not payload.sort_ids:
                return ids
            rank = {int(i): n for n, i in enumerate(payload.sort_ids)}
            return sorted(ids, key=lambda i: rank.get(i, len(rank) + i))

        if payload.photo_ids:
            return _in_display_order([int(i) for i in payload.photo_ids])
        if not payload.use_filter:
            return None
        source = state.cfg.source_dir
        if source is None and payload.scope == "source":
            raise HTTPException(400, "未设置源目录")
        rows = select_photo_rows(
            state.db, source,
            min_score=payload.min_score, max_score=payload.max_score,
            keep_only_best_in_group=True, scope=payload.scope,
            category=payload.category, date_from=payload.date_from,
            date_to=payload.date_to, formats=payload.formats,
            search=payload.search, score_status=payload.score_status,
        )
        return _in_display_order([int(r["id"]) for r in rows])

    @app.post("/api/review/count")
    def review_count(payload: ReviewIn) -> dict[str, Any]:
        """预览批量点评将处理多少张（不启动任务、不计费）。"""
        ids = _review_target_ids(payload)
        if ids is None:
            # 未指定目标：与 Top-N 逻辑一致的候选数（供前端显示）
            n = int(state.db.scalar(
                "SELECT COUNT(*) FROM photos p JOIN assessments a ON a.photo_id=p.id "
                "WHERE p.decode_error IS NULL"
            ) or 0)
            return {"count": n, "mode": "topn"}
        return {"count": len(ids), "mode": "ids"}

    @app.post("/api/review")
    def start_review(payload: ReviewIn) -> dict[str, Any]:
        if state.job_snapshot()["running"]:
            raise HTTPException(409, "已有任务在运行")
        provider = state.provider or state.set_provider()
        if provider is None:
            raise HTTPException(400, "未配置 API Key")

        source = state.cfg.source_dir
        # 指定单张点评时不需要源目录（照片可能来自历史视图里的其它目录）
        if source is None and not payload.photo_ids and not payload.use_filter:
            raise HTTPException(400, "未设置源目录")
        target_ids = _review_target_ids(payload)
        if target_ids == []:
            raise HTTPException(400, "没有符合条件的照片")

        def _progress(stage: str, done: int, total: int, detail: str) -> None:
            state.update_job(stage=stage, done=done, total=total, detail=detail)

        def _run() -> None:
            state.update_job(running=True, stage="llm", done=0, total=0, detail="")
            try:
                outcomes = state.pipeline.run_llm(
                    source, provider,
                    top_n=payload.top_n or state.cfg.llm_top_n,
                    detail=payload.detail,
                    progress=_progress,
                    photo_ids=target_ids or None,
                )
                ok = sum(1 for o in outcomes if o.ok)
                # 单点评审也按当前权重更新总分/四维，列表与详情立即反映融合结果
                for outcome in outcomes:
                    if outcome.ok:
                        state.pipeline.apply_llm_to_photo(outcome.photo_id)
                state.update_job(
                    running=False, stage="done",
                    detail=json.dumps(
                        {"ok": ok, "total": len(outcomes),
                         "cost": state.cost.as_dict()}, ensure_ascii=False),
                )
            except Exception as exc:
                log.exception("点评失败")
                state.update_job(running=False, stage="error", detail=str(exc))

        threading.Thread(target=_run, daemon=True).start()
        return {"ok": True}

    # ---- 导出 ----
    @app.post("/api/export/plan")
    def export_plan(payload: ExportPlanIn) -> dict[str, Any]:
        source = state.cfg.source_dir
        if source is None and payload.scope == "source":
            raise HTTPException(400, "未设置源目录")
        target = Path(payload.target_dir).expanduser() if payload.target_dir else state.cfg.default_target_dir
        if target is None:
            raise HTTPException(400, "未指定目标目录：请先选择源目录，或在导出区手动填写")
        mode = payload.mode or state.cfg.copy_mode
        plan = build_plan(
            state.db, source, target,
            selected_ids=payload.selected_ids,
            mode=mode,
            min_score=payload.min_score,
            max_score=payload.max_score,
            keep_only_best_in_group=payload.keep_only_best_in_group,
            scope=payload.scope,
            category=payload.category,
            date_from=payload.date_from,
            date_to=payload.date_to,
            formats=payload.formats,
            search=payload.search,
            score_status=payload.score_status,
            raw_source_dir=payload.raw_source_dir,
            raw_target_dir=payload.raw_target_dir,
            preserve_structure=payload.preserve_structure,
        )
        return plan.as_dict()

    @app.post("/api/export/run")
    def export_run(payload: ExportRunIn) -> dict[str, Any]:
        source = state.cfg.source_dir
        if source is None and payload.scope == "source":
            raise HTTPException(400, "未设置源目录")
        target = Path(payload.target_dir).expanduser().resolve()
        plan = build_plan(
            state.db, source, target,
            selected_ids=payload.selected_ids,
            mode=payload.mode,
            min_score=payload.min_score,
            max_score=payload.max_score,
            keep_only_best_in_group=payload.keep_only_best_in_group,
            scope=payload.scope,
            category=payload.category,
            date_from=payload.date_from,
            date_to=payload.date_to,
            formats=payload.formats,
            search=payload.search,
            score_status=payload.score_status,
            raw_source_dir=payload.raw_source_dir,
            raw_target_dir=payload.raw_target_dir,
            preserve_structure=payload.preserve_structure,
        )
        if not plan.items:
            raise HTTPException(400, "没有符合条件的照片")

        state.update_job(running=True, stage="export", done=0, total=plan.count, detail="")

        def _progress(done: int, total: int, detail: str) -> None:
            state.update_job(stage="export", done=done, total=total, detail=detail)

        try:
            result = execute_export(
                plan,
                write_sidecar=payload.write_sidecar,
                write_reports=payload.write_reports,
                progress=_progress,
            )
        finally:
            state.update_job(running=False, stage="done")
        return result.as_dict()

    # ---- 物理删除（不可逆）----
    def _delete_plan_from_payload(payload: "DeleteIn"):
        source = state.cfg.source_dir
        if source is None and payload.scope == "source":
            raise HTTPException(400, "未设置源目录")
        if payload.delete_raw and not payload.raw_source_dir:
            raise HTTPException(400, "已勾选删除底片，必须填写 RAW 底片目录")
        return build_delete_plan(
            state.db, source,
            selected_ids=payload.selected_ids,
            min_score=payload.min_score,
            max_score=payload.max_score,
            keep_only_best_in_group=payload.keep_only_best_in_group,
            scope=payload.scope,
            category=payload.category,
            date_from=payload.date_from,
            date_to=payload.date_to,
            formats=payload.formats,
            search=payload.search,
            score_status=payload.score_status,
            delete_raw=payload.delete_raw,
            raw_source_dir=payload.raw_source_dir,
        )

    @app.post("/api/delete/plan")
    def delete_plan(payload: DeleteIn) -> dict[str, Any]:
        """物理删除清单预览（不改动任何文件）。"""
        return _delete_plan_from_payload(payload).as_dict()

    @app.post("/api/delete/run")
    def delete_run(payload: DeleteIn) -> dict[str, Any]:
        """执行物理删除。需 confirm=True（不可逆），先预览清单再确认。"""
        if not payload.confirm:
            raise HTTPException(400, "物理删除不可逆，请显式确认")
        plan = _delete_plan_from_payload(payload)
        if not plan.items:
            raise HTTPException(400, "没有符合条件的照片")

        state.update_job(running=True, stage="delete", done=0, total=plan.count, detail="")

        def _progress(done: int, total: int, detail: str) -> None:
            state.update_job(stage="delete", done=done, total=total, detail=detail)

        try:
            result = execute_delete(state.db, plan, progress=_progress)
        finally:
            state.update_job(running=False, stage="done")
        return result.as_dict()

    # ---- 静态前端 ----
    # 开发环境：项目根目录 = photocurator/server/api.py 的上两级（parents[2]）
    # 打包环境：PyInstaller 把 web/dist 放在 _MEIPASS/web/dist
    project_root = Path(__file__).resolve().parents[2]
    web_dir = project_root / "web" / "dist"
    if not web_dir.exists():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            web_dir = Path(meipass) / "web" / "dist"
    if web_dir.exists():
        app.mount("/assets", StaticFiles(directory=web_dir / "assets"), name="assets")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(web_dir / "index.html")

        # SPA 回退：非 /api 的未知路径一律交给前端路由
        @app.get("/{full_path:path}")
        def spa_fallback(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(404, "未知接口")
            candidate = web_dir / full_path
            if full_path and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(web_dir / "index.html")

    return app


def _photo_brief(r) -> dict[str, Any]:
    """列表项的精简结构。"""
    return {
        "id": r["id"],
        "rel_path": r["rel_path"],
        "name": Path(r["rel_path"]).name,
        # v=2 让升级前缓存的 404 失效，按需生成的缩略图立即可见
        "thumb_url": f"/api/thumb/{r['id']}?v=2",
        # 原图可能已被移动/删除：列表阶段就标记出来，避免详情面板打开成黑块
        "source_missing": bool(r["path"]) and not Path(r["path"]).exists() if "path" in r.keys() else False,
        "width": r["width"],
        "height": r["height"],
        "format": r["format"],
        "file_size": r["size_bytes"],
        "taken_at": r["taken_at"],
        "camera": r["camera"],
        "total": round(float(r["total"]), 1) if r["total"] is not None else None,
        "dims": {k: round(float(v), 4) for k, v in _loads_dict(r["dims"]).items()},
        "category": r["category"],
        "reasons": _loads_list(r["reasons"]),
        "group_id": r["group_id"],
        "is_group_best": r["is_group_best"],
        "group_size": int(r["group_size"] or 0),
        "favorite": bool(r["favorite"]) if "favorite" in r.keys() else False,
        "decision": r["decision"],
        "note": r["note"],
    }


def _loads_dict(v: str | None) -> dict:
    if not v:
        return {}
    try:
        d = json.loads(v)
        return d if isinstance(d, dict) else {}
    except (ValueError, TypeError):
        return {}


def _loads_list(v: str | None) -> list:
    if not v:
        return []
    try:
        d = json.loads(v)
        return d if isinstance(d, list) else []
    except (ValueError, TypeError):
        return []
