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
from ..pipeline.dedup import PhotoRef, group_similar, parse_exif_datetime
from ..pipeline.exporter import build_plan, execute_export
from ..pipeline.orchestrator import Pipeline
from ..pipeline.scanner import expand_formats, extract_exif, make_thumb, open_image
from ..scoring.classifier import classifier_status
from ..scoring.deterministic import template_suggestions
from ..scoring.fusion import spearman
from ..scoring.models import model_status
from ..scoring.templates import CATEGORY_LABELS, DIMENSION_LABELS, TEMPLATES
from ..storage.db import Database

log = logging.getLogger(__name__)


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
    use_llm: bool | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_api_key: str | None = None
    llm_top_n: int | None = None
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
    detail: str = "low"
    top_n: int | None = None


class ExportPlanIn(BaseModel):
    target_dir: str | None = None
    mode: str | None = None
    min_score: float | None = None
    selected_ids: list[int] | None = None
    #: 连拍组是否只导出组内最优（plan 与 run 必须用同一值，否则数量对不上）
    keep_only_best_in_group: bool = True
    #: 导出范围：source（当前源目录）/ history（全库已评分）/ favorite（收藏）
    scope: str = "source"
    date_from: str | None = None
    date_to: str | None = None
    formats: str | None = None
    #: RAW 底片目录：按主文件名匹配，匹配到的底片一并复制到目标目录
    raw_source_dir: str | None = None


class ExportRunIn(BaseModel):
    target_dir: str
    mode: str = "copy"
    min_score: float | None = None
    selected_ids: list[int] | None = None
    write_sidecar: bool = True
    write_reports: bool = True
    keep_only_best_in_group: bool = True
    scope: str = "source"
    date_from: str | None = None
    date_to: str | None = None
    formats: str | None = None
    raw_source_dir: str | None = None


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
        if self.cfg.source_dir and Path(self.cfg.source_dir).is_dir():
            self.source_root = str(Path(self.cfg.source_dir).resolve())
        self.db = Database(self.cfg.db_path)
        self.pipeline = Pipeline(self.cfg, self.db)
        self.provider: OpenAICompatProvider | None = None
        self.cost = CostTracker()
        self.job: dict[str, Any] = {"running": False, "stage": "", "done": 0, "total": 0, "detail": ""}
        self.job_lock = threading.Lock()
        self.source_root: str | None = None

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
            "use_llm": c.use_llm,
            "llm_base_url": c.llm_base_url,
            "llm_model": c.llm_model,
            "llm_has_key": bool(c.llm_api_key),
            "llm_top_n": c.llm_top_n,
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
        state.set_provider()
        # 用户显式勾选「记住」才落盘；Key 未勾选时从待保存字典剔除。
        if payload.remember_key or payload.remember_config:
            from ..config import load_settings, save_settings
            saved = load_settings(c.home)
            for k in ("source_dir", "target_dir", "copy_mode", "use_models", "use_llm",
                      "llm_base_url", "llm_model", "llm_top_n"):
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
        return {
            "job": state.job_snapshot(),
            "db": state.db.stats(),
            "source_root": state.source_root,
            "cost": state.cost.as_dict(),
            "model_status": model_status(),
            "classifier_status": classifier_status(),
        }

    @app.get("/api/progress")
    def get_progress() -> dict[str, Any]:
        return state.job_snapshot()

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
                -- 组内成员数：group_members 每行是一个成员，
                -- 因此要按 group_id 聚合出「该组有多少张」，再映射回每个成员。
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
    def get_group(group_id: str) -> dict[str, Any]:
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
        members = []
        for r in rows:
            brief = _photo_brief({
                **dict(r),
                "group_size": len(rows),
            })
            members.append(brief)
        return {"group_id": group_id, "count": len(members), "members": members}

    # ---- 单张详情 ----
    @app.get("/api/photos/{photo_id}")
    def get_photo(photo_id: int) -> dict[str, Any]:
        row = state.db.query_one(
            "SELECT p.*, a.total, a.dims, a.category, a.reasons, a.group_id, a.is_group_best, "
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
        suggestions = []
        raw = scores.get("sharpness")
        noise = scores.get("noise")
        if raw is not None:
            from ..scoring.deterministic import DeterministicMetrics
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
                        "WHERE s.metric = ? AND s.raw_value IS NOT NULL",
                        (metric,),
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
        """原图（用于详情面板大图）。"""
        row = state.db.query_one("SELECT path FROM photos WHERE id=?", (photo_id,))
        if row is None:
            raise HTTPException(404, "照片不存在")
        p = Path(row["path"])
        if not p.exists():
            raise HTTPException(404, "原图缺失")
        return FileResponse(p)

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

    @app.post("/api/review")
    def start_review(payload: ReviewIn) -> dict[str, Any]:
        if state.job_snapshot()["running"]:
            raise HTTPException(409, "已有任务在运行")
        provider = state.provider or state.set_provider()
        if provider is None:
            raise HTTPException(400, "未配置 API Key")

        source = state.cfg.source_dir
        # 指定单张点评时不需要源目录（照片可能来自历史视图里的其它目录）
        if source is None and not payload.photo_ids:
            raise HTTPException(400, "未设置源目录")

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
                    photo_ids=payload.photo_ids or None,
                )
                ok = sum(1 for o in outcomes if o.ok)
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
            keep_only_best_in_group=payload.keep_only_best_in_group,
            scope=payload.scope,
            date_from=payload.date_from,
            date_to=payload.date_to,
            formats=payload.formats,
            raw_source_dir=payload.raw_source_dir,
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
            keep_only_best_in_group=payload.keep_only_best_in_group,
            scope=payload.scope,
            date_from=payload.date_from,
            date_to=payload.date_to,
            formats=payload.formats,
            raw_source_dir=payload.raw_source_dir,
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
