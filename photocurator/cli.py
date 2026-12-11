"""命令行入口。

无 GUI 也能完整跑通筛选流程（便于批处理、CI 验证、远程服务器使用）。

常用::

    photocurator --version
    photocurator scan   D:/photos
    photocurator score  D:/photos --models
    photocurator run    D:/photos --target D:/photos/like --mode copy
    photocurator review D:/photos --top-n 20
    photocurator export D:/photos --target D:/photos/like --min-score 70
    photocurator serve  --port 8760
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import __version__
from .config import DEFAULT_BASE_URL, DEFAULT_MODEL, load_config
from .llm.provider import OpenAICompatProvider
from .pipeline.exporter import build_plan, execute_export
from .pipeline.orchestrator import Pipeline
from .storage.db import Database


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _progress(stage: str, done: int, total: int, detail: str) -> None:
    pct = f"{done * 100 // max(1, total):3d}%" if total else "  --"
    line = f"\r[{stage:<8}] {pct} {done}/{total} {detail[:48]:<48}"
    sys.stdout.write(line)
    sys.stdout.flush()
    if total and done >= total:
        sys.stdout.write("\n")


def cmd_version(_args: argparse.Namespace) -> int:
    print(f"PhotoCurator {__version__}")
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    cfg = load_config()
    db = Database(cfg.db_path)
    pipe = Pipeline(cfg, db)
    source = Path(args.source).resolve()
    print(f"扫描 {source} …")
    stats = pipe.scan(source, progress=_progress)
    print(f"完成：共 {stats.total} 张，处理 {stats.processed}，复用缓存 {stats.reused}，失败 {stats.failed}")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    cfg = load_config()
    db = Database(cfg.db_path)
    pipe = Pipeline(cfg, db)
    source = Path(args.source).resolve()
    scored, classified = pipe.analyze(source, use_models=args.models, progress=_progress)
    pipe.fuse_and_group(source, progress=_progress)
    print(f"完成：评分 {scored} 张，分类 {classified} 张")
    groups = int(db.scalar("SELECT COUNT(*) FROM groups") or 0)
    print(f"相似组：{groups} 个")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config()
    cfg.source_dir = Path(args.source).resolve()
    db = Database(cfg.db_path)
    pipe = Pipeline(cfg, db)
    provider = None
    if args.llm and cfg.llm_api_key:
        provider = OpenAICompatProvider(cfg.llm_base_url, cfg.llm_api_key, cfg.llm_model)
    print(f"全流程 {cfg.source_dir} …")
    result = pipe.run_all(
        cfg.source_dir, use_models=args.models, provider=provider,
        top_n=args.top_n, progress=_progress,
    )
    print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    cfg = load_config()
    if not cfg.llm_api_key:
        print("错误：未配置 API Key。请设置环境变量 MINIMAX_API_KEY。", file=sys.stderr)
        return 2
    cfg.source_dir = Path(args.source).resolve()
    db = Database(cfg.db_path)
    pipe = Pipeline(cfg, db)
    provider = OpenAICompatProvider(cfg.llm_base_url, cfg.llm_api_key, cfg.llm_model)
    print(f"大模型点评（Top {args.top_n}）…")
    outcomes = pipe.run_llm(cfg.source_dir, provider, top_n=args.top_n, progress=_progress)
    ok = sum(1 for o in outcomes if o.ok)
    print(f"完成：成功 {ok}/{len(outcomes)}")
    for o in outcomes:
        if not o.ok:
            print(f"  失败 photo_id={o.photo_id}: {o.error}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    cfg = load_config()
    cfg.source_dir = Path(args.source).resolve()
    db = Database(cfg.db_path)
    target = Path(args.target).resolve() if args.target else cfg.default_target_dir
    if target is None:
        raise SystemExit("未指定目标目录：请用 --target 指定，或先设置源目录（默认导出到其下的 like/）")
    plan = build_plan(db, cfg.source_dir, target, mode=args.mode, min_score=args.min_score)
    print(f"dry-run：{plan.count} 张，目标 {target}（{args.mode}）")
    if args.dry_run:
        for it in plan.items[:20]:
            print(f"  {it.total:6.1f}  {it.rel_path}")
        if plan.count > 20:
            print(f"  … 其余 {plan.count - 20} 张省略")
        return 0
    if plan.count == 0:
        print("没有符合条件的照片")
        return 0
    result = execute_export(plan, write_sidecar=not args.no_sidecar, progress=_progress)
    print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
    return 0 if result.failed == 0 else 1


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .server.api import create_app

    app = create_app()
    print(f"PhotoCurator 服务启动：http://127.0.0.1:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def cmd_desktop(args: argparse.Namespace) -> int:
    """启动 桌面窗口（pywebview + 本地 FastAPI）。"""
    from .desktop import run

    return run(port=args.port, debug=args.verbose)


def cmd_llm_check(args: argparse.Namespace) -> int:
    cfg = load_config()
    if not cfg.llm_api_key:
        print("错误：未配置 API Key。请设置环境变量 MINIMAX_API_KEY。", file=sys.stderr)
        return 2
    provider = OpenAICompatProvider(cfg.llm_base_url, cfg.llm_api_key, cfg.llm_model)
    result = provider.health_check()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="photocurator",
        description="桌面端照片评分 / 分类 / 点评 / 筛选导出工具",
    )
    p.add_argument("--version", action="store_true", help="显示版本")
    p.add_argument("-v", "--verbose", action="store_true", help="输出调试日志")
    sub = p.add_subparsers(dest="command")

    s = sub.add_parser("scan", help="扫描源目录")
    s.add_argument("source")
    s.set_defaults(func=cmd_scan)

    s = sub.add_parser("score", help="本地评分 + 分类 + 融合去重")
    s.add_argument("source")
    s.add_argument("--models", action="store_true", help="启用 pyiqa 模型层（首次需下载权重）")
    s.set_defaults(func=cmd_score)

    s = sub.add_parser("run", help="全流程：扫描 → 评分 → 融合 → 去重 →（可选）点评")
    s.add_argument("source")
    s.add_argument("--models", action="store_true", help="启用 pyiqa 模型层")
    s.add_argument("--llm", action="store_true", help="启用大模型点评")
    s.add_argument("--top-n", type=int, default=30)
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("review", help="仅对候选集做大模型点评")
    s.add_argument("source")
    s.add_argument("--top-n", type=int, default=30)
    s.set_defaults(func=cmd_review)

    s = sub.add_parser("export", help="导出到目标目录")
    s.add_argument("source")
    s.add_argument("--target", default=None)
    s.add_argument("--mode", choices=["copy", "move"], default="copy")
    s.add_argument("--min-score", type=float, default=None)
    s.add_argument("--dry-run", action="store_true", help="只预览不执行")
    s.add_argument("--no-sidecar", action="store_true",
                   help="不写 XMP sidecar（照片与 RAW 底片都不写）")
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("serve", help="启动 Web 服务（前端 GUI）")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8760)
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("desktop", help="启动 桌面窗口")
    s.add_argument("--port", type=int, default=8760)
    s.set_defaults(func=cmd_desktop)

    s = sub.add_parser("llm-check", help="检查大模型端点连通性")
    s.set_defaults(func=cmd_llm_check)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)

    if args.version:
        return cmd_version(args)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"错误：{type(exc).__name__}: {exc}", file=sys.stderr)
        if args.verbose:
            raise
        return 1


if __name__ == "__main__":
    sys.exit(main())
