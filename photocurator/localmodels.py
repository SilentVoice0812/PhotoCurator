"""本地可选模型：自主下载 / 安装 / 状态 / 推理桥接。

桌面打包版刻意排除了 torch / pyiqa（避免安装包膨胀数 GB），因此本模块提供
「用户主动下载」路径：在 ``<home>/models/runtime`` 建一个独立 venv，安装
CPU 版 torch + pyiqa，再把模型权重下载到 ``<home>/models/weights``。评分时
由 :mod:`photocurator.scoring.iqa` 通过常驻子进程调用该 venv 里的 Python
执行推理，主进程完全不需要 torch。

设计要点：
- **不阻塞界面**：安装跑在后台线程，进度写在一个带锁的快照里供轮询；
- **真实进度**：解析 pip 与 torch.hub 的输出，映射到 0~100；
- **优雅降级**：任何一步失败都只影响该可选模型，主流程照常走本地算子；
- **自动配置**：安装完成后把 ``use_pyiqa`` 与 ``pyiqa_metric`` 写入应用配置
  并持久化，用户无需手动勾选。
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)

#: 模型目录。size_mb 用于界面提示，weight 为 torch.hub 文件名（在 pyiqa 缓存里）
@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    desc: str
    metric: str            # pyiqa metric 名
    weight: str            # torch.hub 缓存文件名
    size_mb: int
    note: str = ""


MODELS: dict[str, ModelSpec] = {
    "musiq": ModelSpec(
        id="musiq", name="MUSIQ 画质评估", metric="musiq",
        weight="musiq_koniq_ckpt-e95806b9.pth", size_mb=104,
        desc="KonIQ 数据集 SOTA，多尺度 Transformer，适合真实摄影失真与清晰度判断。",
        note="推荐首选：与本地画质算子各占 50%，改善浅景深/噪声照片误判。",
    ),
    "clipiqa+": ModelSpec(
        id="clipiqa+", name="CLIP-IQA+ 画质评估", metric="clipiqa+",
        # pyiqa 实际下载的是 learnable prompts（约 17KB），CLIP backbone 在 HF 缓存
        weight="CLIP-IQA%2B_learned_prompts-603f3273.pth", size_mb=244,
        desc="基于 CLIP 的零样本质量评估，泛化好，权重较大。",
        note="需要额外下载 OpenAI CLIP RN50，首装体积更大。",
    ),
}

#: 验证通过后写的标记文件：比文件名探测更可靠（CLIP-IQA+ 还依赖 HF 缓存里的 backbone）
_INSTALL_MARK = ".verified"


def _mark_dir(models_dir: Path) -> Path:
    d = models_dir / _INSTALL_MARK
    d.mkdir(parents=True, exist_ok=True)
    return d


def mark_verified(models_dir: Path, model_id: str) -> None:
    (_mark_dir(models_dir) / f"{model_id}.ok").write_text("1", encoding="ascii")

#: 运行时 venv 里的可执行文件
_VENV_PY_WIN = Path("Scripts") / "python.exe"
_VENV_PY_POSIX = Path("bin") / "python"

#: 用户缓存 torch.hub 权重的位置（pyiqa 默认从此处读取）
def _hub_dir() -> Path:
    return Path(os.environ.get("TORCH_HOME", str(Path.home() / ".cache" / "torch"))) / "hub" / "pyiqa"


def runtime_python(models_dir: Path) -> Path | None:
    """返回外部运行时 Python；不存在返回 None。"""
    py = models_dir / "runtime" / (_VENV_PY_WIN if os.name == "nt" else _VENV_PY_POSIX)
    return py if py.exists() else None


def _no_window_flags() -> int:
    """Windows 下隐藏子进程控制台窗口。"""
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


#: sitecustomize 在**每个** Python 解释器启动时自动导入，包括 venv 内部
#: pip / ensurepip 启动的孙进程。仅给直接子进程加 CREATE_NO_WINDOW 不够——
#: 孙进程由 Python 内部 subprocess.Popen 派生，会弹出黑色控制台窗口。
#: 这里做两件事：① 关掉自己已分配的控制台；② patch Popen，让自己派生的
#: 所有后代都自带 CREATE_NO_WINDOW，窗口根本不会被创建。
_SITECUSTOMIZE = """\
import os
try:
    import ctypes
    ctypes.windll.kernel32.FreeConsole()
except Exception:
    pass
try:
    import subprocess as _sp
    if os.name == "nt":
        _CREATE_NO_WINDOW = 0x08000000
        _OrigPopen = _sp.Popen
        class _QuietPopen(_OrigPopen):
            def __init__(self, *args, **kwargs):
                kwargs["creationflags"] = kwargs.get("creationflags", 0) | _CREATE_NO_WINDOW
                super().__init__(*args, **kwargs)
        _sp.Popen = _QuietPopen
except Exception:
    pass
"""


def _bootstrap_dir(models_dir: Path) -> Path:
    """创建包含 sitecustomize.py 的引导目录（幂等）。"""
    d = models_dir / "bootstrap"
    d.mkdir(parents=True, exist_ok=True)
    sc = d / "sitecustomize.py"
    if not sc.exists() or sc.read_text(encoding="utf-8") != _SITECUSTOMIZE:
        sc.write_text(_SITECUSTOMIZE, encoding="utf-8")
    return d


def _child_env(models_dir: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    """构造子进程环境：追加 bootstrap 到 PYTHONPATH，保留用户原有值。"""
    env = os.environ.copy()
    boot = str(_bootstrap_dir(models_dir))
    old = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = boot + (os.pathsep + old if old else "")
    if extra:
        env.update(extra)
    return env


def system_python() -> Path | None:
    """返回可用于创建 venv 的**真正** Python 解释器。

    PyInstaller 冻结后 ``sys.executable`` 指向 PhotoCurator.exe 本身。
    若直接拿它执行 ``-m venv``，会启动一个新的应用实例，撞上单实例文件锁
    并弹出「已在运行」对话框，安装进度卡在 4%。因此这里显式查找系统 Python。

    优先级：环境变量 PHOTOCURATOR_PYTHON → py 启动器 → PATH 中的 python/python3。
    """
    if not getattr(sys, "frozen", False):
        return Path(sys.executable)

    candidates: list[list[str]] = []
    env_py = os.environ.get("PHOTOCURATOR_PYTHON", "").strip()
    if env_py:
        candidates.append([env_py])
    if os.name == "nt":
        candidates.append(["py", "-3"])
    candidates.extend([["python"], ["python3"]])

    for cmd in candidates:
        try:
            out = subprocess.run(
                [*cmd, "-c", "import sys; print(sys.executable)"],
                capture_output=True, text=True, timeout=20, check=False,
                creationflags=_no_window_flags(),
            )
            if out.returncode != 0:
                continue
            lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
            if not lines:
                continue
            candidate = Path(lines[-1])
            # 排除 WindowsApps 的商店占位符，以及我们自己的 exe
            if candidate.is_file() and "python" in candidate.name.lower():
                return candidate
        except Exception:
            continue
    return None


def _has_pkg(py: Path, *names: str, models_dir: Path | None = None) -> bool:
    if not py.exists():
        return False
    try:
        out = subprocess.run(
            [str(py), "-c", "import " + ",".join(names)],
            capture_output=True, timeout=20, check=False,
            env=_child_env(models_dir) if models_dir is not None else None,
            creationflags=_no_window_flags(),
        )
        return out.returncode == 0
    except Exception:
        return False


#: detect_runtime 结果缓存：import torch 要 ~20s，绝不能每次 API 调用都跑
_RUNTIME_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_RUNTIME_CACHE_TTL = 120.0  # 秒；安装完会主动清缓存
_RUNTIME_CACHE_LOCK = threading.Lock()


def invalidate_runtime_cache(models_dir: Path) -> None:
    with _RUNTIME_CACHE_LOCK:
        _RUNTIME_CACHE.pop(str(models_dir), None)


def _site_packages(py: Path) -> Path | None:
    """从 venv 的 python.exe 推导 site-packages 目录。"""
    # <venv>/Scripts/python.exe -> <venv>/Lib/site-packages
    if os.name == "nt":
        d = py.parent.parent / "Lib" / "site-packages"
    else:
        version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        d = py.parent.parent / "lib" / version / "site-packages"
    return d if d.is_dir() else None


def _dist_info_ready(py: Path, *names: str) -> bool:
    """轻量检查包是否装好：看 dist-info 目录，避免 import torch 的 20 秒开销。"""
    sp = _site_packages(py)
    if sp is None:
        return False
    for name in names:
        # torch-2.15.0+cpu.dist-info / pyiqa-0.1.14.dist-info
        if not any(p.name.lower().startswith(f"{name.lower()}-") and p.name.lower().endswith(".dist-info")
                   for p in sp.iterdir()):
            return False
    return True


def detect_runtime(models_dir: Path) -> dict[str, Any]:
    """探测可用的推理后端，不触发任何下载（结果缓存 2 分钟）。"""
    key = str(models_dir)
    with _RUNTIME_CACHE_LOCK:
        cached = _RUNTIME_CACHE.get(key)
        if cached and time.time() - cached[0] < _RUNTIME_CACHE_TTL:
            return dict(cached[1])

    host_ok = bool(importlib.util.find_spec("torch")) and bool(importlib.util.find_spec("pyiqa"))
    py = runtime_python(models_dir)
    # 优先用 dist-info 快速判断（毫秒级）；仅在不确定时才 import 探测
    ext_ok = bool(py and (_dist_info_ready(py, "torch", "pyiqa")
                          or _has_pkg(py, "torch", "pyiqa", models_dir=models_dir)))
    result = {
        "host_available": host_ok,
        "external_available": ext_ok,
        "external_python": str(py) if py else None,
        "backend": "host" if host_ok else ("external" if ext_ok else None),
        "runtime_dir": str(models_dir / "runtime"),
    }
    with _RUNTIME_CACHE_LOCK:
        _RUNTIME_CACHE[key] = (time.time(), dict(result))
    return result


def model_status(models_dir: Path) -> list[dict[str, Any]]:
    """每个模型的安装状态。

    以「验证标记」为准：安装器只有在权重下载完、模型成功加载并完成一次
    试算后才写标记。文件名探测对 CLIP-IQA+ 不可靠——它的 learnable prompts
    只有 17KB，真正的 CLIP backbone 在 HF 缓存里，不是单个权重文件。
    """
    rt = detect_runtime(models_dir)
    hub = _hub_dir()
    backend_ready = rt["backend"] is not None
    marks = _mark_dir(models_dir)
    out: list[dict[str, Any]] = []
    for spec in MODELS.values():
        weight_path = hub / spec.weight
        verified = (marks / f"{spec.id}.ok").exists()
        # MUSIQ 单文件即权重；CLIP-IQA+ 权重仅 17KB，靠验证标记
        weight_ok = weight_path.exists() and (
            weight_path.stat().st_size > 1024 * 1024 or verified
        )
        installed = verified and backend_ready
        out.append({
            "id": spec.id, "name": spec.name, "desc": spec.desc,
            "note": spec.note, "size_mb": spec.size_mb, "metric": spec.metric,
            "weight_ready": weight_ok,
            "runtime_ready": backend_ready,
            "installed": installed,
            "weight_path": str(weight_path) if weight_ok else None,
        })
    return out


# ---------------------------------------------------------------------------
# 安装任务（后台线程 + 进度快照）
# ---------------------------------------------------------------------------
@dataclass
class InstallJob:
    running: bool = False
    model_id: str = ""
    stage: str = ""
    pct: int = 0
    detail: str = ""
    error: str | None = None
    done: bool = False
    cancel: threading.Event = field(default_factory=threading.Event)

    def snapshot(self) -> dict[str, Any]:
        return {
            "running": self.running, "model_id": self.model_id,
            "stage": self.stage, "pct": self.pct, "detail": self.detail,
            "error": self.error, "done": self.done,
        }


class InstallManager:
    """管理本地模型安装，线程安全。"""

    #: pip 下载/安装阶段占总进度的比例，权重下载占剩余
    _PIP_SPAN = 55
    _WEIGHT_SPAN = 40

    def __init__(self, models_dir: Path, on_success: Callable[[str], None] | None = None) -> None:
        self.models_dir = models_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.on_success = on_success
        self.job = InstallJob()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[str] | None = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self.job.snapshot()

    def clear_error(self) -> None:
        """清除上一次失败提示，避免成功后仍显示旧错误。"""
        with self._lock:
            if not self.job.running:
                self.job.error = None

    def start(self, model_id: str) -> bool:
        if model_id not in MODELS:
            raise ValueError(f"未知模型：{model_id}")
        with self._lock:
            if self.job.running:
                return False
            self.job = InstallJob(running=True, model_id=model_id, stage="准备中", pct=0)
            self._thread = threading.Thread(
                target=self._run, args=(MODELS[model_id], self.job), daemon=True
            )
            self._thread.start()
        return True

    def cancel(self) -> bool:
        with self._lock:
            if not self.job.running:
                return False
            self.job.cancel.set()
            self.job.detail = "正在取消…"
            proc = self._proc
        # 立即终止当前子进程，避免卡在 pip / venv 的长输出空档
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        return True

    def _set(self, job: InstallJob, **kw: Any) -> None:
        with self._lock:
            for k, v in kw.items():
                setattr(job, k, v)

    def _check(self, job: InstallJob) -> None:
        if job.cancel.is_set():
            raise _Cancelled()

    def _run(self, spec: ModelSpec, job: InstallJob) -> None:
        try:
            self._set(job, stage="检查运行环境", pct=2)
            self._check(job)

            rt = detect_runtime(self.models_dir)
            py = runtime_python(self.models_dir)
            if rt["host_available"]:
                # 源码环境已有 torch：直接复用当前解释器，无需建 venv
                self._set(job, stage="运行环境已就绪（复用主环境）", pct=10,
                          detail="检测到本机已安装 torch / pyiqa")
                py = system_python() or Path(sys.executable)
            else:
                py = self._ensure_runtime(py, job)

            self._check(job)
            self._download_weight(py, spec, job)

            self._check(job)
            self._set(job, stage="验证模型", pct=97, detail="加载模型并试算一张测试图…")
            if not self._verify(py, spec):
                # 给出可操作的诊断，而不是笼统的「不兼容」
                raise RuntimeError(
                    "模型试算未通过。请确认网络可访问 hf-mirror.com（CLIP-IQA+ 需下载 "
                    "OpenAI CLIP backbone），或换用 MUSIQ；本地评分会自动降级，不影响扫描。"
                )

            mark_verified(self.models_dir, spec.id)
            invalidate_runtime_cache(self.models_dir)
            self._set(job, stage="完成", pct=100, detail="已自动启用本地画质增强", done=True)
            if self.on_success:
                try:
                    self.on_success(spec.metric)
                except Exception as exc:
                    log.warning("安装后自动配置失败：%s", exc)
        except _Cancelled:
            self._set(job, stage="已取消", detail="", error=None)
        except Exception as exc:
            log.exception("本地模型安装失败：%s", spec.id)
            self._set(job, stage="失败", error=f"{type(exc).__name__}: {exc}", detail="")
        finally:
            self._set(job, running=False)

    def _ensure_runtime(self, py: Path | None, job: InstallJob) -> Path:
        """创建 venv 并安装 CPU 版 torch + pyiqa，解析 pip 进度。"""
        venv = self.models_dir / "runtime"
        py = venv / (_VENV_PY_WIN if os.name == "nt" else _VENV_PY_POSIX)
        if py.exists() and _has_pkg(py, "torch", "pyiqa", models_dir=self.models_dir):
            self._set(job, stage="运行环境已就绪", pct=10, detail="复用已安装的本地运行时")
            return py

        venv.mkdir(parents=True, exist_ok=True)
        self._set(job, stage="创建独立运行环境", pct=4,
                  detail="在用户目录创建 Python 虚拟环境，不影响系统")
        if not py.exists():
            base_py = system_python()
            if base_py is None:
                raise RuntimeError(
                    "未找到可用的 Python 解释器（3.10+）。请安装 Python，"
                    "或设置环境变量 PHOTOCURATOR_PYTHON 指向 python.exe 后重启应用。"
                )
            # 注意：打包版绝不能用 sys.executable（那是 PhotoCurator.exe 自身）
            self._run_cmd([str(base_py), "-m", "venv", str(venv)], job, weight=4)

        # 国内用镜像；PyTorch CPU wheel 从 official cpu index 拉
        self._set(job, stage="安装推理依赖 (torch CPU)", pct=8,
                  detail="首次约 200MB，请耐心等待…")
        idx = os.environ.get("PYTORCH_CPU_INDEX", "https://download.pytorch.org/whl/cpu")
        self._run_cmd(
            [str(py), "-m", "pip", "install", "--disable-pip-version-check",
             "--progress-bar", "on", "torch", "--index-url", idx],
            job, weight=30, base=8,
        )
        self.checkpoint(job, 38, "torch 安装完成")
        self._check(job)

        self._set(job, stage="安装画质评估库 (pyiqa)", pct=39, detail="")
        mirror = os.environ.get("PIP_INDEX_URL", "https://pypi.tuna.tsinghua.edu.cn/simple")
        self._run_cmd(
            [str(py), "-m", "pip", "install", "--disable-pip-version-check",
             "--progress-bar", "on", "-i", mirror, "pyiqa"],
            job, weight=17, base=38,
        )
        self.checkpoint(job, 55, "依赖安装完成")
        return py

    def checkpoint(self, job: InstallJob, pct: int, detail: str) -> None:
        self._set(job, pct=pct, detail=detail)

    def _run_cmd(self, cmd: list[str], job: InstallJob, weight: int, base: int = 0) -> None:
        """运行子进程；优先解析 pip/tqdm 百分比，否则按输出行数粗略推进。"""
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            env=_child_env(self.models_dir),
            creationflags=_no_window_flags(),
        )
        self._proc = proc
        try:
            assert proc.stdout is not None
            lines = 0
            for line in proc.stdout:
                lines += 1
                self._check(job)
                tail = line.rstrip()[-160:]
                explicit = _parse_download_pct(line)
                if explicit is not None:
                    frac = explicit / 100.0
                else:
                    frac = min(0.95, lines / 120.0)
                self._set(job, pct=min(base + weight - 1, base + int(weight * frac)), detail=tail)
            proc.wait()
            self._check(job)
            if proc.returncode != 0 and not job.cancel.is_set():
                raise RuntimeError(f"命令失败 (exit {proc.returncode}): {' '.join(cmd[:4])} …")
        finally:
            self._proc = None

    def _download_weight(self, py: Path, spec: ModelSpec, job: InstallJob) -> None:
        """用 pyiqa 自身触发权重下载，解析 tqdm 百分比得到真实进度。"""
        self._set(job, stage=f"下载 {spec.name} 权重", pct=56,
                  detail=f"约 {spec.size_mb}MB，首次下载后永久缓存")
        code = (
            "import os,sys;"
            "os.environ.setdefault('HF_ENDPOINT','https://hf-mirror.com');"
            "import pyiqa;"
            "m=pyiqa.create_metric(sys.argv[1],device='cpu');"
            "print('WEIGHT_OK')"
        )
        proc = subprocess.Popen(
            [str(py), "-c", code, spec.metric],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            env=_child_env(self.models_dir, {"PYTHONUNBUFFERED": "1"}),
            creationflags=_no_window_flags(),
        )
        self._proc = proc
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                self._check(job)
                pct = _parse_download_pct(line)
                if pct is not None:
                    self._set(job, pct=56 + int(self._WEIGHT_SPAN * pct / 100.0),
                              detail=line.rstrip()[-160:])
                elif "WEIGHT_OK" in line:
                    self._set(job, pct=96, detail="权重下载完成")
            proc.wait()
            self._check(job)
            if proc.returncode != 0 and not job.cancel.is_set():
                raise RuntimeError("权重下载失败（网络或镜像不可用）")
        finally:
            self._proc = None

    def _verify(self, py: Path, spec: ModelSpec) -> bool:
        code = (
            "import os,sys,numpy as np;"
            "os.environ.setdefault('HF_ENDPOINT','https://hf-mirror.com');"
            "import pyiqa,torch;"
            "m=pyiqa.create_metric(sys.argv[1],device='cpu');m.eval();"
            "x=torch.rand(1,3,64,64);"
            "with torch.no_grad(): float(m(x));"
            "print('VERIFY_OK')"
        )
        try:
            out = subprocess.run(
                [str(py), "-c", code, spec.metric],
                capture_output=True, text=True, timeout=180, check=False,
                env=_child_env(self.models_dir, {"PYTHONUNBUFFERED": "1"}),
                creationflags=_no_window_flags(),
            )
            return "VERIFY_OK" in out.stdout
        except Exception:
            return False


class _Cancelled(Exception):
    pass


#: tqdm 形如 "45%|████▌     | 47.4M/104M ..."
_PCT_RE = re.compile(r"(\d{1,3})\s*%")


def _parse_download_pct(line: str) -> int | None:
    m = _PCT_RE.search(line)
    if not m:
        return None
    v = int(m.group(1))
    return v if 0 <= v <= 100 else None


# ---------------------------------------------------------------------------
# 常驻推理 worker
# ---------------------------------------------------------------------------
_WORKER_CODE = r'''
import json, os, sys
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# 限制 torch 线程数：默认会占满所有核心，导致用户整机卡死。
# 推理是单张串行的，2~4 线程足够，多了只会互相抢 CPU。
try:
    _threads = max(1, min(4, (os.cpu_count() or 2) // 2))
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_v, str(_threads))
except Exception:
    pass

from PIL import Image
import numpy as np
import pyiqa, torch

try:
    torch.set_num_threads(_threads)
except Exception:
    pass

# 推理输入边长上限：MUSIQ/CLIP-IQA 这类模型内部会自己缩放到固定尺寸，
# 直接喂 4000x6000 的原图只会浪费大量算力（单张几十秒，且吃满 CPU）。
# 先缩到 1024 再推理，结果几乎不变，速度提升一个数量级。
_MAX_EDGE = 1024

_cache = {}
device = torch.device("cpu")

# **stdout 必须是干净的 JSON 通道**。
# pyiqa 加载权重时会往 stdout 打 "Loading pretrained model MUSIQ from ..."，
# 这行会混进协议流，主进程 json.loads 直接失败（实测报
# "Expecting value: line 1 column 1"），外部 IQA 于是完全不可用。
# 解决办法：把 stdout 重定向到 stderr，让所有第三方库的 print 都走 stderr，
# 只有我们自己写的 JSON 走真正的 stdout。
_protocol_out = sys.stdout
sys.stdout = sys.stderr

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        metric = req["metric"]
        with Image.open(req["path"]) as im:
            work = im.convert("RGB")
            # 先缩到长边 <= _MAX_EDGE，再转数组，避免一次性载入超大像素数组
            work.thumbnail((_MAX_EDGE, _MAX_EDGE), Image.Resampling.LANCZOS)
            rgb = np.asarray(work, dtype=np.uint8)
        if metric not in _cache:
            m = pyiqa.create_metric(metric, device=device)
            m.eval()
            _cache[metric] = m
        t = torch.as_tensor(rgb, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
        with torch.no_grad():
            raw = float(_cache[metric](t).item())
        scale = 100.0 if metric == "musiq" else 1.0
        _protocol_out.write(json.dumps({"ok": True, "score": max(0.0, min(1.0, raw / scale))}) + "\n")
    except Exception as exc:
        _protocol_out.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}) + "\n")
    _protocol_out.flush()
'''


class IqaWorker:
    """常驻子进程，避免在每张照片上重复加载 torch / 权重。

    **必须有超时**：worker 首次启动要加载 torch + 权重（十几秒），
    若进程卡死或输出不回来，``readline()`` 会无限期阻塞 —— 主进程就此
    卡住，界面表现为「点了没反应、服务无响应」。所以这里用
    ``readline`` + 线程超时来兜底，超时即杀掉 worker 并降级返回 None。
    """

    #: 单次推理超时（秒）。worker 冷启动要加载 torch+权重，给足余量。
    CALL_TIMEOUT = 180.0

    def __init__(self, py: Path, models_dir: Path | None = None) -> None:
        self.py = py
        # 从 runtime/Scripts/python.exe 反推 models 目录，用于注入 bootstrap
        self.models_dir = models_dir or py.parent.parent.parent
        self.proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        #: worker 连续失败次数；超过阈值后不再重启（避免每张图都重试、
        #: 每次都要等几十秒加载 torch，把整个评分流程拖垮）。
        self._failures = 0
        self._disabled = False

    def _ensure(self) -> subprocess.Popen[str]:
        if self.proc is None or self.proc.poll() is not None:
            self.proc = subprocess.Popen(
                [str(self.py), "-c", _WORKER_CODE],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                bufsize=1,
                env=_child_env(self.models_dir, {"PYTHONUNBUFFERED": "1"}),
                creationflags=_no_window_flags(),
            )
        return self.proc

    def _read_line(self, proc: subprocess.Popen[str]) -> str:
        """带超时地读一行 JSON 输出（超时抛 TimeoutError）。

        **容忍噪声行**：第三方库（pyiqa/torch）偶尔会往 stdout 打日志，
        混进协议流。这里跳过所有不能解析成 JSON 的行，直到读到真正的
        响应为止 —— 不能因为一行噪声就让整个本地画质评估失效。
        """
        box: list[str] = []
        err: list[BaseException] = []

        def _read() -> None:
            try:
                assert proc.stdout is not None
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        box.append("")
                        return
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        json.loads(stripped)
                    except ValueError:
                        # 噪声行（库打印的日志），跳过继续读
                        continue
                    box.append(stripped)
                    return
            except BaseException as exc:  # noqa: BLE001 - 转发给主线程
                err.append(exc)

        t = threading.Thread(target=_read, daemon=True)
        t.start()
        t.join(self.CALL_TIMEOUT)
        if t.is_alive():
            raise TimeoutError(f"worker 推理超时（>{self.CALL_TIMEOUT:.0f}s）")
        if err:
            raise err[0]
        return box[0] if box else ""

    def score(self, metric: str, path: str | Path) -> float | None:
        """传入图片文件路径，由 worker 读取；返回 0~1，失败返回 None。"""
        with self._lock:
            if self._disabled:
                return None
            try:
                proc = self._ensure()
                assert proc.stdin and proc.stdout
                payload = json.dumps({"metric": metric, "path": str(path)})
                proc.stdin.write(payload + "\n")
                proc.stdin.flush()
                line = self._read_line(proc)
                if not line:
                    raise RuntimeError("worker 未返回数据")
                resp = json.loads(line)
                if not resp.get("ok"):
                    log.warning("worker 推理失败：%s", resp.get("error"))
                    self._failures += 1
                    return None
                self._failures = 0
                return float(resp["score"])
            except Exception as exc:
                self._failures += 1
                log.warning("外部 IQA worker 异常（累计失败 %d 次）：%s", self._failures, exc)
                self.close()
                # 连续失败 3 次说明运行时本身有问题（如 torch 装坏了），
                # 再重试只会让每张照片都白等几十秒，直接停用并降级。
                if self._failures >= 3:
                    self._disabled = True
                    log.warning("外部 IQA 运行时连续失败，已停用（后续评分不再调用本地模型）")
                return None

    def close(self) -> None:
        with self._lock:
            if self.proc is not None:
                try:
                    if self.proc.stdin:
                        self.proc.stdin.close()
                    self.proc.terminate()
                except Exception:
                    pass
                self.proc = None


#: 模块级 worker 单例（按 python 路径复用）
_WORKERS: dict[str, IqaWorker] = {}
_WORKERS_LOCK = threading.Lock()


def get_worker(py: Path) -> IqaWorker:
    key = str(py)
    with _WORKERS_LOCK:
        w = _WORKERS.get(key)
        if w is None:
            w = IqaWorker(py)
            _WORKERS[key] = w
        return w


def close_all_workers() -> None:
    with _WORKERS_LOCK:
        for w in _WORKERS.values():
            w.close()
        _WORKERS.clear()
