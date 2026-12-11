# -*- mode: python ; coding: utf-8 -*-
"""PhotoCurator 桌面版打包配置（PyInstaller onedir，Windows / macOS 通用）。

设计要点：
- 排除 torch / open_clip / pyiqa / rembg：这些是可选模型层，
  代码里都是函数内惰性 import，未安装时自动降级为启发式算子，不影响主流程。
  打包进去会让体积从约 300MB 涨到 2GB+，所以只在源码环境提供。
- 例外 1：YuNet 人脸检测模型（228KB ONNX）随包分发，零依赖生效——
  人像构图 + 闭眼检测这两个 P0 改进在桌面版也能用。
- 例外 2：CLIP 以 **ONNX** 形态随包分发（int8 视觉编码器 91MB + 预计算文本库 48KB
  + onnxruntime），不需要 torch / 分词器 / 联网。真实图库实测：纯启发式
  cos 召回 86.4%、日常误判 cos 15.9%；有 CLIP 时 92.6% / 11.0%。
  模型与文本库由 ``tools/export_clip_onnx.py`` 生成，缺失时打包版自动退回启发式。
  fp32 基准模型（335MB）只用于导出校验，**不进安装包**。
- U²-Net / pyiqa 在设置里如实显示「打包版未含」，用户勾选后自动降级不报错。
- 前端 web/dist 作为数据文件打进去，桌面壳直接从包内读取。
- onedir 而非 onefile：启动快、无解压临时目录、便于用户替换配置文件。
- Windows 产出 dist/PhotoCurator/；macOS 追加 BUNDLE，产出 dist/PhotoCurator.app。
"""

import sys
import sysconfig
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

block_cipher = None
IS_MAC = sys.platform == "darwin"

# pillow-heif 的原生库在 Windows 上是散落在 site-packages 根目录的 DLL，
# PyInstaller 没有对应 hook，必须显式收集，否则打包版打开 HEIC 会加载失败。
# macOS / Linux 交给 collect_dynamic_libs 处理 .dylib / .so。
if IS_MAC:
    try:
        _heif_binaries = collect_dynamic_libs("pillow_heif")
    except Exception:
        _heif_binaries = []
    _heif_binaries += collect_data_files("pillow_heif")
else:
    _site_packages = Path(sysconfig.get_paths()["purelib"])
    _heif_binaries = [
        (str(p), ".")
        for pattern in ("libheif*.dll", "libde265*.dll", "libx265*.dll", "_pillow_heif*.pyd")
        for p in sorted(_site_packages.glob(pattern))
    ]

# 前端构建产物
datas = collect_data_files('photocurator')
# collect_data_files 会把 assets 下的模型一并收进来；CLIP 的 fp32 基准模型
# （335 MB）只用于导出/校验，绝不进安装包，这里剔除。
datas = [
    (src, dst) for src, dst in datas
    if not str(src).replace('\\', '/').endswith('clip_vitb32_visual.onnx')
]
datas += [
    ('web/dist', 'web/dist'),
    # OpenCV Zoo YuNet 人脸检测模型：阻止花瓣/晚霞被当成肤色误判成人像
    ('photocurator/assets/face_detection_yunet_2023mar.onnx', 'photocurator/assets'),
    # PP-HumanSeg 人体分割（6 MB）：背身/蒙面 cos 的「有没有人」硬证据
    ('photocurator/assets/human_segmentation_pphumanseg_2023mar.onnx', 'photocurator/assets'),
]
# CLIP ONNX（桌面版分类精度的关键，+约 95 MB）：int8 视觉编码器 + 预计算文本库。
# 由 tools/export_clip_onnx.py 生成；缺失时跳过，打包版自动退回纯启发式。
for _name in ('clip_vitb32_visual_int8.onnx', 'clip_text_bank.npz'):
    if Path('photocurator/assets').joinpath(_name).exists():
        datas.append((f'photocurator/assets/{_name}', 'photocurator/assets'))

# 动态导入的隐藏模块（uvicorn / pydantic / pywebview 的插件式导入）
hiddenimports = [
    'uvicorn.logging',
    'uvicorn.loops',
    'uvicorn.loops.auto',
    'uvicorn.protocols',
    'uvicorn.protocols.http',
    'uvicorn.protocols.http.auto',
    'uvicorn.protocols.websockets',
    'uvicorn.protocols.websockets.auto',
    'uvicorn.lifespan',
    'uvicorn.lifespan.on',
    'pydantic',
    # RAW / HEIC 解码（含原生库，PyInstaller 需要显式收集）
    'rawpy',
    'imageio',
    'pillow_heif',
    '_pillow_heif',
    'pillow_heif.HeifImagePlugin',
]

# pywebview 的平台后端是插件式导入，冻结时必须显式给出。
if sys.platform == "win32":
    hiddenimports += ['pythonnet', 'clr_loader', 'webview.platforms.winforms']
elif IS_MAC:
    hiddenimports += ['webview.platforms.cocoa']

# CLIP ONNX 后端需要 onnxruntime（分类器里是函数内惰性 import，PyInstaller 扫不到）。
# 构建环境没装就跳过 —— 打包版会自动降级为纯启发式，不报错。
import importlib.util as _ilu

if _ilu.find_spec('onnxruntime') is not None:
    hiddenimports += ['onnxruntime']

excludes = [
    'torch', 'torchvision', 'open_clip', 'open_clip_torch',
    'pyiqa', 'rembg', 'tensorrt',
    'matplotlib', 'scipy', 'sklearn', 'pandas', 'jupyter', 'IPython',
    'pytest', 'mypy', 'ruff',
]
if _ilu.find_spec('onnxruntime') is None:
    excludes.append('onnxruntime')

a = Analysis(
    ['launcher.py'],
    pathex=['.'],
    binaries=_heif_binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

# macOS 用 .icns；CI 会先用 sips 从 PNG 生成。找不到图标时退化为无图标，不阻断构建。
_icon = None
if IS_MAC:
    if Path('assets/app_icon.icns').exists():
        _icon = 'assets/app_icon.icns'
elif Path('assets/app_icon.ico').exists():
    _icon = 'assets/app_icon.ico'

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='PhotoCurator',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=_icon,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='PhotoCurator',
)

# macOS 的 .app 外壳；Windows 上不执行，避免未定义的 BUNDLE 符号。
if IS_MAC:
    app = BUNDLE(
        coll,
        name='PhotoCurator.app',
        icon=_icon,
        bundle_identifier='com.photocurator.desktop',
    )
