# -*- mode: python ; coding: utf-8 -*-
"""PhotoCurator Windows 打包配置（PyInstaller onedir）。

设计要点：
- 排除 torch / open_clip / pyiqa / onnxruntime / rembg：这些是可选模型层，
  代码里都是函数内惰性 import，未安装时自动降级为启发式算子，不影响主流程。
  打包进去会让体积从约 300MB 涨到 2GB+，所以只在源码环境提供。
- 例外：YuNet 人脸检测模型（228KB ONNX）随包分发，零依赖生效——
  人像构图 + 闭眼检测这两个 P0 改进在桌面版也能用。
- U²-Net / pyiqa 在设置里如实显示「打包版未含」，用户勾选后自动降级不报错。
- 前端 web/dist 作为数据文件打进去，桌面壳直接从包内读取。
- onedir 而非 onefile：启动快、无解压临时目录、便于用户替换配置文件。
"""

import sysconfig
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None

# pillow-heif 的原生 DLL 直接放在 site-packages 根目录（带哈希后缀），
# PyInstaller 没有对应 hook，必须显式收集，否则打包版打开 HEIC 会加载失败。
_site_packages = Path(sysconfig.get_paths()["purelib"])
_heif_binaries = [
    (str(p), ".")
    for pattern in ("libheif*.dll", "libde265*.dll", "libx265*.dll", "_pillow_heif*.pyd")
    for p in sorted(_site_packages.glob(pattern))
]

# 前端构建产物
datas = collect_data_files('photocurator')
datas += [
    ('web/dist', 'web/dist'),
    # OpenCV Zoo YuNet 人脸检测模型：阻止花瓣/晚霞被当成肤色误判成人像
    ('photocurator/assets/*.onnx', 'photocurator/assets'),
]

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
    'pythonnet',
    'clr_loader',
    'webview.platforms.winforms',
    # RAW / HEIC 解码（含原生 DLL，PyInstaller 需要显式收集）
    'rawpy',
    'imageio',
    'pillow_heif',
    '_pillow_heif',
    'pillow_heif.HeifImagePlugin',
]

excludes = [
    'torch', 'torchvision', 'open_clip', 'open_clip_torch',
    'pyiqa', 'onnxruntime', 'rembg', 'tensorrt',
    'matplotlib', 'scipy', 'sklearn', 'pandas', 'jupyter', 'IPython',
    'pytest', 'mypy', 'ruff',
]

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
    icon='assets/app_icon.ico',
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
