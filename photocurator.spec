# -*- mode: python ; coding: utf-8 -*-
"""PhotoCurator Windows 打包配置（PyInstaller onedir）。

设计要点：
- 排除 torch / open_clip / pyiqa / onnxruntime：这些是可选模型层，代码里都是
  函数内惰性 import，未安装时自动降级为启发式算子，不影响主流程。
- 前端 web/dist 作为数据文件打进去，桌面壳直接从包内读取。
- onedir 而非 onefile：启动快、无解压临时目录、便于用户替换配置文件。
"""

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None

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
]

excludes = [
    'torch', 'torchvision', 'open_clip', 'open_clip_torch',
    'pyiqa', 'onnxruntime', 'tensorrt',
    'matplotlib', 'scipy', 'sklearn', 'pandas', 'jupyter', 'IPython',
    'pytest', 'mypy', 'ruff',
]

a = Analysis(
    ['launcher.py'],
    pathex=['.'],
    binaries=[],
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
    icon=None,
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
