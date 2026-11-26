# PhotoCurator — 照片评分筛选软件

Windows 桌面端照片评分与筛选工具：本地算法全量打分 → 按照片类别套用评分权重 → 可选大模型生成点评与后期建议 → 按阈值把入选照片复制/移动到 `like/` 目录。

当前仓库处于 **方案阶段**，仅包含工程规范与技术文档，尚未写入应用代码。

## 文档

- [`docs/技术方案与开发计划.md`](docs/技术方案与开发计划.md) — 技术可行性分析、GitHub 参考项目实证评估、优化建议、分阶段开发计划

## 技术栈（拟定）

| 层 | 选型 |
|---|---|
| 运行时 | Python 3.11（锁定，不用 3.13） |
| GUI | FastAPI + React + pywebview(WebView2) |
| 本地算法 | OpenCV / NumPy / Pillow / rawpy / imagehash |
| 本地模型 | pyiqa (IQA-PyTorch) + CLIP ViT-B/32 ONNX |
| 推理后端 | onnxruntime-directml（可选 GPU）+ PyTorch CPU 回退 |
| 大模型 | MiniMax M3（OpenAI 兼容接口，可配置任意厂商） |
| 存储 | SQLite（评分缓存 / 断点续跑）+ XMP sidecar |
| 打包 | PyInstaller onedir，模型首次启动按需下载 |

## 本地 git 仓库

已初始化，见 `git log`。提交规范与忽略规则见方案文档第 4.3 节。

## 状态

- [x] 技术可行性分析
- [x] 参考项目调研与评估
- [x] 优化建议与开发计划
- [ ] Phase 0 工程初始化
- [ ] Phase 1 ~ Phase 7 实现

> 本软件为**非破坏式**工具：默认复制而非移动，默认只读取原图，不修改原始文件。
