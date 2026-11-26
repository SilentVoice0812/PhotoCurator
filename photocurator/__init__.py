"""PhotoCurator —— Windows 桌面端照片评分 / 分类 / 点评 / 筛选导出工具。

分层结构（对应技术方案 L0~L5）::

    L0 文件层   photocurator.pipeline.scanner
    L1 确定性算法 photocurator.scoring.deterministic
    L2 本地模型  photocurator.scoring.models / classifier
    L3 融合层   photocurator.scoring.fusion / templates
    L4 大模型层  photocurator.llm.*
    L5 交付层   photocurator.server.api / pipeline.exporter
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
