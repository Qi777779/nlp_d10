"""B 模块：Query Planning + Hybrid Retrieval（D10 Agentic RAG）。

入口：
    from b_planning_retrieval import AgenticRAGSystem, HybridRetriever, Planner

三个组件互相独立，可以单独开关，这是 B0–B3 四组消融的基础：

    HybridRetriever(mode="dense" | "bm25" | "hybrid",
                    select="chunks" | "docs")
    Planner(enabled=True | False)          # 关闭时 plan() 原样返回 [question]
    AgenticRAGSystem(...)                  # 把上面两个和 generator 串起来
"""
from .planner import Planner, clean_subquestions, parse_plan
from .providers import make_client, make_generator, settings
from .retriever import HybridRetriever, doc_key
from .system import AgenticRAGSystem

__all__ = [
    "AgenticRAGSystem",
    "HybridRetriever",
    "Planner",
    "clean_subquestions",
    "doc_key",
    "make_client",
    "make_generator",
    "parse_plan",
    "settings",
]
