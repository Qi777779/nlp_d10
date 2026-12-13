"""B module: query planning and hybrid retrieval (D10 Agentic RAG).

Entry points:
    from b_planning_retrieval import AgenticRAGSystem, HybridRetriever, Planner

The three components are independent and can be toggled separately; the B0-B3 ablation rests on this:

    HybridRetriever(mode="dense" | "bm25" | "hybrid",
                    select="chunks" | "docs")
    Planner(enabled=True | False)          # disabled: plan() returns [question] unchanged
    AgenticRAGSystem(...)                  # wires the two above together with a generator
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
