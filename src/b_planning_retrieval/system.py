"""
b_system.py - wire plan -> retrieve -> generate and emit a Run that A understands.

Where it sits in the pipeline: the assembly of the whole system.
A's Pipeline is "one retrieval + one generation"; this class is "split + multi-route retrieval + one generation".

Two hard rules (violating them yields strange errors):
  1. Run.hits must be exactly what the generator saw, with matching display_id numbering.
  2. passage.id and display_id must be unique inside hits, or Run validation raises.
"""

from __future__ import annotations

import time
from typing import Any

from nlp_final.interfaces import Generator, Retriever
from nlp_final.io import digest
from nlp_final.models import Hit, JsonObject, Run


class AgenticRAGSystem:
    """Planner switch x retriever strategy; all four groups share this single class."""

    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        planner,
        config: JsonObject,
        top_k: int = 10,
        fuse_k: int = 40,
        k_rrf: int = 10,
        select: str = "docs",
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.planner = planner
        self.config = dict(config)
        self.top_k = top_k
        self.fuse_k = fuse_k
        self.k_rrf = k_rrf
        self.select = select
        # Team protocol: config_hash must hash the complete public config,
        # and match what write_system_run declares, otherwise it refuses to write.
        self.config_hash = digest(self.config)

    async def run(self, question_id: str, question: str) -> Run:
        started = time.perf_counter()
        timings: dict[str, float] = {}
        trace: JsonObject = {"stage_latency_ms": timings}
        hits: list[Hit] = []
        stage = "plan"
        stage_started = started

        try:
            # ---------- 1. split the question ----------
            subquestions = await self.planner.plan(question)
            timings[stage] = (time.perf_counter() - stage_started) * 1000
            trace["plan"] = {
                "enabled": getattr(self.planner, "enabled", False),
                "subquestions": subquestions,
            }

            # ---------- 2. retrieve once per sub-question ----------
            stage, stage_started = "retrieval", time.perf_counter()
            boards: list[list[Hit]] = []
            for sub in subquestions:
                got = self.retriever.retrieve(
                    sub, self.fuse_k if len(subquestions) > 1 else self.top_k
                )
                boards.append(got)
            hits = self.merge_boards(boards)
            timings[stage] = (time.perf_counter() - stage_started) * 1000
            trace["retrieval"] = {
                "boards": [len(b) for b in boards],
                "merged": len(hits),
            }

            # ---------- 3. generate ----------
            stage, stage_started = "generation", time.perf_counter()
            answer, trace["generation_usage"] = await self.generator.generate(question, list(hits))
            timings[stage] = (time.perf_counter() - stage_started) * 1000
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Final answer must be a nonempty string")
        except Exception as exc:
            # Still emit a Run on failure: A's evaluator records an empty answer as a system failure
            answer = ""
            timings[stage] = (time.perf_counter() - stage_started) * 1000
            trace["system_error"] = {
                "stage": stage,
                "type": type(exc).__name__,
                "message": str(exc),
                "diagnostics": getattr(exc, "diagnostics", {}),
            }

        return Run(
            question_id,
            question,
            answer,
            hits,
            (time.perf_counter() - started) * 1000,
            self.config_hash,
            trace,
        )

    # ---------- merge several boards into one ----------
    def merge_boards(self, boards: list[list[Hit]]) -> list[Hit]:
        """With one board and chunk-level selection, return it unchanged - this keeps B0 identical to A0.

        With several boards, fuse by RRF: total = sum of 1/(k_rrf + rank) across boards.
        A chunk present on only one board is not penalised (the other board adds nothing),
        which matches "each sub-question looks for its own evidence".
        """
        if len(boards) == 1 and self.select == "chunks":
            return [
                Hit(i, hit.passage, hit.score) for i, hit in enumerate(boards[0][: self.top_k], 1)
            ]

        scores: dict[str, float] = {}
        keep: dict[str, Any] = {}
        for board in boards:
            for rank, hit in enumerate(board, start=1):
                pid = hit.passage.id
                scores[pid] = scores.get(pid, 0.0) + 1.0 / (self.k_rrf + rank)
                keep.setdefault(pid, hit.passage)

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        chosen: list[Hit] = []
        seen_docs: set[str] = set()
        for pid, score in ranked:
            passage = keep[pid]
            if self.select == "docs":
                key = passage.id.rsplit("-c", 1)[0]  # doc-226-c896 -> doc-226
                if key in seen_docs:
                    continue
                seen_docs.add(key)
            chosen.append(Hit(len(chosen) + 1, passage, score))
            if len(chosen) == self.top_k:
                break
        return chosen
