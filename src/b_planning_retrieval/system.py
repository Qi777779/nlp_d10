"""
b_system.py —— 把 plan → retrieve → generate 串成一条，产出 A 认得的 Run 对象。

它在流水线的位置：整个系统的总装。
A 的 Pipeline 是「一次检索 + 一次生成」，这个类是「拆问题 + 多路检索 + 一次生成」。

两条硬规矩（不守就会有奇怪的报错）：
  1. Run.hits 必须是**生成器真正看到的那几条**，display_id 和生成时用的编号必须对齐。
  2. hits 里 passage.id 不能重复、display_id 不能重复，否则 Run 的校验直接抛错。
"""
from __future__ import annotations

import time
from typing import Any

from nlp_final.interfaces import Generator, Retriever
from nlp_final.io import digest
from nlp_final.models import Hit, JsonObject, Run


class AgenticRAGSystem:
    """planner 开关 × retriever 策略，四个组共用这一个类。"""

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
        # 团队协议要求：config_hash 必须是**完整公开配置**的哈希，
        # 且要和 write_system_run 声明的配置一致，否则它会直接抛错拒绝写入。
        self.config_hash = digest(self.config)

    async def run(self, question_id: str, question: str) -> Run:
        started = time.perf_counter()
        timings: dict[str, float] = {}
        trace: JsonObject = {"stage_latency_ms": timings}
        hits: list[Hit] = []
        stage = "plan"
        stage_started = started

        try:
            # ---------- ① 拆问题 ----------
            subquestions = await self.planner.plan(question)
            timings[stage] = (time.perf_counter() - stage_started) * 1000
            trace["plan"] = {
                "enabled": getattr(self.planner, "enabled", False),
                "subquestions": subquestions,
            }

            # ---------- ② 每个子问题各检索一次 ----------
            stage, stage_started = "retrieval", time.perf_counter()
            boards: list[list[Hit]] = []
            for sub in subquestions:
                got = self.retriever.retrieve(sub, self.fuse_k if len(subquestions) > 1 else self.top_k)
                boards.append(got)
            hits = self.merge_boards(boards)
            timings[stage] = (time.perf_counter() - stage_started) * 1000
            trace["retrieval"] = {
                "boards": [len(b) for b in boards],
                "merged": len(hits),
            }

            # ---------- ③ 生成 ----------
            stage, stage_started = "generation", time.perf_counter()
            answer, trace["generation_usage"] = await self.generator.generate(question, list(hits))
            timings[stage] = (time.perf_counter() - stage_started) * 1000
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Final answer must be a nonempty string")
        except Exception as exc:
            # 出错也要产出一个 Run，A 的评测器把空答案记作 system failure，不会静默丢题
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

    # ---------- 多张榜单合成一张 ----------
    def merge_boards(self, boards: list[list[Hit]]) -> list[Hit]:
        """1 张榜单且要块级选取时，原样返回 —— 这样 B0 与 A0 逐题一致。

        多张榜单时用 RRF 合成：每个块的总分 = Σ 1/(k_rrf + 它在各榜单里的名次)。
        只在某一张榜单出现的块不会因此吃亏（另一张榜不给它负分），
        这正好符合"多个子问题各自找证据"的语义。
        """
        if len(boards) == 1 and self.select == "chunks":
            return [Hit(i, hit.passage, hit.score) for i, hit in enumerate(boards[0][: self.top_k], 1)]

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
                key = passage.id.rsplit("-c", 1)[0]      # doc-226-c896 -> doc-226
                if key in seen_docs:
                    continue
                seen_docs.add(key)
            chosen.append(Hit(len(chosen) + 1, passage, score))
            if len(chosen) == self.top_k:
                break
        return chosen
