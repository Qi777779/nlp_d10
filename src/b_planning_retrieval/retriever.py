"""
retriever.py —— 把「向量检索」和「BM25」合成一个检索器。

两个开关，互相独立，可以单独做消融：

  mode   = "dense"  / "bm25"  / "hybrid"     用哪几路
  select = "chunks" / "docs"                 最后怎么挑那 top_k 条

select 为什么重要（这是实测发现，不是拍脑袋）：
  语料把每篇文章切成很多 256-token 的块，而评测指标是**文档级**的。
  直接取 top-6 个块，实测只覆盖 2.9 篇不同文档——同一篇文章占掉好几个名额。
  改成「凑够 6 篇不同文档」后，dev 180 题上：
      dense  48.7% -> 67.2%
      bm25   62.8% -> 77.3%
      hybrid 59.1% -> 79.4%

接口必须长成 A 的 Retriever Protocol 的样子：
    retrieve(question, top_k) -> list[Hit]
所以 mode / select 只能放构造函数，不能加进方法签名。
"""
from __future__ import annotations

from nlp_final.models import Hit

from .bm25 import BM25


def doc_key(passage) -> str:
    """块 id 形如 doc-226-c896，前两段是文章编号；同一篇的所有块共用一个 key。"""
    return passage.id.rsplit("-c", 1)[0]


class HybridRetriever:
    def __init__(
        self,
        dense,                   # A 的 BGERetriever（已加载索引）
        mode: str = "hybrid",    # dense / bm25 / hybrid
        select: str = "chunks",  # chunks / docs
        fuse_k: int = 20,        # 融合时每一路先取多少个候选
        k_rrf: int = 10,         # RRF 平滑常数（dev 上试出来 10 比默认 60 好）
        bm25_weight: float = 3.0,  # bm25 相对 dense 的权重（dev 上试出来 3 最好）
    ) -> None:
        if mode not in ("dense", "bm25", "hybrid"):
            raise ValueError(f"mode 只能是 dense/bm25/hybrid，收到 {mode!r}")
        if select not in ("chunks", "docs"):
            raise ValueError(f"select 只能是 chunks/docs，收到 {select!r}")
        self.dense = dense
        self.passages = dense.passages      # ★ 复用 A 的同一批块，绝不重新切
        self.mode = mode
        self.select = select
        self.fuse_k = fuse_k
        self.k_rrf = k_rrf
        self.bm25_weight = bm25_weight
        self.bm25 = BM25(self.passages) if mode in ("bm25", "hybrid") else None

    # ---------- 对外唯一入口（A 的 Pipeline 只调这个）----------
    def retrieve(self, question: str, top_k: int) -> list[Hit]:
        # 要按文档去重就得有富余的候选，否则 6 个块不够凑 6 篇文档
        depth = max(self.fuse_k, top_k) if self.select == "docs" else top_k

        if self.mode == "dense":
            hits = self.dense.retrieve(question, depth)
        elif self.mode == "bm25":
            hits = self.bm25_hits(question, depth)
        else:
            hits = self.hybrid_hits(question, depth)

        return self.select_hits(hits, top_k)

    # ---------- 单路 ----------
    def bm25_hits(self, question: str, depth: int) -> list[Hit]:
        return [
            Hit(rank, passage, score)
            for rank, (score, passage) in enumerate(self.bm25.search(question, depth), start=1)
        ]

    # ---------- RRF 融合 ----------
    def hybrid_hits(self, question: str, depth: int) -> list[Hit]:
        """每个块的分数 = 各榜单里「权重 / (k + 名次)」之和。

        为什么不直接把向量分数和 BM25 分数相加：
          向量分数挤在 0.62~0.64，BM25 分数在 17~24，量纲完全不同，相加没有意义。
          名次是唯一两边都可比的东西，这正是 RRF 的全部理由。
        """
        boards = [
            (self.dense.retrieve(question, depth), 1.0),
            (self.bm25_hits(question, depth), self.bm25_weight),
        ]
        scores: dict[str, float] = {}
        keep: dict[str, object] = {}
        for hits, weight in boards:
            for rank, hit in enumerate(hits, start=1):
                pid = hit.passage.id
                scores[pid] = scores.get(pid, 0.0) + weight / (self.k_rrf + rank)
                keep.setdefault(pid, hit.passage)

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return [Hit(i, keep[pid], s) for i, (pid, s) in enumerate(ranked, start=1)]

    # ---------- 选取策略 ----------
    def select_hits(self, hits: list[Hit], top_k: int) -> list[Hit]:
        chosen: list[Hit] = []
        if self.select == "chunks":
            chosen = hits[:top_k]
        else:                                   # docs：同一篇文章只进一条
            seen: set[str] = set()
            for hit in hits:
                key = doc_key(hit.passage)
                if key in seen:
                    continue
                seen.add(key)
                chosen.append(hit)
                if len(chosen) == top_k:
                    break
            # 极端情况：候选里的文档数不足 top_k，用剩下的块补齐，保证条数够
            if len(chosen) < top_k:
                rest = [h for h in hits if h not in chosen]
                chosen += rest[: top_k - len(chosen)]

        # display_id 会被 Pipeline 重排，但这里仍给连续正整数，方便单独调试
        return [Hit(i, hit.passage, hit.score) for i, hit in enumerate(chosen, start=1)]
