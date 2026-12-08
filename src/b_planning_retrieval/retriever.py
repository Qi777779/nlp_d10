"""
retriever.py - combine dense retrieval and BM25 into a single retriever.

Two independent switches, so each can be ablated on its own:

  mode   = "dense"  / "bm25"  / "hybrid"     which routes to use
  select = "chunks" / "docs"                 how the final top_k are chosen

Why select matters (measured, not guessed):
  The corpus splits each article into many 256-token chunks, while the metric is document-level.
  Taking the top-6 chunks covers only 2.9 distinct articles on average - one article takes several slots.
  After switching to "collect 6 distinct articles", on dev 180:
      dense  48.7% -> 67.2%
      bm25   62.8% -> 77.3%
      hybrid 59.1% -> 79.4%

The interface must match A's Retriever Protocol:
    retrieve(question, top_k) -> list[Hit]
so mode / select can only live in the constructor, never in the method signature.
"""
from __future__ import annotations

from nlp_final.models import Hit

from .bm25 import BM25


def doc_key(passage) -> str:
    """Chunk ids look like doc-226-c896; the first two parts are the article id shared by its chunks."""
    return passage.id.rsplit("-c", 1)[0]


class HybridRetriever:
    def __init__(
        self,
        dense,                   # A's BGERetriever (index already loaded)
        mode: str = "hybrid",    # dense / bm25 / hybrid
        select: str = "chunks",  # chunks / docs
        fuse_k: int = 20,        # candidates taken from each route before fusion
        k_rrf: int = 10,         # RRF smoothing constant (10 beat the default 60 on dev)
        bm25_weight: float = 3.0,  # BM25 weight relative to dense (3 was best on dev)
    ) -> None:
        if mode not in ("dense", "bm25", "hybrid"):
            raise ValueError(f"mode must be dense/bm25/hybrid, got {mode!r}")
        if select not in ("chunks", "docs"):
            raise ValueError(f"select must be chunks/docs, got {select!r}")
        self.dense = dense
        self.passages = dense.passages      # reuse A's exact chunks; never re-split
        self.mode = mode
        self.select = select
        self.fuse_k = fuse_k
        self.k_rrf = k_rrf
        self.bm25_weight = bm25_weight
        self.bm25 = BM25(self.passages) if mode in ("bm25", "hybrid") else None

    # ---------- single public entry point (A's Pipeline calls only this) ----------
    def retrieve(self, question: str, top_k: int) -> list[Hit]:
        # Document-level selection needs spare candidates, or 6 chunks cannot fill 6 articles
        depth = max(self.fuse_k, top_k) if self.select == "docs" else top_k

        if self.mode == "dense":
            hits = self.dense.retrieve(question, depth)
        elif self.mode == "bm25":
            hits = self.bm25_hits(question, depth)
        else:
            hits = self.hybrid_hits(question, depth)

        return self.select_hits(hits, top_k)

    # ---------- single route ----------
    def bm25_hits(self, question: str, depth: int) -> list[Hit]:
        return [
            Hit(rank, passage, score)
            for rank, (score, passage) in enumerate(self.bm25.search(question, depth), start=1)
        ]

    # ---------- RRF fusion ----------
    def hybrid_hits(self, question: str, depth: int) -> list[Hit]:
        """Each chunk scores as the sum of weight / (k + rank) over the boards it appears in.

        Why not add the vector score and the BM25 score directly:
          Vector scores cluster in 0.62-0.64 while BM25 scores sit around 17-24; the scales are
          incomparable, so adding them is meaningless. Rank is the only common currency - hence RRF.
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

    # ---------- selection strategy ----------
    def select_hits(self, hits: list[Hit], top_k: int) -> list[Hit]:
        chosen: list[Hit] = []
        if self.select == "chunks":
            chosen = hits[:top_k]
        else:                                   # docs: at most one chunk per article
            seen: set[str] = set()
            for hit in hits:
                key = doc_key(hit.passage)
                if key in seen:
                    continue
                seen.add(key)
                chosen.append(hit)
                if len(chosen) == top_k:
                    break
            # Edge case: fewer distinct articles than top_k; top up with the remaining chunks
            if len(chosen) < top_k:
                rest = [h for h in hits if h not in chosen]
                chosen += rest[: top_k - len(chosen)]

        # Pipeline renumbers display_id later; contiguous ids here simplify standalone debugging
        return [Hit(i, hit.passage, hit.score) for i, hit in enumerate(chosen, start=1)]
