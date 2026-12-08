"""
bm25.py - hand-written BM25 keyword retrieval.

Where it sits in the pipeline: the sparse half of stage 3, retrieval.
Takes one question, returns text chunks ranked by relevance. No generation, no model calls, no cost.

Why hand-write it instead of installing rank_bm25:
  A BM25 score is a product of three factors; knowing them is what shows why it cannot be
  added directly to a vector score (hence RRF over ranks later, not a weighted sum of scores).
"""
from __future__ import annotations

import math
import re
from collections import Counter

# Keep only ASCII letters and digits; everything else acts as a separator.
# e.g. "GPTQ's 4-bit" -> ['gptq', 's', '4', 'bit']
TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Split English on spaces/punctuation and lowercase. Invalid for Chinese; this corpus is English."""
    return TOKEN.findall(text.lower())


def doc_text(passage) -> str:
    """What text actually goes into the index.

    The body alone is not enough: outlet names (The Verge / TechCrunch) and titles live in
    A's Passage.title / metadata.source, not in the body.
    Indexing only the body leaves "The Verge" at tf=0 in every chunk - free score discarded.
    A's visible_text() already joins "Title + Metadata(source, published_at) + body".
    """
    return passage.visible_text() if hasattr(passage, "visible_text") else passage.text


class BM25:
    def __init__(self, passages: list, k1: float = 1.5, b: float = 0.75) -> None:
        self.passages = passages
        self.k1 = k1          # tf saturation: a larger tf cannot grow the score without bound
        self.b = b            # length normalisation: 0 = ignore length, 1 = full penalty
        self.docs = [tokenize(doc_text(p)) for p in passages]
        self.tf = [Counter(doc) for doc in self.docs]        # term occurrences per document
        self.N = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / self.N

        self.df: Counter = Counter()                         # documents containing each term
        for doc in self.docs:
            self.df.update(set(doc))                         # set() counts a document once

    def idf(self, term: str) -> float:
        """Inverse document frequency: rarer terms weigh more (GPTQ high, "the" near zero)."""
        df = self.df.get(term, 0)
        return math.log(1 + (self.N - df + 0.5) / (df + 0.5))

    def score_terms(self, terms: list[str], i: int) -> float:
        """Score document i: for each query term, idf x saturated tf x length penalty."""
        score = 0.0
        dl = len(self.docs[i])
        for term in terms:
            tf = self.tf[i].get(term, 0)
            if tf == 0:
                continue
            saturation = tf * (self.k1 + 1) / (
                tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            )
            score += self.idf(term) * saturation
        return score

    def search(self, query: str, top_k: int) -> list[tuple[float, object]]:
        """Return [(score, passage), ...] sorted by score, truncated to top_k."""
        terms = tokenize(query)                 # tokenise once, not inside the loop
        scored = [(self.score_terms(terms, i), i) for i in range(self.N)]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [(s, self.passages[i]) for s, i in scored[:top_k]]


if __name__ == "__main__":
    import json
    import sys
    import time
    from pathlib import Path

    INDEX = Path.home() / "cuhk-sz/5051NLP/project/d10-baseline-handoff/artifacts/index"
    # INDEX.parents[0]=artifacts  [1]=d10-baseline-handoff  [2]=project
    sys.path.insert(0, str(INDEX.parents[1] / "src"))
    from nlp_final.models import Passage

    meta = json.loads((INDEX / "metadata.json").read_text(encoding="utf-8"))
    passages = [Passage(**p) for p in meta["passages"]]
    print(f"loaded {len(passages)} chunks")

    started = time.perf_counter()
    bm25 = BM25(passages)
    print(f"index built in {(time.perf_counter() - started):.2f} s")
    print(f"avg {bm25.avgdl:.0f} terms per chunk, vocabulary {len(bm25.df)} terms")

    query = "cryptocurrency executive on trial for fraud reported by The Verge"
    started = time.perf_counter()
    results = bm25.search(query, 6)
    print(f"\nquery: {query}")
    print(f"search took {(time.perf_counter() - started) * 1000:.1f} ms\n")
    for rank, (score, p) in enumerate(results, 1):
        print(f"{rank}. {score:6.2f}  {p.title[:70]}")
