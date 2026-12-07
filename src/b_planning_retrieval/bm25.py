"""
bm25.py —— 手写 BM25 关键词检索。

它在流水线的位置：第 ③ 环「检索」的稀疏这一路。
输入一句话，输出按相关度排序的文本块。不生成、不调模型、不花钱。

为什么自己写而不是装 rank_bm25：
  BM25 的分数是由三件事相乘出来的，知道这三件事，你才知道为什么它和向量分数
  不能直接相加（这就是后面必须用 RRF 按名次融合、而不是按分数加权的原因）。
"""
from __future__ import annotations

import math
import re
from collections import Counter

# 只保留英文字母和数字，其余全部当分隔符。
# 例： "GPTQ's 4-bit" -> ['gptq', 's', '4', 'bit']
TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """英文按空格/标点切词 + 全部转小写。中文语料不能这样切，但本数据集是英文。"""
    return TOKEN.findall(text.lower())


def doc_text(passage) -> str:
    """索引里到底放什么文本。

    不能只放正文：媒体名（The Verge / TechCrunch）和标题都不在 body 里，
    而在 A 的 Passage.title / metadata.source 里。
    只索引正文的话，查询里的 "The Verge" 在所有块里都是 tf=0 —— 白丢一批分数。
    A 的 visible_text() 正好拼好了 "Title + Metadata(source, published_at) + 正文"。
    """
    return passage.visible_text() if hasattr(passage, "visible_text") else passage.text


class BM25:
    def __init__(self, passages: list, k1: float = 1.5, b: float = 0.75) -> None:
        self.passages = passages
        self.k1 = k1          # 词频饱和速度：tf 再大，得分也不会无限涨
        self.b = b            # 长度归一化强度：0=不管长度，1=完全按长度惩罚
        self.docs = [tokenize(doc_text(p)) for p in passages]
        self.tf = [Counter(doc) for doc in self.docs]        # 每篇里每个词出现几次
        self.N = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / self.N

        self.df: Counter = Counter()                         # 每个词出现在多少篇里
        for doc in self.docs:
            self.df.update(set(doc))                         # set() 保证一篇只算一次

    def idf(self, term: str) -> float:
        """逆文档频率：越罕见的词权重越高（GPTQ 高，the 接近 0）。"""
        df = self.df.get(term, 0)
        return math.log(1 + (self.N - df + 0.5) / (df + 0.5))

    def score_terms(self, terms: list[str], i: int) -> float:
        """给第 i 篇打一个分：对查询里每个词，算 idf × 词频饱和 × 长度惩罚。"""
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
        """返回 [(分数, passage), ...]，按分数从高到低，取前 top_k 个。"""
        terms = tokenize(query)                 # 只分词一次，别在循环里重复分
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
    print(f"载入 {len(passages)} 个块")

    started = time.perf_counter()
    bm25 = BM25(passages)
    print(f"建索引耗时 {(time.perf_counter() - started):.2f} 秒")
    print(f"平均每块 {bm25.avgdl:.0f} 个词，词表 {len(bm25.df)} 个词")

    query = "cryptocurrency executive on trial for fraud reported by The Verge"
    started = time.perf_counter()
    results = bm25.search(query, 6)
    print(f"\n查询：{query}")
    print(f"检索耗时 {(time.perf_counter() - started) * 1000:.1f} 毫秒\n")
    for rank, (score, p) in enumerate(results, 1):
        print(f"{rank}. {score:6.2f}  {p.title[:70]}")
