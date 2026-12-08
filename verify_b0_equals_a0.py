"""B0 = A0 全量验收（dev 180）：只比检索证据，不调生成 API。

docx 里写着"关掉开关时，结果与 A0 逐题一致（写个小脚本对比 ID，这条必做）"。
这里用仓库里的正式类（BGERetriever vs HybridRetriever(mode=dense, select=chunks)）
对同一批 180 题分别检索，逐题比较 passage id 序列。
"""
import json
import sys

sys.path.insert(0, "src")

from b_planning_retrieval import HybridRetriever
from nlp_final.config import load_config, resolve_path
from nlp_final.data import load_questions
from nlp_final.retrieval import BGERetriever

cfg = load_config("configs/baseline.yaml")
dense = BGERetriever.load(resolve_path(cfg["index"]), batch_size=cfg["batch_size"],
                          device=cfg["device"])
dense.encoder()
b0 = HybridRetriever(dense, mode="dense", select="chunks", fuse_k=20, k_rrf=10)

splits = json.load(open("data/splits.json"))
qs = {q["id"]: q for q in load_questions(resolve_path(cfg["questions"]))}
ids = splits["dev"]

same, diff = 0, []
for qid in ids:
    q = qs[qid]["query"]
    a = [h.passage.id for h in dense.retrieve(q, cfg["top_k"])]
    b = [h.passage.id for h in b0.retrieve(q, cfg["top_k"])]
    if a == b:
        same += 1
    else:
        diff.append((qid, a, b))

print(f"B0（HybridRetriever, mode=dense, select=chunks）vs A0（BGERetriever）")
print(f"dev 180：逐题证据序列一致 {same}/{len(ids)} = {100*same/len(ids):.1f}%")
for qid, a, b in diff[:5]:
    print(f"  差异 {qid}\n    A0: {a[:4]}\n    B0: {b[:4]}")
