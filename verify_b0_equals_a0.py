"""Full B0 = A0 acceptance on dev 180: compare retrieval evidence only, no generation API.

The task spec requires "switching the module off reproduces A0 question by question
(write a small script comparing IDs - this one is mandatory)".
This script retrieves the same 180 questions with the shipped classes
(BGERetriever vs HybridRetriever(mode=dense, select=chunks)) and compares passage id sequences.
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

print("B0 (HybridRetriever, mode=dense, select=chunks) vs A0 (BGERetriever)")
print(f"dev 180: identical evidence sequence {same}/{len(ids)} = {100*same/len(ids):.1f}%")
for qid, a, b in diff[:5]:
    print(f"  diff {qid}\n    A0: {a[:4]}\n    B0: {b[:4]}")
