"""探测判分真实成本：判 N 题，读余额前后差值。

用法：
    set -a && . .env && set +a
    .venv/bin/python probe_judge_cost.py --runs outputs/systems/b3-test-concise/test.jsonl --n 10
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import httpx

sys.path.insert(0, "src")

from nlp_final.config import load_config, resolve_path  # noqa: E402
from nlp_final.data import load_questions  # noqa: E402
from nlp_final.evaluation import evaluate  # noqa: E402
from nlp_final.io import read_rows  # noqa: E402
from nlp_final.judge import Judge  # noqa: E402
from nlp_final.models import Run  # noqa: E402


def balance() -> float:
    r = httpx.get("https://api.deepseek.com/user/balance",
                  headers={"Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}"},
                  timeout=20)
    return float(r.json()["balance_infos"][0]["total_balance"])


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()

    config = load_config("configs/evaluation.yaml", evaluation=True)
    runs = [Run.from_dict(row) for row in read_rows(Path(args.runs))][: args.n]
    examples = {row["id"]: row for row in load_questions(resolve_path("data/raw/MultiHopRAG.json"))}

    before = balance()
    print(f"判前余额 {before:.4f} 元，判 {len(runs)} 题")

    judge = Judge(config, cache_enabled=False)
    try:
        results = [await evaluate(examples[r.question_id], r, judge, config) for r in runs]
    finally:
        await judge.aclose()

    # 用 Judge 记录的 usage 精确算钱（余额扣费有延迟，不能直接读）
    hit = miss = out = 0
    for e in judge.api_events:
        u = e.get("usage") or {}
        hit += u.get("prompt_cache_hit_tokens", 0)
        miss += u.get("prompt_cache_miss_tokens", u.get("prompt_tokens", 0) - u.get("prompt_cache_hit_tokens", 0))
        out += u.get("completion_tokens", 0)
    calls = len([e for e in judge.api_events if e.get("usage")])
    # DeepSeek deepseek-chat 价目（元 / 百万 token）
    P_HIT, P_MISS, P_OUT = 0.5, 2.0, 8.0
    spent = hit / 1e6 * P_HIT + miss / 1e6 * P_MISS + out / 1e6 * P_OUT
    per_q = spent / len(runs)
    print(f"调用 {calls} 次 | 输入 命中 {hit} / 未命中 {miss} tokens | 输出 {out} tokens")
    print(f"本批花费 {spent:.4f} 元 = 每题 {per_q:.4f} 元（约 {per_q*100:.1f} 分）")
    print(f"余额 20 元可判约 {20/per_q:.0f} 题")
    print(f"  两组全量 1200 题 ≈ {1200*per_q:.2f} 元")
    print(f"  续判 677 题 ≈ {677*per_q:.2f} 元")
    ok = sum(1 for r in results if r["regression"]["status"] == "PASS")
    unres = sum(1 for r in results
                if any(r[k]["status"] == "UNRESOLVED"
                       for k in ("answer", "groundedness", "citation_correctness")))
    print(f"判后余额 {after:.4f} 元")
    print(f"花费 {spent:.4f} 元 / {len(runs)} 题 = 每题 {spent/len(runs):.4f} 元")
    print(f"严格通过 {ok}/{len(runs)}，UNRESOLVED {unres} 题")
    print("（余额接口扣费有延迟，上面按 token 计价为准）")


if __name__ == "__main__":
    asyncio.run(main())
