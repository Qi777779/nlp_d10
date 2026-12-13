"""Print the canonical Test-600 metrics table for every system we report.

One definition per metric, computed from evaluation jsonl only:

  strict        regression.status == PASS  (answer AND groundedness AND citation_pass)
  answer        answer.status == PASS
  groundedness  groundedness PASS / (PASS + FAIL)        -- excludes N/A, UNRESOLVED
  citation      citation_pass PASS / (PASS + FAIL)       -- the strict gate's citation term
  cit_correct   citation_correctness PASS / (PASS + FAIL)-- diagnostic only
  recall        mean evidence_recall.score               -- rule-based, no judge
  latency       mean / p50 / p95 of run.latency_ms       -- end-to-end, from the run file

Usage:
    .venv/bin/python scripts/report_final_metrics.py            # markdown to stdout
    .venv/bin/python scripts/report_final_metrics.py --json out.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (label, run directory, evaluation file); B's evaluations live in the b_module workspace
B_GROUPS = [
    (
        "B0 default",
        "outputs/systems/b0-test-default",
        "../b_module/outputs/eval_b0-test-default.jsonl",
    ),
    (
        "B1 default",
        "outputs/systems/b1-test-default",
        "../b_module/outputs/eval_b1-test-default.jsonl",
    ),
    (
        "B2 default",
        "outputs/systems/b2-test-default",
        "../b_module/outputs/eval_b2-test-default.jsonl",
    ),
    (
        "B3 default",
        "outputs/systems/b3-test-default",
        "../b_module/outputs/eval_b3-test-default.jsonl",
    ),
    (
        "B0 concise",
        "outputs/systems/b0-test-concise",
        "../b_module/outputs/eval_b0-test-concise.jsonl",
    ),
    (
        "B3 concise",
        "outputs/systems/b3-test-concise",
        "../b_module/outputs/eval_b3-test-concise.jsonl",
    ),
]

ABC_VARIANTS = [
    ("c0 (no post-processing)", "c0"),
    ("c1 (critic)", "c1"),
    ("c2 (citation repair)", "c2"),
    ("c3 (critic + repair)", "c3"),
]


def _ratio(rows, key):
    passed = sum(1 for r in rows if r[key]["status"] == "PASS")
    failed = sum(1 for r in rows if r[key]["status"] == "FAIL")
    return passed, passed + failed


def _pct(n, d):
    return f"{100 * n / d:.1f}%" if d else "n/a"


def metrics(eval_path: Path, run_path: Path) -> dict:
    rows = [json.loads(line) for line in eval_path.open(encoding="utf-8")]
    runs = [json.loads(line) for line in run_path.open(encoding="utf-8")]
    lat = sorted(r["latency_ms"] for r in runs if r.get("latency_ms") is not None)

    def pct_at(q):
        if not lat:
            return None
        idx = min(len(lat) - 1, max(0, round(q * (len(lat) - 1))))
        return lat[idx]

    rec = [r["evidence_recall"]["score"] for r in rows if r["evidence_recall"]["score"] is not None]
    gp, gd = _ratio(rows, "groundedness")
    cp, cd = _ratio(rows, "citation_pass")
    ccp, ccd = _ratio(rows, "citation_correctness")
    n = len(rows)
    strict = sum(1 for r in rows if r["regression"]["status"] == "PASS")
    unresolved = sum(
        1
        for r in rows
        if any(r[k]["status"] == "UNRESOLVED" for k in ("answer", "groundedness", "citation_pass"))
    )
    return {
        "n": n,
        "strict_pass": strict,
        "strict_pct": round(100 * strict / n, 1),
        "answer_pass": sum(1 for r in rows if r["answer"]["status"] == "PASS"),
        "groundedness": [gp, gd, _pct(gp, gd)],
        "citation_pass": [cp, cd, _pct(cp, cd)],
        "citation_correctness": [ccp, ccd, _pct(ccp, ccd)],
        "recall_pct": round(100 * statistics.mean(rec), 1) if rec else None,
        "latency_ms": {
            "mean": round(statistics.mean(lat), 0) if lat else None,
            "p50": pct_at(0.50),
            "p95": pct_at(0.95),
        },
        "unresolved": unresolved,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()

    result: dict = {"b_module": {}, "abc_full": {}}

    header = (
        "| 组 | 严格通过 | Answer | Groundedness | Citation Pass | Citation Correctness "
        "| Recall@10 | 延迟 Mean / P50 / P95 (ms) | 未判定 |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"

    def line(label, m):
        return (
            f"| {label} | {m['strict_pass']}/{m['n']} ({m['strict_pct']}%) | {m['answer_pass']} "
            f"| {m['groundedness'][0]}/{m['groundedness'][1]} ({m['groundedness'][2]}) "
            f"| {m['citation_pass'][0]}/{m['citation_pass'][1]} ({m['citation_pass'][2]}) "
            f"| {m['citation_correctness'][0]}/{m['citation_correctness'][1]} "
            f"({m['citation_correctness'][2]}) | {m['recall_pct']}% "
            f"| {m['latency_ms']['mean']:.0f} / {m['latency_ms']['p50']:.0f} / "
            f"{m['latency_ms']['p95']:.0f} | {m['unresolved']} |"
        )

    print("### B module — Test 600\n")
    print(header)
    print(sep)
    for label, rel, ev in B_GROUPS:
        m = metrics(ROOT / ev, ROOT / f"{rel}/test.jsonl")
        result["b_module"][label] = m
        print(line(label, m))

    print("\n### A+B+C full chain — Test 600 (upstream: B3 + concise)\n")
    print(header)
    print(sep)
    for label, variant in ABC_VARIANTS:
        base = ROOT / "outputs/c_postprocessing/c-evidence-review-v2" / variant
        m = metrics(base / "test.evaluation.jsonl", base / "test.jsonl")
        result["abc_full"][variant] = m
        print(line(label, m))

    print(
        "\nCitation Pass = validity AND correctness AND completeness (the strict gate's term).\n"
        "Citation Correctness = correctness only (diagnostic).\n"
        "Groundedness/Citation denominators exclude N/A and UNRESOLVED; strict keeps all 600.\n"
        "Latency is end-to-end per question, read from the run file (includes retrieval and generation)."
    )

    if args.json:
        Path(args.json).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nwritten {args.json}")


if __name__ == "__main__":
    main()
