"""B 模块的合规适配器：把 planning + hybrid retrieval 接成团队标准 JSONL。

这个文件**不是**给评测器看的，是给 `write_system_run` 用的：
它负责按团队协议固定题目顺序、核对题目 ID、写 completed manifest 和 run_hash。

四个消融组就是同一份代码换四个开关：

    python examples/b_planning_retrieval.py --split smoke \
        --planner off --retriever dense  --select chunks --system-id b0-planning-off

    python examples/b_planning_retrieval.py --split smoke \
        --planner on  --retriever dense  --select chunks --system-id b1-planning-on

    python examples/b_planning_retrieval.py --split smoke \
        --planner off --retriever hybrid --select docs   --system-id b2-hybrid

    python examples/b_planning_retrieval.py --split smoke \
        --planner on  --retriever hybrid --select docs   --system-id b3-hybrid-planning

信息边界：本文件只从数据集里取 `id` 和 `query` 传进系统，
`answer` / `evidence_list` / `question_type` 一律不进入 Planner、Retriever 或 Generator。
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b_planning_retrieval import AgenticRAGSystem, HybridRetriever, Planner  # noqa: E402
from b_planning_retrieval.providers import make_generator  # noqa: E402
from nlp_final.cli import generator_for, validate_index  # noqa: E402
from nlp_final.config import resolve_path  # noqa: E402
from nlp_final.data import load_questions  # noqa: E402
from nlp_final.io import digest, read_json  # noqa: E402
from nlp_final.prompts import PROMPT_VERSION, SYSTEM_PROMPT  # noqa: E402
from nlp_final.retrieval import BGERetriever  # noqa: E402
from nlp_final.team import team_config, write_system_run  # noqa: E402


def build_config(args: argparse.Namespace) -> dict:
    """从团队 Top-K 10 baseline 出发，显式覆盖本模块要改的字段。"""
    return team_config(
        {
            "system": args.system_id,
            "planner": args.planner,
            "retrieval_mode": args.retriever,
            "select": args.select,
            "fuse_k": args.fuse_k,
            "k_rrf": args.k_rrf,
            "top_k": args.top_k,
            # 只有非默认变体才写入配置，保证 default 运行的 config_hash 与历史一致
            **({"prompt_variant": args.prompt_variant}
               if args.prompt_variant != "default" else {}),
        }
    )


async def main_async(args: argparse.Namespace) -> None:
    config = build_config(args)
    validate_index(config)  # 索引和语料/切块参数不匹配就当场失败，别等到跑完才发现

    dense = BGERetriever.load(
        resolve_path(config["index"]),
        batch_size=config["batch_size"],
        device=config["device"],
    )
    dense.encoder()  # 先把权重加载完，别让冷启动算进延迟

    retriever = HybridRetriever(
        dense,
        mode=args.retriever,
        select=args.select,
        fuse_k=args.fuse_k,
        k_rrf=args.k_rrf,
    )
    generator = make_generator(config) if args.provider_override else generator_for(config)
    planner = Planner(config, enabled=args.planner == "on")

    system = AgenticRAGSystem(
        retriever=retriever,
        generator=generator,
        planner=planner,
        config=config,
        top_k=args.top_k,
        fuse_k=args.fuse_k,
        k_rrf=args.k_rrf,
        select=args.select,
    )

    questions = load_questions(resolve_path(config["questions"]))
    splits = read_json(resolve_path(config["splits"]))
    questions = [{k: row[k] for k in ("id", "query") if k in row} for row in questions]

    try:
        target = await write_system_run(
            system,
            questions=questions,
            question_ids=splits[args.split],
            output=Path("outputs/systems") / args.system_id / f"{args.split}.jsonl",
            system_id=args.system_id,
            config=config,
            split=args.split,
            metadata={
                # C 组的 runner 用这两项核对"上游草稿是不是同一套生成 prompt"，
                # 缺了它会被 checked_source 拒收（Saved baseline provenance ...）
                "generation_prompt_version": PROMPT_VERSION,
                "generation_prompt_hash": digest(SYSTEM_PROMPT),
                "module": "B: planning + hybrid retrieval",
                "planner": args.planner,
                "retrieval_mode": args.retriever,
                "select": args.select,
                "prompt_variant": args.prompt_variant,
            },
        )
        print(f"写出 {target}")
    finally:
        for component in (planner, generator):
            closer = getattr(component, "aclose", None)
            if closer is not None:
                await closer()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="smoke", choices=("smoke", "dev", "test"))
    parser.add_argument("--planner", default="off", choices=("on", "off"))
    parser.add_argument("--retriever", default="hybrid", choices=("dense", "bm25", "hybrid"))
    parser.add_argument("--select", default="docs", choices=("chunks", "docs"))
    parser.add_argument("--fuse-k", type=int, default=40)
    parser.add_argument("--k-rrf", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--system-id", default="b-hybrid-planning-v1")
    parser.add_argument(
        "--prompt-variant",
        default="default",
        choices=("default", "concise"),
        help="default = 冻结基线 prompt；concise = 单句短答（见 configs/prompt/）",
    )
    parser.add_argument(
        "--provider-override",
        action="store_true",
        help="用 providers.make_generator 而不是 nlp_final 的 generator_for",
    )
    asyncio.run(main_async(parser.parse_args()))
