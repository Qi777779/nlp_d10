"""Team-protocol adapter for the B module: planning + hybrid retrieval as standard JSONL.

This file is not for the evaluator; it is for `write_system_run`:
it fixes question order, checks the ids, and writes the completed manifest and run_hash.

The four ablation groups are the same code with four switches:

    python examples/b_planning_retrieval.py --split smoke \
        --planner off --retriever dense  --select chunks --system-id b0-planning-off

    python examples/b_planning_retrieval.py --split smoke \
        --planner on  --retriever dense  --select chunks --system-id b1-planning-on

    python examples/b_planning_retrieval.py --split smoke \
        --planner off --retriever hybrid --select docs   --system-id b2-hybrid

    python examples/b_planning_retrieval.py --split smoke \
        --planner on  --retriever hybrid --select docs   --system-id b3-hybrid-planning

Information boundary: only `id` and `query` are passed into the system;
`answer` / `evidence_list` / `question_type` never reach Planner, Retriever or Generator.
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
from nlp_final.prompts import PROMPT_VARIANTS, prompt_version  # noqa: E402
from nlp_final.retrieval import BGERetriever  # noqa: E402
from nlp_final.team import team_config, write_system_run  # noqa: E402


def build_config(args: argparse.Namespace) -> dict:
    """Start from the team Top-K 10 baseline and explicitly override what this module changes."""
    return team_config(
        {
            "system": args.system_id,
            "planner": args.planner,
            "retrieval_mode": args.retriever,
            "select": args.select,
            "fuse_k": args.fuse_k,
            "k_rrf": args.k_rrf,
            "top_k": args.top_k,
            # Only non-default variants enter the config, so default runs keep the historical config_hash
            **({"prompt_variant": args.prompt_variant} if args.prompt_variant != "default" else {}),
        }
    )


async def main_async(args: argparse.Namespace) -> None:
    config = build_config(args)
    validate_index(config)  # fail now if index/corpus/chunking disagree, not after a long run

    dense = BGERetriever.load(
        resolve_path(config["index"]),
        batch_size=config["batch_size"],
        device=config["device"],
    )
    dense.encoder()  # load weights before timing so cold start is not counted as latency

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
                # C's runner uses these two to verify the upstream draft used a known generation
                # prompt; records the variant actually used, not the default one.
                "generation_prompt_version": prompt_version(args.prompt_variant),
                "generation_prompt_hash": digest(PROMPT_VARIANTS[args.prompt_variant]),
                "module": "B: planning + hybrid retrieval",
                "planner": args.planner,
                "retrieval_mode": args.retriever,
                "select": args.select,
                "prompt_variant": args.prompt_variant,
            },
        )
        print(f"wrote {target}")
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
        help="default = frozen baseline prompt; concise = one-sentence answers (see configs/prompt/)",
    )
    parser.add_argument(
        "--provider-override",
        action="store_true",
        help="use providers.make_generator instead of nlp_final generator_for",
    )
    parser.add_argument(
        "--confirm-api-calls",
        action="store_true",
        help="required: this command calls paid generation APIs",
    )
    args = parser.parse_args()
    if not args.confirm_api_calls:
        parser.error("--confirm-api-calls is required: this command calls paid generation APIs")
    asyncio.run(main_async(args))
