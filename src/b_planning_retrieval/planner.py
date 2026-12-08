"""
planner.py - B-1 Query Planner: split one question into 1-3 independently retrievable sub-questions.

Where it sits in the pipeline: stage 1, before retrieval.
Its output feeds retrieve() directly, so each sub-question must work as a standalone query.

Three behaviours are hard-coded because the ablation depends on them:
    disabled -> return [question] unchanged. That is what makes B0 equal A0.
    model says no split -> also return [question]. Never return the model's rewrite,
                       otherwise 'not splitting' becomes a change and B1 is no longer clean.
    parse failure -> fall back to [question], do not raise. Otherwise some questions become
               system_error, B1's pass rate collapses, and planning looks harmful.
"""
from __future__ import annotations

import json
import re
from typing import Any

from nlp_final.models import JsonObject

PLANNER_PROMPT = """You decompose a multi-hop question into sub-questions, each usable ALONE as a search query.

Rules:
- If the question asks for a single fact and needs no decomposition, set needs_decomposition to false.
- Only decompose when the answer really requires several independent pieces of evidence
  (for example a comparison of two publications, or a fact and then a second fact about it).
- Each sub-question must stand alone as a search query: never use pronouns
  (he / she / it / they / this person); repeat the entity name instead.
- Keep the entity names, dates and numbers that retrieval needs.
- Never answer the question and never include the answer.
- At most 3 sub-questions, each at most 20 words.
- Return JSON only, nothing else.

{"needs_decomposition": true, "sub_questions": ["...", "..."]}
"""


def parse_plan(text: str) -> dict:
    """Extract JSON from the reply. Models sometimes wrap it in ```json; strip, then parse."""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise ValueError(f"model did not return JSON: {text[:200]}")
    return json.loads(text[start : end + 1])


def clean_subquestions(raw: Any, question: str, max_parts: int = 3) -> list[str]:
    """Clean model output: drop empties, deduplicate, truncate to the cap.

    Note the final return: anything suspicious falls back to the original question.
    Better to split less than to let a question become an empty list (0 evidence = certain failure).
    """
    if not isinstance(raw, list):
        return [question]
    seen, out = set(), []
    for item in raw:
        if not isinstance(item, str):
            continue
        text = " ".join(item.split()).strip()          # collapse whitespace
        if not text or len(text.split()) > 40:         # empty / >40 words means multi-intent again
            continue
        key = text.casefold()
        if key in seen or key == question.casefold():   # duplicate of itself
            continue
        seen.add(key)
        out.append(text)
        if len(out) == max_parts:
            break
    return out or [question]


class Planner:
    def __init__(
        self,
        config: JsonObject,
        enabled: bool = True,
        model: str | None = None,
        max_parts: int = 3,
    ) -> None:
        self.config = config
        self.enabled = enabled
        self.model = model or config.get("model", "deepseek-flash")
        self.max_parts = max_parts
        self.client = None
        # Ledger: the report must state extra tokens / calls per question, so record them here.
        self.stats = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "failures": 0}

    def client_or_create(self):
        if self.client is None:
            from .providers import make_client, settings

            self.client = make_client(self.config)
            self.thinking_body = settings(self.config)["thinking_body"]
        return self.client

    async def plan(self, question: str) -> list[str]:
        if not self.enabled:                 # disabled: identical to A0
            return [question]

        try:
            result = await self.client_or_create().chat.completions.create(
                model=self.model,
                temperature=0,
                max_tokens=300,
                extra_body=getattr(self, "thinking_body", {"thinking": {"type": "disabled"}}),
                messages=[
                    {"role": "system", "content": PLANNER_PROMPT},
                    {"role": "user", "content": f"Question: {question}"},
                ],
            )
            self.stats["calls"] += 1
            usage = getattr(result, "usage", None)
            if usage is not None:
                self.stats["prompt_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
                self.stats["completion_tokens"] += getattr(usage, "completion_tokens", 0) or 0

            payload = parse_plan(result.choices[0].message.content or "")
            if not payload.get("needs_decomposition"):
                return [question]            # no split needed -> original, not the rewrite
            return clean_subquestions(payload.get("sub_questions"), question, self.max_parts)
        except Exception:
            self.stats["failures"] += 1       # any exception falls back so the run still completes
            return [question]

    async def aclose(self) -> None:
        if self.client is not None:
            await self.client.close()
