"""
planner.py —— B-1 Query Planner：把一个大问题拆成 1~3 个能独立检索的子问题。

它在流水线的位置：第 ① 环，在检索之前。
输出直接喂给 retrieve()，所以子问题必须"单独拿去做检索也成立"。

三个开关行为必须在代码里写死（这是消融能不能成立的前提）：
    关闭时 → 原样返回 [question]，一个字都不改。这样 B0 就等于 A0。
    模型说不需要拆 → 也原样返回 [question]。不能返回模型改写过的版本，
                      否则"没拆"这件事本身也变成了一个改动，B1 就不干净了。
    解析失败 → 退回 [question]，不抛异常。否则一部分题会直接 system_error，
               B1 的通过率会崩，你会误以为"拆问题有害"。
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
    """从模型回复里抠出 JSON。模型偶尔会包 ```json，剥掉再解析；失败就抛错。"""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise ValueError(f"模型没返回 JSON：{text[:200]}")
    return json.loads(text[start : end + 1])


def clean_subquestions(raw: Any, question: str, max_parts: int = 3) -> list[str]:
    """把模型的输出洗干净：去空、去重、截断到上限。

    注意最后那个 return：任何一点不对劲，都退回原问题。
    宁可少拆，也不能让某道题变成空列表（空列表 = 0 个证据 = 必然答错）。
    """
    if not isinstance(raw, list):
        return [question]
    seen, out = set(), []
    for item in raw:
        if not isinstance(item, str):
            continue
        text = " ".join(item.split()).strip()          # 合并多余空白
        if not text or len(text.split()) > 40:         # 空 / 过长（超过 40 词说明又变成多意图了）
            continue
        key = text.casefold()
        if key in seen or key == question.casefold():   # 与自己重复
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
        # 账本：报告里要写「每题额外 token / 调用数」，所以这里必须记
        self.stats = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "failures": 0}

    def client_or_create(self):
        if self.client is None:
            from .providers import make_client, settings

            self.client = make_client(self.config)
            self.thinking_body = settings(self.config)["thinking_body"]
        return self.client

    async def plan(self, question: str) -> list[str]:
        if not self.enabled:                 # ★ 开关关闭：完全等于 A0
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
                return [question]            # 判定不用拆 → 原样，别用改写版
            return clean_subquestions(payload.get("sub_questions"), question, self.max_parts)
        except Exception:
            self.stats["failures"] += 1       # 任何异常都退回原问题，保证主流程能跑完
            return [question]

    async def aclose(self) -> None:
        if self.client is not None:
            await self.client.close()
