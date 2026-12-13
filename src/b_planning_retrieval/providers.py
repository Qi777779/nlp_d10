"""
providers.py - pick the model vendor from config; one place, two consumers.

Why this file exists:
  A's 2026-12-03 revision switched generation to Qwen (provider=dashscope, model=qwen3.8-flash),
  so which key, which base_url and which "stop thinking" parameter all changed, and they differ:

      vendor      key env var          thinking switch
      deepseek   DEEPSEEK_API_KEY   {"thinking": {"type": "disabled"}}
      dashscope  DASHSCOPE_API_KEY  {"enable_thinking": False}

  Those differences must not be duplicated in planner.py and run_b.py - copies drift apart.
  Keep them here; switching models later touches one file.

  (Note: never hard-code a workspace-specific base_url. The standard endpoint
    https://dashscope.aliyuncs.com/compatible-mode/v1 works, as measured.)
"""

from __future__ import annotations

import os
from typing import Any


def settings(config: dict) -> dict[str, Any]:
    """Return vendor name, key, base_url, model and thinking switch for the configured provider."""
    provider = config.get("provider", "deepseek")
    if provider == "dashscope":
        key = os.getenv("DASHSCOPE_API_KEY", "").strip()
        base_url = os.getenv("DASHSCOPE_BASE_URL", "").strip().rstrip("/")
        if not key:
            raise ValueError("Fill DASHSCOPE_API_KEY in .env before using provider=dashscope")
        if not base_url:
            raise ValueError("Fill DASHSCOPE_BASE_URL in .env before using provider=dashscope")
        return {
            "provider": provider,
            "key": key,
            "base_url": base_url,
            "model": config.get("model", "qwen3.8-flash"),
            "thinking_body": {"enable_thinking": False},
        }

    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise ValueError("Fill DEEPSEEK_API_KEY in .env before using provider=deepseek")
    return {
        "provider": "deepseek",
        "key": key,
        "base_url": os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        "model": config.get("model", "deepseek-flash"),
        "thinking_body": {"thinking": {"type": "disabled"}},
    }


def make_generator(config: dict):
    """Generator factory: return A's DeepSeekGenerator or QwenGenerator."""
    from nlp_final.generation import DeepSeekGenerator, QwenGenerator

    provider = config.get("provider", "deepseek")
    return QwenGenerator(config) if provider == "dashscope" else DeepSeekGenerator(config)


def make_client(config: dict):
    """Async client for callers such as the planner (key/base_url chosen by provider)."""
    from openai import AsyncOpenAI

    s = settings(config)
    return AsyncOpenAI(api_key=s["key"], base_url=s["base_url"], timeout=60, max_retries=2)
