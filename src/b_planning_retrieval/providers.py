"""
providers.py —— 按 config 里的 provider 选模型厂商，一处配置、两处复用。

为什么要这个文件：
  A 在 2026-12-03 那版把生成换成了 Qwen（provider=dashscope, model=qwen3.8-flash），
  于是"用哪个 key、哪个 base_url、哪个停止思考的参数"都变了，而且三家不一样：

      厂商        key 环境变量        思考开关的参数
      deepseek   DEEPSEEK_API_KEY   {"thinking": {"type": "disabled"}}
      dashscope  DASHSCOPE_API_KEY  {"enable_thinking": False}

  这些差异不该散落在 planner.py 和 run_b.py 里各写一遍——写两遍就一定会有一遍漏改。
  集中在这儿，以后换模型只改这一个文件。

  （注意：base_url 不能硬编码成"某个工作区"的地址。实测标准端点
    https://dashscope.aliyuncs.com/compatible-mode/v1 直接可用。）
"""
from __future__ import annotations

import os
from typing import Any


def settings(config: dict) -> dict[str, Any]:
    """按 provider 返回：厂商名、key、base_url、模型名、思考开关。"""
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
    """生成器工厂：返回 A 包里的 DeepSeekGenerator 或 QwenGenerator。"""
    from nlp_final.generation import DeepSeekGenerator, QwenGenerator

    provider = config.get("provider", "deepseek")
    return QwenGenerator(config) if provider == "dashscope" else DeepSeekGenerator(config)


def make_client(config: dict):
    """给 planner 这类自建调用用的异步客户端（按 provider 选 key/base_url）。"""
    from openai import AsyncOpenAI

    s = settings(config)
    return AsyncOpenAI(api_key=s["key"], base_url=s["base_url"], timeout=60, max_retries=2)
