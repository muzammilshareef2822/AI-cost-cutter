"""Big-LLM classifier: one API call per message, with tokens, cost and latency recorded."""
import time
import warnings

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

# Standard-tier prices, USD per 1M tokens, from OpenAI's pricing page (checked 2026-12-01).
# Prices change: re-check before publishing any cost claim.
PRICES = {
    "gpt-6-luna": {"input": 0.10, "cached_input": 0.01, "output": 0.50},
    "gpt-6.2-sol": {"input": 2.00, "cached_input": 0.10, "output": 10.00},
}

load_dotenv()
_client = None


def get_client() -> OpenAI:
    """Create the API client once and reuse it."""
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def build_instructions(labels) -> str:
    """The instructions sent with every request: task rules plus the full category list."""
    return (
        "You classify bank customer messages into exactly one category.\n"
        "Reply with only the category name, exactly as written in the list, and nothing else.\n\n"
        "Categories:\n" + "\n".join(labels)
    )


def cost_usd(model: str, usage) -> float:
    """Exact cost of one call, from the token counts the API reports."""
    p = PRICES[model]
    details = usage.input_tokens_details
    if (details.cache_write_tokens or 0) > 0:
        warnings.warn("Cache-write tokens found: cost_usd does not price them yet.")
    cached = details.cached_tokens or 0
    uncached = usage.input_tokens - cached
    return (uncached * p["input"] + cached * p["cached_input"]
            + usage.output_tokens * p["output"]) / 1_000_000


def classify(text: str, model: str, instructions: str, labels) -> dict:
    """Classify one message and record everything we need for the case study."""
    start = time.perf_counter()
    resp = get_client().responses.create(
        model=model, instructions=instructions, input=text, max_output_tokens=300,
    )
    latency_ms = (time.perf_counter() - start) * 1000
    answer = (resp.output_text or "").strip()
    u = resp.usage
    return {
        "prediction": answer if answer in set(labels) else "INVALID",
        "raw_answer": answer,
        "input_tokens": u.input_tokens,
        "cached_tokens": u.input_tokens_details.cached_tokens,
        "output_tokens": u.output_tokens,
        "reasoning_tokens": u.output_tokens_details.reasoning_tokens,
        "cost_usd": cost_usd(model, u),
        "latency_ms": round(latency_ms, 1),
    }


def run_batch(texts, model: str, instructions: str, labels) -> pd.DataFrame:
    """Classify many messages one at a time; a failed call is recorded, not fatal."""
    rows = []
    for i, text in enumerate(texts, 1):
        try:
            rows.append(classify(text, model, instructions, labels))
        except Exception as e:
            rows.append({"prediction": "ERROR", "raw_answer": str(e)[:200]})
        if i % 10 == 0:
            print(f"{i}/{len(texts)} done")
    return pd.DataFrame(rows)