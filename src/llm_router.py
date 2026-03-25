"""
llm_router.py — FinRL-X LiteLLM Unified Router
================================================
Phase A implementation (Plan §12):
  • Primary model: anthropic/claude-3-5-sonnet-20240620
  • Automatic fallback chain: → openai/gpt-4o → gemini/gemini-1.5-pro
  • Catches litellm.LiteLLMError for standardized, structured logging.
  • Returns the same sentiment dict schema as llm_ensemble.py for compatibility.
"""

from __future__ import annotations

import json
import logging
import os
import re

import litellm
from dotenv import load_dotenv
from tenacity import retry, wait_random_exponential, stop_after_attempt, RetryError

load_dotenv()
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model configuration (from env or defaults)
# ---------------------------------------------------------------------------
_PRIMARY   = os.getenv("LITELLM_PRIMARY_MODEL",  "openrouter/anthropic/claude-3-5-sonnet-20240620")
_FALLBACK1 = os.getenv("LITELLM_FALLBACK_1",      "openrouter/openai/gpt-4o")
_FALLBACK2 = os.getenv("LITELLM_FALLBACK_2",      "openrouter/google/gemini-pro-1.5")

# LiteLLM automatically uses OPENROUTER_API_KEY when the model name starts with 'openrouter/'.
# No per-provider keys are needed.

# ---------------------------------------------------------------------------
# Neutral fallback (mirrors llm_ensemble.NEUTRAL_SENTIMENT)
# ---------------------------------------------------------------------------
NEUTRAL_SENTIMENT = {
    "sentiment":     0.0,
    "risk_level":    3,
    "catalyst_type": "neutral",
    "reasoning":     "LiteLLM router: all models exhausted. Falling back to technicals.",
    "routed_model":  "fallback",
}

_SENTIMENT_SCHEMA = """{
  "sentiment": <float -1.0 to 1.0>,
  "risk_level": <int 1 to 5>,
  "catalyst_type": <"earnings"|"macro"|"geopolitical"|"scandal"|"product"|"neutral">,
  "reasoning": <string: 1 sentence>
}"""


# ---------------------------------------------------------------------------
# Core LiteLLM call with fallback chain
# ---------------------------------------------------------------------------

@retry(wait=wait_random_exponential(multiplier=1, max=8), stop=stop_after_attempt(3))
def _litellm_call(messages: list[dict], model: str) -> dict:
    """Single model call via LiteLLM — raises on failure so caller can fallback."""
    response = litellm.completion(
        model=model,
        messages=messages,
        temperature=0.1,
        max_tokens=256,
    )
    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"```(?:json)?", "", raw).strip("`").strip()
    result = json.loads(raw)
    result["routed_model"] = model
    return result


def get_sentiment(
    text:      str,
    ticker:    str   = "UNKNOWN",
    vix_level: float = 20.0,
    sector:    str   = "Technology",
) -> dict:
    """
    Public API. Attempts _PRIMARY, then FALLBACK1, then FALLBACK2.
    If ALL fail, returns a neutral dict so the pipeline never crashes.

    Definition of Done check (Plan §12, Phase A):
        Set LITELLM_PRIMARY_MODEL to a fake key → should seamlessly route
        to the backup model instead of crashing.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are an institutional quantitative risk analyst. "
                "Output ONLY valid JSON matching the schema exactly."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Ticker: {ticker}\nSector: {sector}\nVIX: {vix_level}\n"
                f"News: {text[:1500]}\n\n"
                f"Output JSON schema:\n{_SENTIMENT_SCHEMA}"
            ),
        },
    ]

    for model in (_PRIMARY, _FALLBACK1, _FALLBACK2):
        try:
            result = _litellm_call(messages, model)
            log.info("LiteLLM routed to %s | sentiment=%.2f", model, result.get("sentiment", 0))
            return result
        except litellm.exceptions.AuthenticationError as exc:
            log.warning("Auth failure for %s (bad key?): %s. Trying next model …", model, exc)
        except litellm.exceptions.RateLimitError as exc:
            log.warning("Rate limit for %s: %s. Trying next model …", model, exc)
        except (RetryError, litellm.exceptions.APIError, Exception) as exc:
            log.warning("Model %s failed: %s. Trying next model …", model, exc)

    log.error("All LiteLLM models exhausted for ticker=%s. Using neutral fallback.", ticker)
    return dict(NEUTRAL_SENTIMENT)


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    text = " ".join(sys.argv[1:]) or (
        "Apple beats Q3 earnings by 12%, announces $110B buyback. "
        "iPhone sales exceed analyst expectations by 8M units."
    )
    result = get_sentiment(text, ticker="AAPL")
    print(json.dumps(result, indent=2))
