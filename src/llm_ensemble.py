"""
llm_ensemble.py — FinRL-X LLM Analyst Layer
=============================================
Implements the "Ensemble Confidence Protocol" from Plan §2.2:
  • Routes identical news text to THREE models simultaneously.
  • Agreement logic: if all 3 directionally agree → High confidence.
  • Disagreement → sentiment = 0.0 (RL agent falls back to technicals).
  • Text hashing + Redis cache to skip duplicate API calls (Plan §5.3).
  • Tenacity jittered exponential backoff with neutral fallback (Plan §5.3).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import redis
from dotenv import load_dotenv
from openai import OpenAI
from tenacity import retry, wait_random_exponential, stop_after_attempt, RetryError

load_dotenv()
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults — override via environment
# ---------------------------------------------------------------------------
_BASE_URL   = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
_API_KEY    = os.getenv("OPENROUTER_API_KEY", "")
_REDIS_URL  = os.getenv("REDIS_URL", "redis://localhost:6379/0")
_CACHE_TTL  = int(os.getenv("SENTIMENT_CACHE_TTL_SECONDS", "86400"))   # 24 h

MODELS = [
    os.getenv("LLM_PRIMARY_MODEL",   "meta-llama/llama-3.3-70b-instruct:free"),
    os.getenv("LLM_SECONDARY_MODEL", "deepseek/deepseek-chat:free"),
    os.getenv("LLM_TERTIARY_MODEL",  "qwen/qwen-2.5-coder-32b-instruct:free"),
]

# ---------------------------------------------------------------------------
# Neutral fallback (used when every retry is exhausted — Plan §5.3)
# ---------------------------------------------------------------------------
NEUTRAL_SENTIMENT: dict = {
    "sentiment":     0.0,
    "risk_level":    3,
    "catalyst_type": "neutral",
    "reasoning":     "API unavailable. Falling back to technical indicators.",
}

# ---------------------------------------------------------------------------
# System prompt (Plan §2.4)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_TEMPLATE = """You are an institutional quantitative risk analyst.
Your objective is to quantify unstructured market data into actionable algorithmic signals.

Context Provided:
- Ticker: {ticker}
- Sector: {sector}
- Macro Fear Gauge (VIX): {vix_level}
- Historical Context (RAG): {previous_quarter_summary}
- Recent News/Data: {unstructured_text}

Task: Analyze the context and output ONLY a valid JSON object matching the exact schema below.
{{
  "sentiment": <float: -1.0 (extreme bearish) to 1.0 (extreme bullish)>,
  "risk_level": <integer: 1 (stable) to 5 (black swan)>,
  "catalyst_type": <string: "earnings"|"macro"|"geopolitical"|"scandal"|"product"|"neutral">,
  "reasoning": <string: 1-sentence explanation>
}}"""


# ---------------------------------------------------------------------------
# Redis client (graceful — if Redis is down, skip cache)
# ---------------------------------------------------------------------------

def _get_redis() -> Optional[redis.Redis]:
    try:
        r = redis.from_url(_REDIS_URL, socket_connect_timeout=2)
        r.ping()
        return r
    except Exception:
        log.warning("Redis unavailable — sentiment cache disabled.")
        return None


def _cache_key(text: str) -> str:
    return "finrlx:sentiment:" + hashlib.md5(text.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Single-model call with tenacity retry
# ---------------------------------------------------------------------------

@retry(wait=wait_random_exponential(multiplier=1, max=10), stop=stop_after_attempt(5))
def _call_model(client: OpenAI, model: str, prompt: str) -> dict:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=256,
    )
    raw = resp.choices[0].message.content.strip()
    # Strip markdown code fences if present
    raw = re.sub(r"```(?:json)?", "", raw).strip("`").strip()
    return json.loads(raw)


def _safe_call(client: OpenAI, model: str, prompt: str) -> dict:
    """Wraps retry logic with a neutral fallback (Plan §5.3)."""
    try:
        return _call_model(client, model, prompt)
    except (RetryError, Exception) as exc:
        log.error("Model %s failed after retries: %s", model, exc)
        return dict(NEUTRAL_SENTIMENT)   # copy


# ---------------------------------------------------------------------------
# LLMEnsemble
# ---------------------------------------------------------------------------

class LLMEnsemble:
    """
    Routes news text to three LLMs concurrently and applies the ensemble
    confidence protocol (Plan §2.2).
    """

    def __init__(self) -> None:
        self.client = OpenAI(api_key=_API_KEY, base_url=_BASE_URL)
        self.redis  = _get_redis()

    # ------------------------------------------------------------------
    def analyze(
        self,
        news_text:    str,
        ticker:       str  = "UNKNOWN",
        sector:       str  = "Technology",
        vix_level:    float = 20.0,
        rag_context:  str  = "No historical context available.",
    ) -> dict:
        """
        Main entry-point. Returns a merged sentiment dict:
        {sentiment, risk_level, catalyst_type, reasoning, confidence, model_scores}
        """
        # 1. Text hash → cache lookup
        cache_key = _cache_key(news_text + ticker)
        if self.redis:
            cached = self.redis.get(cache_key)
            if cached:
                log.debug("Cache hit for %s", ticker)
                return json.loads(cached)

        # 2. Build prompt
        prompt = SYSTEM_PROMPT_TEMPLATE.format(
            ticker=ticker,
            sector=sector,
            vix_level=vix_level,
            previous_quarter_summary=rag_context,
            unstructured_text=news_text[:2000],   # token budget guard
        )

        # 3. Query all 3 models in parallel
        results: list[dict] = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {
                pool.submit(_safe_call, self.client, m, prompt): m
                for m in MODELS
            }
            for fut in as_completed(futures):
                results.append(fut.result())

        # 4. Ensemble confidence protocol (Plan §2.2)
        merged = self._ensemble_merge(results)

        # 5. Cache the result
        if self.redis:
            try:
                self.redis.setex(cache_key, _CACHE_TTL, json.dumps(merged))
            except Exception:
                pass

        log.info(
            "[Ensemble] %s | sent=%.2f | risk=%d | conf=%s | catalyst=%s",
            ticker,
            merged["sentiment"],
            merged["risk_level"],
            merged["confidence"],
            merged["catalyst_type"],
        )
        return merged

    # ------------------------------------------------------------------
    @staticmethod
    def _ensemble_merge(results: list[dict]) -> dict:
        """
        Agreement rule (Plan §2.2):
          • All 3 directionally agree (all > 0 or all < 0) → HIGH confidence.
          • Otherwise → confidence = LOW, sentinel = 0.0.
        """
        sentiments = [r.get("sentiment", 0.0) for r in results]
        all_positive = all(s > 0 for s in sentiments)
        all_negative = all(s < 0 for s in sentiments)
        agreement = all_positive or all_negative

        if agreement:
            final_sentiment = float(sum(sentiments) / len(sentiments))
            confidence      = "high"
        else:
            final_sentiment = 0.0          # RL agent falls back to technicals
            confidence      = "low"

        # Use first valid non-neutral risk / catalyst_type
        best = results[0]
        for r in results:
            if r.get("risk_level", 3) != 3:
                best = r
                break

        return {
            "sentiment":     round(final_sentiment, 4),
            "risk_level":    int(best.get("risk_level", 3)),
            "catalyst_type": best.get("catalyst_type", "neutral"),
            "reasoning":     best.get("reasoning", "Ensemble analysis."),
            "confidence":    confidence,
            "model_scores":  sentiments,
        }

    # ------------------------------------------------------------------
    def analyze_batch(self, articles: list[dict]) -> list[dict]:
        """
        Process a batch of news articles.
        Each article dict must have: {text, ticker, sector?, vix?}
        """
        results = []
        for art in articles:
            score = self.analyze(
                news_text  = art.get("text", ""),
                ticker     = art.get("ticker", "UNKNOWN"),
                sector     = art.get("sector", "Technology"),
                vix_level  = art.get("vix",    20.0),
                rag_context= art.get("rag",    ""),
            )
            score["ticker"]    = art.get("ticker")
            score["timestamp"] = art.get("timestamp", time.strftime("%Y-%m-%dT%H:%M:%S"))
            results.append(score)
        return results


# ---------------------------------------------------------------------------
# Daemon mode — called by Docker container (Plan §5.2)
# ---------------------------------------------------------------------------
def _run_daemon() -> None:  # pragma: no cover
    """
    Subscribes to a Redis pub/sub channel 'finrlx:news_queue'.
    For each incoming JSON message, runs the ensemble and pushes scores.
    """
    r = _get_redis()
    if not r:
        log.error("Redis required for daemon mode. Exiting.")
        return

    ensemble = LLMEnsemble()
    pubsub   = r.pubsub()
    pubsub.subscribe("finrlx:news_queue")
    log.info("LLM Analyst daemon started. Listening on finrlx:news_queue …")

    for message in pubsub.listen():
        if message["type"] != "message":
            continue
        try:
            payload = json.loads(message["data"])
            score   = ensemble.analyze(**payload)
            r.setex(f"finrlx:score:{payload.get('ticker')}", 3600, json.dumps(score))
        except Exception as exc:
            log.error("Daemon error: %s", exc)


# ---------------------------------------------------------------------------
# CLI / daemon entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    if "--daemon" in sys.argv:
        _run_daemon()
    else:
        sample = (
            "NVIDIA reports record quarterly revenue of $22.1B, driven by "
            "unprecedented demand for AI data center GPUs. Management raises "
            "FY24 guidance by 40%. CEO Jensen Huang calls it 'the beginning of "
            "a new computing era.'"
        )
        e = LLMEnsemble()
        res = e.analyze(sample, ticker="NVDA", sector="Technology", vix_level=18.5)
        print(json.dumps(res, indent=2))
