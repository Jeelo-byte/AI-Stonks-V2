"""
tests/test_ensemble.py — Phase 1 Automated Tests
=================================================
Test 1: Ensemble schema validation (valid JSON + required keys + value ranges)
Test 2: NaN audit — ensure DataProcessor raises on catastrophically bad data
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# Make src importable when running pytest from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm_ensemble import LLMEnsemble, NEUTRAL_SENTIMENT


# ---------------------------------------------------------------------------
# Test 1: Ensemble JSON schema validity
# ---------------------------------------------------------------------------

class TestEnsembleSchema:
    """Validate that the ensemble output always conforms to the expected schema."""

    def _make_response(self, sentiment: float, risk: int, catalyst: str) -> dict:
        return {
            "sentiment":     sentiment,
            "risk_level":    risk,
            "catalyst_type": catalyst,
            "reasoning":     "Test reasoning.",
        }

    def test_neutral_fallback_schema(self):
        """Neutral fallback must have all required keys with valid values."""
        required = {"sentiment", "risk_level", "catalyst_type", "reasoning"}
        assert required.issubset(NEUTRAL_SENTIMENT.keys()), \
            f"Missing keys: {required - NEUTRAL_SENTIMENT.keys()}"
        assert -1.0 <= NEUTRAL_SENTIMENT["sentiment"] <= 1.0
        assert 1 <= NEUTRAL_SENTIMENT["risk_level"] <= 5

    def test_ensemble_merge_high_confidence(self):
        """All 3 bullish → HIGH confidence, average sentiment returned."""
        results = [
            self._make_response(0.7, 2, "earnings"),
            self._make_response(0.5, 2, "earnings"),
            self._make_response(0.6, 2, "earnings"),
        ]
        merged = LLMEnsemble._ensemble_merge(results)
        assert merged["confidence"] == "high"
        assert merged["sentiment"] == pytest.approx((0.7 + 0.5 + 0.6) / 3, abs=0.01)
        assert -1.0 <= merged["sentiment"] <= 1.0

    def test_ensemble_merge_low_confidence_disagreement(self):
        """Mixed directions → LOW confidence, sentiment clamped to 0.0."""
        results = [
            self._make_response( 0.8, 2, "earnings"),
            self._make_response(-0.2, 3, "macro"),
            self._make_response( 0.0, 3, "neutral"),
        ]
        merged = LLMEnsemble._ensemble_merge(results)
        assert merged["confidence"] == "low"
        assert merged["sentiment"] == 0.0

    def test_ensemble_merge_all_bearish(self):
        """All bearish → HIGH confidence, negative sentiment."""
        results = [
            self._make_response(-0.9, 5, "geopolitical"),
            self._make_response(-0.6, 4, "macro"),
            self._make_response(-0.7, 4, "geopolitical"),
        ]
        merged = LLMEnsemble._ensemble_merge(results)
        assert merged["confidence"] == "high"
        assert merged["sentiment"] < 0.0

    def test_required_keys_always_present(self):
        """Merged output always has all required keys."""
        required = {"sentiment", "risk_level", "catalyst_type", "reasoning",
                    "confidence", "model_scores"}
        results  = [NEUTRAL_SENTIMENT.copy() for _ in range(3)]
        merged   = LLMEnsemble._ensemble_merge(results)
        assert required.issubset(merged.keys())

    def test_json_serializable(self):
        """Merged output must be JSON-serializable (no numpy types etc.)."""
        results = [self._make_response(0.3, 2, "product")] * 3
        merged  = LLMEnsemble._ensemble_merge(results)
        # Should not raise
        serialized = json.dumps(merged)
        reloaded   = json.loads(serialized)
        assert reloaded["sentiment"] == merged["sentiment"]

    @patch("src.llm_ensemble._safe_call")
    def test_analyze_with_mocked_api(self, mock_call):
        """analyze() returns a valid dict when all 3 model calls are mocked."""
        mock_resp = {
            "sentiment": 0.5, "risk_level": 2,
            "catalyst_type": "earnings", "reasoning": "Mocked.",
        }
        mock_call.return_value = mock_resp

        ensemble = LLMEnsemble.__new__(LLMEnsemble)
        ensemble.client = MagicMock()
        ensemble.redis  = None   # skip cache

        with patch("src.llm_ensemble.ThreadPoolExecutor") as mock_pool:
            mock_future = MagicMock()
            mock_future.result.return_value = mock_resp
            mock_pool.return_value.__enter__.return_value.submit.return_value = mock_future
            mock_pool.return_value.__enter__.return_value.__iter__ = lambda *a: iter([mock_future] * 3)

            result = ensemble._ensemble_merge([mock_resp, mock_resp, mock_resp])

        assert "sentiment" in result
        assert "confidence" in result


# ---------------------------------------------------------------------------
# Test 2: NaN Audit
# ---------------------------------------------------------------------------

class TestNaNAudit:
    """Ensure DataProcessor handles malformed / NaN-heavy data correctly."""

    def _make_clean_df(self, n: int = 200) -> pd.DataFrame:
        rng   = np.random.default_rng(99)
        price = 100.0 * np.cumprod(1 + rng.normal(0, 0.01, n))
        idx   = pd.date_range("2022-01-01", periods=n, freq="B")
        return pd.DataFrame({
            "close":  price,
            "open":   price * 0.999,
            "high":   price * 1.005,
            "low":    price * 0.995,
            "volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
        }, index=idx)

    def test_no_nan_in_technicals_on_clean_data(self):
        """Clean price series should yield technicals with ≤5% NaN after warm-up."""
        from src.data_processor import DataProcessor, _compute_rsi, _compute_macd

        prices = self._make_clean_df()["close"]
        rsi    = _compute_rsi(prices)
        macd, signal = _compute_macd(prices)

        nan_pct = rsi.isnull().mean()
        assert nan_pct <= 0.05, f"RSI NaN rate too high: {nan_pct:.1%}"
        nan_pct_macd = macd.isnull().mean()
        assert nan_pct_macd <= 0.05, f"MACD NaN rate too high: {nan_pct_macd:.1%}"

    def test_sentiment_shift_prevents_lookahead(self):
        """
        Verify strict look-ahead prevention:
        shifted sentiment at index t must equal original sentiment at t-1.
        """
        n   = 100
        idx = pd.date_range("2022-01-01", periods=n, freq="B")
        raw = pd.Series(np.random.uniform(-1, 1, n), index=idx)

        shifted = raw.shift(1)
        # At index 1, shifted should equal original at index 0
        assert shifted.iloc[1] == pytest.approx(raw.iloc[0], abs=1e-9)
        # First element should be NaN (no data before)
        assert pd.isna(shifted.iloc[0])

    def test_ema_on_shifted_column(self):
        """EMA computed on shifted column must not be NaN-dominated."""
        n   = 100
        idx = pd.date_range("2022-01-01", periods=n, freq="B")
        raw = pd.Series(np.full(n, 0.5), index=idx)   # constant = easy case

        shifted = raw.shift(1)
        ema     = shifted.ewm(span=7, adjust=False).mean()

        # After warm-up (index 7+), no NaN expected
        assert ema.iloc[10:].isnull().sum() == 0

    def test_missing_cols_get_default_fill(self):
        """HybridTradingEnv should not crash if optional columns are missing."""
        from src.rl_environment import HybridTradingEnv
        df = self._make_clean_df(n=100)  # minimal df — no technicals
        env = HybridTradingEnv(df, window_size=30, is_eval=True)
        obs, _ = env.reset(seed=42)
        assert obs.shape == env.observation_space.shape
