"""
tests/test_rl_env.py — RL Environment Integration Tests
========================================================
• Instantiate HybridTradingEnv with synthetic data.
• Assert reset() returns the correct observation shape.
• Step through 5 random actions; assert no crash and reward is float.
• Verify action modulation logic.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rl_environment import HybridTradingEnv, modulate_action


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_synthetic_df(n: int = 250) -> pd.DataFrame:
    """Returns a minimal DataFrame that satisfies HybridTradingEnv requirements."""
    rng   = np.random.default_rng(42)
    price = 100.0 * np.cumprod(1 + rng.normal(0.0003, 0.012, n))
    idx   = pd.date_range("2022-01-01", periods=n, freq="B")
    return pd.DataFrame({
        "close":  price,
        "open":   price * 0.999,
        "high":   price * 1.005,
        "low":    price * 0.995,
        "volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
    }, index=idx)


@pytest.fixture
def env():
    df = _make_synthetic_df(250)
    return HybridTradingEnv(df, window_size=30, is_eval=True)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestHybridTradingEnv:

    def test_observation_space_shape(self, env):
        """reset() must return obs that exactly matches observation_space.shape."""
        obs, info = env.reset(seed=0)
        assert obs.shape == env.observation_space.shape, (
            f"Obs shape {obs.shape} ≠ space {env.observation_space.shape}"
        )

    def test_observation_dtype(self, env):
        """Observation must be float32."""
        obs, _ = env.reset(seed=0)
        assert obs.dtype == np.float32

    def test_step_returns_correct_types(self, env):
        """Step should return (obs, float, bool, bool, dict)."""
        env.reset(seed=1)
        action = np.array([0.3], dtype=np.float32)
        obs, reward, done, truncated, info = env.step(action)

        assert obs.shape == env.observation_space.shape
        assert isinstance(reward, float),     f"reward type: {type(reward)}"
        assert isinstance(done, bool),        f"done type: {type(done)}"
        assert isinstance(truncated, bool),   f"truncated type: {type(truncated)}"
        assert isinstance(info, dict)

    def test_five_random_steps_no_crash(self, env):
        """Five random steps must not crash and rewards must be finite."""
        obs, _ = env.reset(seed=2)
        for _ in range(5):
            action = env.action_space.sample()
            obs, reward, done, _, info = env.step(action)
            assert np.isfinite(reward), f"Non-finite reward: {reward}"
            if done:
                break

    def test_full_episode_completes(self, env):
        """A deterministic full episode should complete without raising."""
        obs, _ = env.reset(seed=3)
        done = False
        steps = 0
        while not done:
            action = np.array([0.0], dtype=np.float32)  # always HOLD
            obs, reward, done, _, info = env.step(action)
            steps += 1
            assert steps < 10_000, "Episode did not terminate!"

        assert steps > 0
        assert "portfolio_value" in info

    def test_portfolio_value_is_positive(self, env):
        """Portfolio value must never go negative (epsilon guard in reward)."""
        obs, _ = env.reset(seed=4)
        done   = False
        while not done:
            action = env.action_space.sample()
            obs, reward, done, _, info = env.step(action)
            assert info["portfolio_value"] > 0, \
                f"Portfolio went to zero or negative: {info['portfolio_value']}"

    def test_reset_reinitialises_state(self, env):
        """After reset(), portfolio value should return to initial balance."""
        env.reset(seed=5)
        for _ in range(20):
            env.step(env.action_space.sample())

        obs, _ = env.reset(seed=5)
        assert env._portfolio_value == pytest.approx(env.initial_balance, rel=1e-6)

    def test_action_space_bounds(self, env):
        """Sampled actions should always be within [-1, 1]."""
        for _ in range(50):
            action = env.action_space.sample()
            assert -1.0 <= action[0] <= 1.0


class TestActionModulation:

    def test_agreement_amplifies_bullish(self):
        """RL bullish + LLM bullish → amplified action > raw."""
        raw     = 0.4
        sent    = 0.8
        result  = modulate_action(raw, sent, alpha=0.5)
        assert result > raw
        assert result <= 1.0

    def test_agreement_amplifies_bearish(self):
        """RL bearish + LLM bearish → amplified (more negative) action."""
        raw    = -0.4
        sent   = -0.8
        result = modulate_action(raw, sent, alpha=0.5)
        assert result < raw   # more negative
        assert result >= -1.0

    def test_disagreement_dampens(self):
        """RL bullish + LLM bearish → dampened action (between 0 and raw)."""
        raw    = 0.4
        sent   = -0.9
        result = modulate_action(raw, sent, alpha=0.5)
        assert 0.0 <= result <= raw

    def test_no_sign_flip_on_disagreement(self):
        """Agent is BULLISH but LLM is extremely BEARISH — must stay ≥ 0."""
        raw    = 0.3
        sent   = -1.0
        result = modulate_action(raw, sent, alpha=1.0)
        assert result >= 0.0, "Action must not flip sign!"

    def test_neutral_sentiment_no_change(self):
        """Neutral LLM sentiment (0.0) should not change the action."""
        raw    = 0.6
        result = modulate_action(raw, 0.0, alpha=0.5)
        # alpha * |0.0| = 0, so multiplier = 1 - 0 = 1 → action unchanged
        assert result == pytest.approx(raw, abs=1e-6)

    def test_clamp_at_max(self):
        """Amplified action must never exceed 1.0."""
        result = modulate_action(0.9, 1.0, alpha=2.0)
        assert result <= 1.0

    def test_clamp_at_min(self):
        """Amplified bearish action must never go below -1.0."""
        result = modulate_action(-0.9, -1.0, alpha=2.0)
        assert result >= -1.0
