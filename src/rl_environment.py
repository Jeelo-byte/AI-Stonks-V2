"""
rl_environment.py — FinRL-X Hybrid Trading Environment
=======================================================
Gymnasium environment implementing the full Hybrid Analyst-Trader architecture.

State vector (Plan §4.1):
  S_t = [B_t, P_t, VIX_t, Tech_t, Ψ_t, EMA(Ψ_t), Ω_t, W_t]

Action modulation (Plan §4.2):
  - RL raw action scaled by LLM sentiment direction.
  - Directional alignment amplifies; disagreement dampens (never reverses).

Reward (Plan §4.3):
  R_t = (V_t - V_{t-1}) / max(V_{t-1}, 1e-8)
        - λ_risk * |W_t| * max(0, Ω_t - 3)
        - λ_turnover * Σ|W_t - W_{t-1}|

Device detection (Plan §11):
  CUDA → MPS (Apple Silicon) → CPU
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Device detection (Plan §11)
# ---------------------------------------------------------------------------

def _get_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"

DEVICE = _get_device()
log.info("RL environment using device: %s", DEVICE)


# ---------------------------------------------------------------------------
# Action Modulation (Plan §4.2)
# ---------------------------------------------------------------------------

def modulate_action(a_raw: float, sentiment: float, alpha: float = 0.5) -> float:
    """
    Adjusts the RL agent's raw action using the LLM sentiment signal.

    Amplify when RL and LLM agree; dampen when they disagree.
    Crucially: never flip the sign (no accidental direction reversal).
    """
    if (a_raw > 0 and sentiment > 0) or (a_raw < 0 and sentiment < 0):
        # Agreement → amplify (clamped to ±1)
        return float(max(min(a_raw * (1.0 + alpha * abs(sentiment)), 1.0), -1.0))
    else:
        # Disagreement → dampen, but never cross zero
        multiplier = max(0.0, 1.0 - alpha * abs(sentiment))
        return float(a_raw * multiplier)


# ---------------------------------------------------------------------------
# HybridTradingEnv
# ---------------------------------------------------------------------------

class HybridTradingEnv(gym.Env):
    """
    Single-asset hybrid trading environment.

    Parameters
    ----------
    df : pd.DataFrame
        Output of DataProcessor.build_hybrid_dataset().
        Required columns: close, rsi, macd, macd_signal, bb_upper, bb_mid,
        bb_lower, atr, ema_20, ema_50, close_norm, volume_norm, vix,
        sentiment, sentiment_ema, risk_level.
    initial_balance : float
        Starting cash for the simulation.
    transaction_cost_pct : float
        Simulated round-trip trading fee (default 0.1 %).
    lambda_risk : float
        Coefficient for LLM-driven exposure penalty.
    lambda_turnover : float
        Coefficient for turnover / slippage penalty.
    alpha_modulation : float
        Strength of sentiment modulation (Plan §4.2).
    is_eval : bool
        If True, use the FULL dataset (backtesting). If False, use a random
        training window (augmentation).
    window_size : int
        Number of past time-steps fed into the observation vector.
    """

    metadata = {"render_modes": ["human"]}

    # Features that compose the observation per timestep
    _FEATURE_COLS = [
        "close_norm", "volume_norm",
        "rsi", "macd", "macd_signal", "macd_hist",
        "bb_upper", "bb_mid", "bb_lower", "atr",
        "ema_20", "ema_50", "vix",
        "sentiment", "sentiment_ema", "risk_level",
    ]

    def __init__(
        self,
        df:                   pd.DataFrame,
        initial_balance:      float = 100_000.0,
        transaction_cost_pct: float = 0.001,
        lambda_risk:          float = 0.02,
        lambda_turnover:      float = 0.001,
        alpha_modulation:     float = 0.5,
        is_eval:              bool  = False,
        window_size:          int   = 30,
    ) -> None:
        super().__init__()

        self.df                   = df.reset_index(drop=True)
        self.initial_balance      = float(initial_balance)
        self.transaction_cost_pct = float(transaction_cost_pct)
        self.lambda_risk          = float(lambda_risk)
        self.lambda_turnover      = float(lambda_turnover)
        self.alpha                = float(alpha_modulation)
        self.is_eval              = is_eval
        self.window_size          = int(window_size)

        # Validate columns & fill defaults
        self._validate_and_fill_df()

        # Flatten feature matrix for fast indexing
        self._features: np.ndarray = self.df[self._FEATURE_COLS].values.astype(np.float32)
        self._prices:   np.ndarray = self.df["close"].values.astype(np.float32)

        # Observation size:  window of features + [balance_norm, position_weight]
        n_features   = len(self._FEATURE_COLS)
        obs_size     = self.window_size * n_features + 2
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32
        )

        # Action: continuous in [-1, 1] → target portfolio weight
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )

        # Episode state (initialised in reset())
        self._current_step: int   = 0
        self._balance:      float = self.initial_balance
        self._position:     float = 0.0   # current portfolio weight ∈ [-1, 1]
        self._portfolio_value: float = self.initial_balance
        self._prev_value:     float = self.initial_balance

    # ------------------------------------------------------------------
    # Gym Interface
    # ------------------------------------------------------------------

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        max_start = len(self.df) - self.window_size - 1

        if self.is_eval or max_start <= self.window_size:
            self._current_step = self.window_size
        else:
            rng = np.random.default_rng(seed)
            self._current_step = int(rng.integers(self.window_size, max_start))

        self._balance         = self.initial_balance
        self._position        = 0.0
        self._portfolio_value = self.initial_balance
        self._prev_value      = self.initial_balance

        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        raw_action = float(np.clip(action[0], -1.0, 1.0))

        # --- Sentiment modulation (Plan §4.2) ---
        sentiment  = float(self._features[self._current_step, self._FEATURE_COLS.index("sentiment")])
        risk_level = float(self._features[self._current_step, self._FEATURE_COLS.index("risk_level")])
        mod_action = modulate_action(raw_action, sentiment, self.alpha)

        # --- Execute trade ---
        prev_position = self._position
        self._position = mod_action

        price      = float(self._prices[self._current_step])
        prev_price = float(self._prices[self._current_step - 1]) if self._current_step > 0 else price

        price_return     = (price - prev_price) / (prev_price + 1e-8)
        self._prev_value = self._portfolio_value

        # Portfolio P&L
        gross_return     = self._position * price_return
        turnover         = abs(self._position - prev_position)
        trade_cost       = turnover * self.transaction_cost_pct
        self._portfolio_value *= (1.0 + gross_return - trade_cost)

        # --- Reward function (Plan §4.3) ---
        pct_return    = (self._portfolio_value - self._prev_value) / max(self._prev_value, 1e-8)
        # Stability: Clip return-based reward to prevent gradient explosion (Plan §4.3 Addendum)
        pct_return    = float(np.clip(pct_return, -10.0, 10.0))
        
        exposure_pen  = abs(self._position) * max(0.0, risk_level - 3.0)
        turnover_pen  = self.lambda_turnover * turnover
        reward        = pct_return - self.lambda_risk * exposure_pen - turnover_pen

        self._current_step += 1
        done              = self._current_step >= len(self.df) - 1
        truncated         = False

        info = {
            "portfolio_value": self._portfolio_value,
            "position":        self._position,
            "raw_action":      raw_action,
            "mod_action":      mod_action,
            "sentiment":       sentiment,
            "risk_level":      risk_level,
            "price":           price,
            "reward":          reward,
        }
        return self._get_obs(), float(reward), done, truncated, info

    def render(self, mode: str = "human") -> None:
        print(
            f"Step {self._current_step:5d} | "
            f"Portfolio: ${self._portfolio_value:,.2f} | "
            f"Position: {self._position:+.3f}"
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        start = self._current_step - self.window_size
        end   = self._current_step
        window = self._features[start:end].flatten()  # (window_size * n_features,)

        balance_norm = np.array(
            [self._portfolio_value / self.initial_balance, self._position],
            dtype=np.float32,
        )
        return np.concatenate([window, balance_norm])

    def _validate_and_fill_df(self) -> None:
        """Ensure required columns exist; fill missing ones with safe defaults."""
        defaults = {
            "close": 100.0, "volume": 1e6, "rsi": 50.0, "macd": 0.0,
            "macd_signal": 0.0, "macd_hist": 0.0, "bb_upper": 105.0,
            "bb_mid": 100.0, "bb_lower": 95.0, "atr": 1.0, "ema_20": 100.0,
            "ema_50": 100.0, "close_norm": 1.0, "volume_norm": 1.0,
            "vix": 20.0, "sentiment": 0.0, "sentiment_ema": 0.0,
            "risk_level": 3.0,
        }
        for col, default in defaults.items():
            if col not in self.df.columns:
                log.warning("Column '%s' missing — filling with %.1f", col, default)
                self.df[col] = default
        self.df.ffill(inplace=True)
        self.df.fillna(0.0, inplace=True)


# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    n = 500
    dates = pd.date_range("2022-01-01", periods=n, freq="B")
    rng   = np.random.default_rng(42)
    price = 100.0 * np.cumprod(1 + rng.normal(0.0002, 0.01, n))

    dummy = pd.DataFrame({"close": price}, index=dates)
    dummy["open"] = dummy["close"] * 0.999
    dummy["high"] = dummy["close"] * 1.005
    dummy["low"]  = dummy["close"] * 0.995
    dummy["volume"] = rng.integers(1_000_000, 5_000_000, n)

    env  = HybridTradingEnv(dummy, window_size=30, is_eval=True)
    obs, _ = env.reset(seed=0)
    print(f"obs shape : {obs.shape}")
    print(f"obs space : {env.observation_space.shape}")

    for _ in range(10):
        action = env.action_space.sample()
        obs, reward, done, _, info = env.step(action)
        env.render()
        if done:
            break

    print(f"\nFinal portfolio value: ${info['portfolio_value']:,.2f}")
    print("Smoke test PASSED ✓")
