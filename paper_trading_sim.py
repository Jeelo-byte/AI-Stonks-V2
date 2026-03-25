"""
paper_trading_sim.py — FinRL-X Paper Trading Simulation
========================================================
• Connects to Alpaca Paper Trading API (Plan §6).
• Each step writes a row to the "Agent Diary" CSV (Plan §6):
    [Timestamp, Ticker, Agent_Raw_Action, Ensemble_Sentiment,
     LLM_Reasoning, Modulated_Final_Action]
• Runs until keyboard interrupt or session ends.
"""

from __future__ import annotations

import csv
import logging
import os
import sys
import time
from datetime import datetime, UTC
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

BASE_DIR  = Path(__file__).resolve().parent
LOGS_DIR  = BASE_DIR / "logs"
DATA_DIR  = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

DIARY_PATH = LOGS_DIR / "agent_diary.csv"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

TICKERS        = os.getenv("TRAINING_TICKERS", "AAPL,MSFT,NVDA").split(",")
ALPACA_API_KEY = os.getenv("ALPACA_API_KEY", "")
ALPACA_SECRET  = os.getenv("ALPACA_SECRET_KEY", "")
ALPACA_URL     = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

# ---------------------------------------------------------------------------
# Agent Diary
# ---------------------------------------------------------------------------

DIARY_HEADERS = [
    "Timestamp", "Ticker", "Agent_Raw_Action",
    "Ensemble_Sentiment", "LLM_Reasoning", "Modulated_Final_Action",
    "Portfolio_Value", "Price",
]


def _init_diary() -> None:
    if not DIARY_PATH.exists():
        with open(DIARY_PATH, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=DIARY_HEADERS)
            writer.writeheader()
        log.info("Agent diary created: %s", DIARY_PATH)


def _write_diary_row(row: dict) -> None:
    with open(DIARY_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=DIARY_HEADERS)
        writer.writerow({k: row.get(k, "") for k in DIARY_HEADERS})


# ---------------------------------------------------------------------------
# Alpaca client (graceful degradation)
# ---------------------------------------------------------------------------

def _get_alpaca():
    try:
        from alpaca.trading.client import TradingClient
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce
        client = TradingClient(ALPACA_API_KEY, ALPACA_SECRET, paper=True)
        log.info("Alpaca Paper Trading client connected.")
        return client
    except ImportError:
        log.warning("alpaca-trade-api not installed. Running in simulation-only mode.")
        return None
    except Exception as exc:
        log.warning("Alpaca connection failed (%s). Simulation-only mode.", exc)
        return None


# ---------------------------------------------------------------------------
# PaperTradingSimulator
# ---------------------------------------------------------------------------

class PaperTradingSimulator:
    """
    Runs the trained RL agent against live (paper) market data.
    For each bar, it:
      1. Fetches live sentiment from Redis (or uses neutral fallback).
      2. Gets the RL agent's raw action.
      3. Applies action modulation.
      4. (Optionally) submits a paper order via Alpaca.
      5. Logs everything to the Agent Diary CSV.
    """

    def __init__(self, model_path: Path = MODELS_DIR / "finrlx_ppo.zip") -> None:
        self.model_path = model_path
        self.alpaca     = _get_alpaca()
        self.model      = self._load_model()
        self._init_redis()
        _init_diary()

    def _load_model(self):
        if not self.model_path.exists():
            log.warning("No trained model found at %s. Agent will act randomly.", self.model_path)
            return None
        try:
            from stable_baselines3 import PPO
            model = PPO.load(str(self.model_path))
            log.info("Model loaded: %s", self.model_path)
            return model
        except Exception as exc:
            log.error("Model load failed: %s", exc)
            return None

    def _init_redis(self) -> None:
        try:
            import redis
            self.redis = redis.from_url(
                os.getenv("REDIS_URL", "redis://localhost:6379/0"),
                socket_connect_timeout=1,
            )
            self.redis.ping()
        except Exception:
            log.warning("Redis unavailable. Sentiment will default to neutral.")
            self.redis = None

    # ------------------------------------------------------------------
    def run(self, duration_hours: float = 8.0, interval_seconds: int = 60) -> None:
        """
        Runs the simulation loop for `duration_hours` hours.
        Checks market every `interval_seconds` seconds.
        """
        log.info("Starting paper trading simulation (%.1f h, %ds interval).",
                 duration_hours, interval_seconds)

        from src.data_processor import DataProcessor
        from src.rl_environment import HybridTradingEnv, modulate_action

        end_time = time.time() + duration_hours * 3600
        dp = DataProcessor(tickers=TICKERS)

        while time.time() < end_time:
            try:
                now = datetime.now(datetime.UTC)
                for ticker in TICKERS:
                    self._process_ticker(ticker, dp, modulate_action, now)
                time.sleep(interval_seconds)
            except KeyboardInterrupt:
                log.info("Simulation stopped by user.")
                break
            except Exception as exc:
                log.error("Loop error: %s", exc)
                time.sleep(interval_seconds)

        log.info("Simulation ended. Diary: %s", DIARY_PATH)

    # ------------------------------------------------------------------
    def _process_ticker(self, ticker: str, dp, modulate_fn, now: datetime) -> None:
        """Process one ticker for the current bar."""
        # Fetch recent window (~60 days) for observation
        end   = now.strftime("%Y-%m-%d")
        start = (now - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
        df    = dp.build_hybrid_dataset(start=start, end=end)
        ticker_df = df[df["ticker"] == ticker].copy() if "ticker" in df.columns else df

        if len(ticker_df) < 30:
            log.warning("Insufficient data for %s, skipping.", ticker)
            return

        from src.rl_environment import HybridTradingEnv
        env = HybridTradingEnv(ticker_df, is_eval=True, window_size=30)
        obs, _ = env.reset()

        # Get RL action
        if self.model:
            raw_action_arr, _ = self.model.predict(obs, deterministic=True)
            raw_action = float(raw_action_arr[0])
        else:
            raw_action = float(np.random.uniform(-0.5, 0.5))

        # Get sentiment from Redis or fallback
        sentiment, reasoning = self._get_sentiment(ticker)

        # Modulate action
        mod_action = modulate_fn(raw_action, sentiment, alpha=0.5)

        # Get current price from last row
        price = float(ticker_df["close"].iloc[-1])

        # Submit paper order (if connected)
        if self.alpaca and abs(mod_action) > 0.05:
            self._submit_order(ticker, mod_action, price)

        # Write to Agent Diary
        _write_diary_row({
            "Timestamp":             now.isoformat(),
            "Ticker":                ticker,
            "Agent_Raw_Action":      f"{raw_action:.4f}",
            "Ensemble_Sentiment":    f"{sentiment:.4f}",
            "LLM_Reasoning":         reasoning,
            "Modulated_Final_Action": f"{mod_action:.4f}",
            "Portfolio_Value":       "live",
            "Price":                 f"{price:.2f}",
        })
        log.info("  %s | raw=%.3f | sent=%.3f | mod=%.3f | price=$%.2f",
                 ticker, raw_action, sentiment, mod_action, price)

    def _get_sentiment(self, ticker: str) -> tuple[float, str]:
        """Pull latest sentiment from Redis, or return neutral."""
        if self.redis:
            try:
                import json
                data = self.redis.get(f"finrlx:score:{ticker}")
                if data:
                    d = json.loads(data)
                    return float(d.get("sentiment", 0.0)), d.get("reasoning", "")
            except Exception:
                pass
        return 0.0, "No sentiment available (neutral fallback)."

    def _submit_order(self, ticker: str, weight: float, price: float) -> None:
        """Submits a fractional-share paper order via Alpaca."""
        try:
            from alpaca.trading.requests import MarketOrderRequest
            from alpaca.trading.enums import OrderSide, TimeInForce
            account  = self.alpaca.get_account()
            cash     = float(account.cash)
            notional = abs(weight) * cash * 0.1   # max 10 % of cash per trade

            if notional < 1.0:
                return

            order = MarketOrderRequest(
                symbol     = ticker,
                notional   = round(notional, 2),
                side       = OrderSide.BUY if weight > 0 else OrderSide.SELL,
                time_in_force = TimeInForce.DAY,
            )
            self.alpaca.submit_order(order_data=order)
            log.info("Order submitted: %s %s $%.2f", ticker,
                     "BUY" if weight > 0 else "SELL", notional)
        except Exception as exc:
            log.warning("Order submission failed: %s", exc)


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    hours    = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
    interval = int(sys.argv[2])   if len(sys.argv) > 2 else 60
    sim = PaperTradingSimulator()
    sim.run(duration_hours=hours, interval_seconds=interval)
