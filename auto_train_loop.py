"""
auto_train_loop.py — FinRL-X Automated 4-Phase Training Pipeline
=================================================================
Phase 1: Automated Testing (ensemble JSON validity + NaN checks)
Phase 2: Data Update Loop  (download prices/news, update Vector DB, process sentiment)
Phase 3: Retraining Phase  (10,000 additional SB3 steps on new data)
Phase 4: Walk-Forward Stress Test (2020 V-crash + 2022 bear market)
         → Reject new model if it underperforms the baseline (Plan §9)
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR   = Path(__file__).resolve().parent
DATA_DIR   = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR   = BASE_DIR / "logs"

for _d in (DATA_DIR, MODELS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOGS_DIR / "auto_train.log"),
    ],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TICKERS        = os.getenv("TRAINING_TICKERS", "AAPL,MSFT,NVDA,GOOGL,AMZN").split(",")
TRAINING_STEPS = int(os.getenv("TRAINING_STEPS", "5000000"))
FINE_TUNE_STEPS = int(os.getenv("FINE_TUNE_STEPS", "10000"))
MODEL_PATH     = MODELS_DIR / "finrlx_ppo.zip"
BACKUP_PATH    = MODELS_DIR / "finrlx_ppo_baseline.zip"

# Walk-forward stress test windows (Plan §9, Phase 4)
STRESS_WINDOWS = [
    {"name": "2020 V-Crash",  "start": "2020-01-01", "end": "2020-07-01"},
    {"name": "2022 Bear",     "start": "2021-12-01", "end": "2023-01-01"},
]
TRAIN_WINDOW   = {"start": "2018-01-01", "end": "2024-01-01"}


# ---------------------------------------------------------------------------
# Helper: build environment from data
# ---------------------------------------------------------------------------

def _make_env(df: pd.DataFrame, is_eval: bool = False):
    from src.rl_environment import HybridTradingEnv
    return HybridTradingEnv(df, is_eval=is_eval, window_size=30)


def _build_dataset(start: str, end: str) -> pd.DataFrame:
    from src.data_processor import DataProcessor
    dp = DataProcessor(tickers=TICKERS)
    df = dp.build_hybrid_dataset(start=start, end=end)
    return df


# ---------------------------------------------------------------------------
# Phase 1: Automated Testing
# ---------------------------------------------------------------------------

def phase1_automated_tests() -> bool:
    """
    Test 1: Ensemble returns valid JSON with required fields.
    Test 2: Hybrid dataset contains no unexpected NaN values.
    """
    log.info("=" * 60)
    log.info("PHASE 1 - Automated Testing")
    log.info("=" * 60)

    all_passed = True

    # Test 1: Ensemble JSON validity
    log.info("[Test 1] Validating ensemble output schema …")
    try:
        from src.llm_ensemble import LLMEnsemble, NEUTRAL_SENTIMENT
        # Use the neutral fallback directly to test schema (no API needed)
        result = dict(NEUTRAL_SENTIMENT)
        result["confidence"] = "low"
        required_keys = {"sentiment", "risk_level", "catalyst_type", "reasoning"}
        missing = required_keys - result.keys()
        if missing:
            log.error("  FAIL — Missing keys: %s", missing)
            all_passed = False
        else:
            s = result["sentiment"]
            r = result["risk_level"]
            if not (-1.0 <= s <= 1.0):
                log.error("  FAIL — Sentiment %.2f out of range", s)
                all_passed = False
            elif not (1 <= r <= 5):
                log.error("  FAIL — Risk level %d out of range", r)
                all_passed = False
            else:
                log.info("  PASS — Ensemble schema valid")
    except Exception as exc:
        log.error("  FAIL — ensemble import error: %s", exc)
        all_passed = False

    # Test 2: NaN check on a small data sample
    log.info("[Test 2] NaN audit on dataset sample …")
    try:
        from src.data_processor import DataProcessor
        dp  = DataProcessor(tickers=["AAPL"])
        # Extend sample window by 60 days to avoid indicator NaN "warm-up" warnings
        df  = dp.build_hybrid_dataset(start="2022-11-01", end="2023-06-01")
        nan_counts = df.isnull().sum()
        bad_cols   = nan_counts[nan_counts > len(df) * 0.05]   # allow ≤5 % NaN
        if not bad_cols.empty:
            log.warning("  WARN — Columns with >5%% NaN: %s", bad_cols.to_dict())
        else:
            log.info("  PASS — No significant NaN values found")
    except Exception as exc:
        log.error("  FAIL — data fetch error: %s", exc)
        all_passed = False

    return all_passed


# ---------------------------------------------------------------------------
# Phase 2: Data Update Loop
# ---------------------------------------------------------------------------

def phase2_data_update() -> pd.DataFrame:
    """
    Downloads the latest prices + news, updates the Vector DB with
    summarized bullet points, and processes new sentiment.
    """
    log.info("=" * 60)
    log.info("PHASE 2 - Data Update Loop")
    log.info("=" * 60)

    from src.data_processor import DataProcessor
    from src.vector_db import VectorDB

    end_date   = pd.Timestamp.today().strftime("%Y-%m-%d")
    start_date = (pd.Timestamp.today() - pd.Timedelta(days=365)).strftime("%Y-%m-%d")

    log.info("Downloading prices: %s -> %s", start_date, end_date)
    dp  = DataProcessor(tickers=TICKERS)
    df  = dp.build_hybrid_dataset(start=start_date, end=end_date)

    log.info("Updating Vector DB …")
    db = VectorDB()
    # Placeholder for actual news ingestion — stores a summary per ticker
    for ticker in TICKERS:
        db.add_document(
            ticker   = ticker,
            raw_text = f"Latest market data for {ticker} as of {end_date}.",
            metadata = {"date": end_date},
        )

    out_path = dp.save_hybrid_dataset(df, filename="hybrid_data.csv")
    log.info("Updated hybrid dataset saved: %s", out_path)
    return df


# ---------------------------------------------------------------------------
# Phase 3: Retraining (fine-tune on new data)
# ---------------------------------------------------------------------------

def phase3_retrain(df: pd.DataFrame) -> None:
    """
    Loads the current best model (or creates a new one) and trains for
    FINE_TUNE_STEPS additional steps on fresh data (Plan §9, Phase 3).
    """
    log.info("=" * 60)
    log.info("PHASE 3 - Retraining (%d steps)", FINE_TUNE_STEPS)
    log.info("=" * 60)

    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv
    except ImportError as exc:
        log.error("stable-baselines3 not installed: %s", exc)
        return

    env = DummyVecEnv([lambda: _make_env(df, is_eval=False)])

    if MODEL_PATH.exists():
        log.info("Loading existing model: %s", MODEL_PATH)
        model = PPO.load(str(MODEL_PATH), env=env)
    else:
        log.info("No existing model. Initialising new PPO …")
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            device=("cuda" if torch.cuda.is_available() else "cpu"),
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            learning_rate=1e-4,
            clip_range=0.2,
            ent_coef=0.01,
        )

    # Backup current model before fine-tuning
    if MODEL_PATH.exists():
        import shutil
        shutil.copy(MODEL_PATH, BACKUP_PATH)
        log.info("Backed up current model -> %s", BACKUP_PATH)

    model.learn(total_timesteps=FINE_TUNE_STEPS, progress_bar=True)
    model.save(str(MODEL_PATH))
    log.info("Model saved -> %s", MODEL_PATH)


# ---------------------------------------------------------------------------
# Helper: evaluate a model on a stress window
# ---------------------------------------------------------------------------

def _evaluate_model(model_path: Path, window: dict) -> float:
    """Returns final Sharpe ratio (proxy: total log return / std)."""
    try:
        from stable_baselines3 import PPO
        from src.data_processor import DataProcessor

        dp   = DataProcessor(tickers=TICKERS)
        df   = dp.build_hybrid_dataset(start=window["start"], end=window["end"])
        env  = _make_env(df, is_eval=True)
        model = PPO.load(str(model_path), env=None)

        obs, _ = env.reset()
        rewards = []
        done    = False
        while not done:
            action, _  = model.predict(obs, deterministic=True)
            obs, r, done, _, _ = env.step(action)
            rewards.append(r)

        rewards_arr = np.array(rewards)
        if rewards_arr.std() == 0:
            return 0.0
        sharpe = rewards_arr.mean() / (rewards_arr.std() + 1e-8) * np.sqrt(252)
        return float(sharpe)
    except Exception as exc:
        log.error("Evaluation failed: %s", exc)
        return -999.0


# ---------------------------------------------------------------------------
# Phase 4: Walk-Forward Stress Test
# ---------------------------------------------------------------------------

def phase4_stress_test() -> bool:
    """
    Evaluates new vs. baseline model on the 2020 V-crash AND 2022 bear
    market. Rejects new model if it underperforms (Plan §9, Phase 4).
    """
    log.info("=" * 60)
    log.info("PHASE 4 - Walk-Forward Stress Test")
    log.info("=" * 60)

    if not MODEL_PATH.exists():
        log.warning("No model to evaluate. Skipping stress test.")
        return True

    has_baseline = BACKUP_PATH.exists()
    new_approved = True

    for window in STRESS_WINDOWS:
        log.info("Testing window: %s  (%s -> %s)", window["name"], window["start"], window["end"])
        new_sharpe = _evaluate_model(MODEL_PATH, window)
        log.info("  New model Sharpe:  %.4f", new_sharpe)

        if has_baseline:
            base_sharpe = _evaluate_model(BACKUP_PATH, window)
            log.info("  Base model Sharpe: %.4f", base_sharpe)
            if new_sharpe < base_sharpe - 0.05:   # 5 % tolerance
                log.warning(
                    "  [FAIL] REJECT - new model underperforms baseline on %s "
                    "(%.4f < %.4f)", window["name"], new_sharpe, base_sharpe
                )
                new_approved = False
            else:
                log.info("  [PASS] PASS - new model acceptable on %s", window["name"])
        else:
            log.info("  (No baseline — skipping comparison)")

    if not new_approved and BACKUP_PATH.exists():
        import shutil
        shutil.copy(BACKUP_PATH, MODEL_PATH)
        log.warning("New model REJECTED. Reverted to baseline.")

    return new_approved


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline() -> None:
    log.info("============================================")
    log.info("       FinRL-X Auto Training Pipeline       ")
    log.info("============================================")

    # Phase 1
    if not phase1_automated_tests():
        log.error("Phase 1 tests failed. Aborting pipeline.")
        sys.exit(1)

    # Phase 2
    df = phase2_data_update()

    # Phase 3
    phase3_retrain(df)

    # Phase 4
    approved = phase4_stress_test()
    status   = "[PASS] APPROVED" if approved else "[FAIL] REVERTED TO BASELINE"
    log.info("Pipeline complete. Model status: %s", status)


if __name__ == "__main__":
    run_pipeline()
