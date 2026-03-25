"""
mcp_server.py — FinRL-X Model Context Protocol Server
======================================================
Implements Plan §12 Phase B:
  • FastMCP server over stdio transport.
  • Tools:
      - trigger_simulated_training()   → runs auto_train_loop.py
      - evaluate_drawdown()            → runs walk-forward stress test
  • Resources:
      - file://logs/agent_diary.csv    → lets AI read past trades
      - file://data/hybrid_data.csv   → lets AI inspect technical data

Definition of Done (Plan §12, Phase B):
  python mcp_server.py
  → prints "FinRL-X MCP Server initialized with 2 tools and 2 resources"
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger(__name__)

BASE_DIR   = Path(__file__).resolve().parent
DIARY_PATH = BASE_DIR / "logs"    / "agent_diary.csv"
HYBRID_PATH = BASE_DIR / "data"   / "hybrid_data.csv"
PYTHON     = sys.executable       # same venv interpreter

# ---------------------------------------------------------------------------
# MCP server setup
# ---------------------------------------------------------------------------
try:
    from mcp.server.fastmcp import FastMCP
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False
    log.error(
        "mcp package not installed. Run: pip install mcp\n"
        "Server will start in demo mode (printing tool/resource definitions)."
    )


if MCP_AVAILABLE:

    mcp = FastMCP("FinRL-X Trading Agent")

    # -----------------------------------------------------------------------
    # Tool 1: trigger_simulated_training
    # -----------------------------------------------------------------------
    @mcp.tool()
    def trigger_simulated_training(fine_tune_steps: int = 10000) -> dict:
        """
        Triggers the FinRL-X automated training pipeline (Phases 1-4).

        Parameters
        ----------
        fine_tune_steps : int
            Number of additional SB3 training steps for Phase 3 (default 10,000).

        Returns
        -------
        dict with keys: success (bool), return_code (int), output (str)

        Security: only executes auto_train_loop.py inside the project folder.
        """
        script = BASE_DIR / "auto_train_loop.py"
        if not script.exists():
            return {"success": False, "return_code": -1,
                    "output": f"Script not found: {script}"}

        try:
            result = subprocess.run(
                [PYTHON, str(script)],
                capture_output=True,
                text=True,
                timeout=3600,   # max 1 hour
                cwd=str(BASE_DIR),
            )
            success = result.returncode == 0
            return {
                "success":     success,
                "return_code": result.returncode,
                "output":      (result.stdout + result.stderr)[-2000:],  # last 2k chars
            }
        except subprocess.TimeoutExpired:
            return {"success": False, "return_code": -1, "output": "Training timed out."}
        except Exception as exc:
            return {"success": False, "return_code": -1, "output": str(exc)}


    # -----------------------------------------------------------------------
    # Tool 2: evaluate_drawdown
    # -----------------------------------------------------------------------
    @mcp.tool()
    def evaluate_drawdown(
        stress_period: str = "2020_vcrash",
    ) -> dict:
        """
        Runs the walk-forward stress test evaluation for a specific market period.

        Parameters
        ----------
        stress_period : str
            One of "2020_vcrash" (Jan-Jul 2020) or "2022_bear" (Dec 2021 - Jan 2023).

        Returns
        -------
        dict with keys: period, sharpe (float), max_drawdown (float), passed (bool)

        Security: only invokes the internal evaluation function, no external scripts.
        """
        WINDOWS = {
            "2020_vcrash": {"name": "2020 V-Crash",  "start": "2020-01-01", "end": "2020-07-01"},
            "2022_bear":   {"name": "2022 Bear",      "start": "2021-12-01", "end": "2023-01-01"},
        }
        window = WINDOWS.get(stress_period)
        if not window:
            return {"error": f"Unknown stress_period: {stress_period}. Choose from {list(WINDOWS)}"}

        try:
            # Inline evaluation (avoids spawning a subprocess)
            import numpy as np
            from stable_baselines3 import PPO
            from src.data_processor import DataProcessor
            from src.rl_environment import HybridTradingEnv
            import os

            tickers = os.getenv("TRAINING_TICKERS", "AAPL,MSFT,NVDA").split(",")
            model_path = BASE_DIR / "models" / "finrlx_ppo.zip"

            if not model_path.exists():
                return {"error": "No trained model found. Run trigger_simulated_training first."}

            dp  = DataProcessor(tickers=tickers)
            df  = dp.build_hybrid_dataset(start=window["start"], end=window["end"])
            env = HybridTradingEnv(df, is_eval=True, window_size=30)
            mod = PPO.load(str(model_path))

            obs, _ = env.reset()
            rewards, values = [], []
            done = False
            while not done:
                action, _ = mod.predict(obs, deterministic=True)
                obs, r, done, _, info = env.step(action)
                rewards.append(r)
                values.append(info.get("portfolio_value", 100000))

            r_arr  = np.array(rewards)
            sharpe = (r_arr.mean() / (r_arr.std() + 1e-8)) * np.sqrt(252)
            v_arr  = np.array(values)
            peak   = np.maximum.accumulate(v_arr)
            dd     = (v_arr - peak) / (peak + 1e-8)
            max_dd = float(dd.min())

            return {
                "period":       window["name"],
                "sharpe":       round(float(sharpe), 4),
                "max_drawdown": round(max_dd * 100, 2),  # %
                "passed":       sharpe > 0,
            }
        except Exception as exc:
            return {"error": str(exc)}


    # -----------------------------------------------------------------------
    # Resource 1: Agent Diary
    # -----------------------------------------------------------------------
    @mcp.resource("file://logs/agent_diary.csv")
    def agent_diary_resource() -> str:
        """
        Returns the contents of the Agent Diary CSV so the AI can analyse
        past trades and explain performance (Plan §12, Phase B, Resource 1).
        """
        if not DIARY_PATH.exists():
            return "Agent diary is empty. Run paper_trading_sim.py to generate entries."
        try:
            return DIARY_PATH.read_text(encoding="utf-8")
        except Exception as exc:
            return f"Error reading diary: {exc}"


    # -----------------------------------------------------------------------
    # Resource 2: Hybrid Dataset
    # -----------------------------------------------------------------------
    @mcp.resource("file://data/hybrid_data.csv")
    def hybrid_data_resource() -> str:
        """
        Returns the last 500 rows of the hybrid dataset (OHLCV + technicals
        + sentiment) so the AI can inspect market signals (Plan §12, Phase B,
        Resource 2).
        """
        if not HYBRID_PATH.exists():
            return "Hybrid dataset not found. Run auto_train_loop.py to generate it."
        try:
            import pandas as pd
            df   = pd.read_csv(str(HYBRID_PATH), index_col=0)
            tail = df.tail(500)
            return tail.to_csv()
        except Exception as exc:
            return f"Error reading hybrid_data.csv: {exc}"


# ---------------------------------------------------------------------------
# Fallback demo mode (no mcp package)
# ---------------------------------------------------------------------------

def _demo_mode() -> None:
    """Prints tool/resource definitions if mcp is not installed."""
    print("\n╔════════════════════════════════════════════╗")
    print("║   FinRL-X MCP Server  (DEMO MODE — no mcp)║")
    print("╚════════════════════════════════════════════╝")
    print("\n📦 Tools defined:")
    print("  1. trigger_simulated_training(fine_tune_steps=10000)")
    print("  2. evaluate_drawdown(stress_period='2020_vcrash'|'2022_bear')")
    print("\n📂 Resources defined:")
    print("  • file://logs/agent_diary.csv")
    print("  • file://data/hybrid_data.csv")
    print("\nInstall mcp:  pip install mcp")


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if MCP_AVAILABLE:
        tools     = 2
        resources = 2
        print(f"FinRL-X MCP Server initialized with {tools} tools and {resources} resources")
        print(f"Transport: stdio  |  Project: {BASE_DIR}")
        mcp.run(transport="stdio")
    else:
        _demo_mode()
