"""
terminal_dashboard.py — FinRL-X Interactive CLI Dashboard
==========================================================
4-quadrant Textual + Rich dashboard (Plan §10):

  ┌─────────────────────┬──────────────────────────┐
  │  Header / Ticker    │  LLM Analyst Feed        │
  │  Tape               │  (colour-coded reasoning) │
  ├─────────────────────┼──────────────────────────┤
  │  RL Execution Log   │  Live ASCII Price Chart   │
  └─────────────────────┴──────────────────────────┘

Run:  python terminal_dashboard.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

BASE_DIR   = Path(__file__).resolve().parent
LOGS_DIR   = BASE_DIR / "logs"
DIARY_PATH = LOGS_DIR / "agent_diary.csv"
LOGS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Rich / Textual imports
# ---------------------------------------------------------------------------
try:
    from rich.text import Text
    from textual.app import App, ComposeResult
    from textual.widgets import (
        Header, Footer, Static, DataTable, RichLog, Placeholder,
    )
    from textual.containers import Horizontal, Vertical
    from textual import work
    TEXTUAL_AVAILABLE = True
except ImportError:
    TEXTUAL_AVAILABLE = False


# ---------------------------------------------------------------------------
# ASCII Sparkline Chart
# ---------------------------------------------------------------------------

def _sparkline(values: list[float], width: int = 40) -> str:
    """Renders a single-line ASCII price chart using block characters."""
    if not values:
        return "─" * width
    blocks = " ▁▂▃▄▅▆▇█"
    lo, hi = min(values), max(values)
    span   = hi - lo or 1.0
    chars  = [blocks[int((v - lo) / span * (len(blocks) - 1))] for v in values[-width:]]
    return "".join(chars)


# ---------------------------------------------------------------------------
# Helper: read last N diary rows
# ---------------------------------------------------------------------------

def _read_diary(n: int = 20) -> list[dict]:
    if not DIARY_PATH.exists():
        return []
    try:
        with open(DIARY_PATH, newline="") as f:
            rows = list(csv.DictReader(f))
        return rows[-n:]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Textual Widgets
# ---------------------------------------------------------------------------

if TEXTUAL_AVAILABLE:

    class TickerTape(Static):
        """Header / Ticker Tape — scrolls latest prices from Redis/fallback."""

        DEFAULT_CSS = """
        TickerTape {
            height: 3;
            background: #0d1117;
            color: #58a6ff;
            border: solid #30363d;
            text-align: center;
        }
        """

        def on_mount(self) -> None:
            self.set_interval(5, self._update)
            self._update()

        def _update(self) -> None:
            tickers = os.getenv("TRAINING_TICKERS", "AAPL,MSFT,NVDA").split(",")
            parts   = []
            for t in tickers:
                price = self._fetch_price(t)
                parts.append(f"[bold cyan]{t}[/bold cyan] ${price:.2f}")
            self.update("  ║  ".join(parts))

        @staticmethod
        def _fetch_price(ticker: str) -> float:
            try:
                import redis as redis_lib
                r     = redis_lib.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"),
                                           socket_connect_timeout=1)
                data  = r.get(f"finrlx:price:{ticker}")
                if data:
                    return float(data)
            except Exception:
                pass
            # Fallback: try yfinance
            try:
                import yfinance as yf
                tk = yf.Ticker(ticker)
                return float(tk.fast_info["last_price"])
            except Exception:
                return 0.0


    class AnalystFeed(RichLog):
        """LLM Analyst Feed — colour-coded reasoning (Plan §10)."""

        DEFAULT_CSS = """
        AnalystFeed {
            height: 100%;
            background: #0d1117;
            border: solid #30363d;
        }
        """

        SENTIMENT_COLORS = {
            "high_bull":  "bold green",
            "low_bull":   "green",
            "neutral":    "yellow",
            "low_bear":   "red",
            "high_bear":  "bold red",
        }

        def on_mount(self) -> None:
            self.set_interval(10, self._update)

        def _update(self) -> None:
            rows = _read_diary(5)
            for row in rows:
                try:
                    sent = float(row.get("Ensemble_Sentiment", 0))
                    if   sent >  0.5: color, label = "bold green", "▲▲ STRONG BULL"
                    elif sent >  0.1: color, label = "green",      "▲ BULL"
                    elif sent < -0.5: color, label = "bold red",   "▼▼ STRONG BEAR"
                    elif sent < -0.1: color, label = "red",        "▼ BEAR"
                    else:             color, label = "yellow",      "─ NEUTRAL"

                    ts     = row.get("Timestamp", "?")[:19]
                    ticker = row.get("Ticker", "?")
                    reason = row.get("LLM_Reasoning", "")[:50]
                    line   = f"[{color}][{ts}] {ticker} {label}[/{color}] {reason}"
                    self.write(line)
                except Exception:
                    pass


    class RLLog(RichLog):
        """RL Execution Log — shows modulated actions and portfolio state."""

        DEFAULT_CSS = """
        RLLog {
            height: 100%;
            background: #0d1117;
            border: solid #30363d;
        }
        """

        def on_mount(self) -> None:
            self.set_interval(10, self._update)

        def _update(self) -> None:
            rows = _read_diary(5)
            for row in rows:
                try:
                    raw = float(row.get("Agent_Raw_Action", 0))
                    mod = float(row.get("Modulated_Final_Action", 0))
                    pv  = row.get("Portfolio_Value", "?")
                    ts  = row.get("Timestamp", "?")[:19]
                    t   = row.get("Ticker", "?")
                    direction = "BUY" if mod > 0 else ("SELL" if mod < 0 else "HOLD")
                    color     = "green" if mod > 0 else ("red" if mod < 0 else "yellow")
                    self.write(
                        f"[{color}][{ts}] {t} {direction} "
                        f"raw={raw:+.3f} → mod={mod:+.3f}[/{color}]  pv={pv}"
                    )
                except Exception:
                    pass


    class PriceChart(Static):
        """Live ASCII price chart (Plan §10)."""

        DEFAULT_CSS = """
        PriceChart {
            height: 100%;
            background: #0d1117;
            border: solid #30363d;
            color: #58a6ff;
            padding: 1;
        }
        """

        _history: deque = deque(maxlen=60)

        def on_mount(self) -> None:
            self._ticker = os.getenv("TRAINING_TICKERS", "AAPL").split(",")[0]
            self.set_interval(15, self._update)
            self._update()

        def _update(self) -> None:
            try:
                import yfinance as yf
                data = yf.download(self._ticker, period="5d", interval="15m",
                                   progress=False, auto_adjust=True)
                if not data.empty:
                    self._history.extend(data["Close"].tolist()[-30:])
            except Exception:
                self._history.append(self._history[-1] if self._history else 100.0)

            if not self._history:
                return

            prices = list(self._history)
            spark  = _sparkline(prices, width=38)
            lo, hi = min(prices), max(prices)
            last   = prices[-1]
            pct    = (last / prices[0] - 1) * 100 if prices[0] else 0
            color  = "green" if pct >= 0 else "red"

            content = (
                f"[bold]{self._ticker}[/bold]  "
                f"[{color}]${last:.2f}  {pct:+.2f}%[/{color}]\n"
                f"Hi: ${hi:.2f}  Lo: ${lo:.2f}\n\n"
                f"[cyan]{spark}[/cyan]\n"
                f"{'──' * 20}"
            )
            self.update(content)


    # -----------------------------------------------------------------------
    # Main App
    # -----------------------------------------------------------------------

    class FinRLXDashboard(App):
        """4-Quadrant CLI Dashboard (Plan §10)."""

        CSS = """
        Screen { background: #0d1117; }
        Horizontal { height: 1fr; }
        """
        BINDINGS = [("q", "quit", "Quit"), ("r", "refresh", "Refresh")]

        def compose(self) -> ComposeResult:
            yield Header(show_clock=True)
            yield TickerTape()
            with Horizontal():
                with Vertical(id="left"):
                    yield AnalystFeed(id="analyst_feed", markup=True)
                with Vertical(id="right"):
                    yield RLLog(id="rl_log", markup=True)
            with Horizontal():
                with Vertical(id="chart_panel"):
                    yield PriceChart(id="price_chart", markup=True)
            yield Footer()

        def action_refresh(self) -> None:
            self.query_one(TickerTape)._update()



# ---------------------------------------------------------------------------
# CLI entry-point (fallback to plain Rich if Textual unavailable)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if TEXTUAL_AVAILABLE:
        app = FinRLXDashboard()
        app.run()
    else:
        # Graceful fallback: print summary with Rich
        try:
            from rich.console import Console
            from rich.table import Table
            console = Console()
            console.print("[bold red]textual not installed.[/bold red] "
                          "Run [cyan]pip install textual rich[/cyan]")
            rows = _read_diary(10)
            if rows:
                t = Table(title="Agent Diary (last 10)")
                for key in rows[0]:
                    t.add_column(key, overflow="fold")
                for row in rows:
                    t.add_row(*row.values())
                console.print(t)
        except ImportError:
            print("Run: pip install rich textual")
