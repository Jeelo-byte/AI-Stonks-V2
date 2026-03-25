"""
data_processor.py — FinRL-X Data Layer
=======================================
Downloads OHLCV price data, fetches VIX, and computes all technical indicators
using vectorized Pandas operations.

Look-ahead bias prevention (Plan §5.1):
  1. Fetch news & compute raw sentiment (Ψ_t).
  2. Shift raw sentiment forward by 1 day:  df['sentiment'].shift(1)
  3. ONLY THEN compute the 7-day EMA on the already-shifted column.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import requests
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

load_dotenv()

_TIINGO_KEY       = os.getenv("TIINGO_API_KEY", "")
_ALPHA_VANTAGE_KEY = os.getenv("ALPHA_VANTAGE_API_KEY", "")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths (pathlib for cross-platform compatibility — Plan §11)
# ---------------------------------------------------------------------------
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR   = BASE_DIR / "logs"

for _d in (DATA_DIR, MODELS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Technical Indicator Helpers (vectorized — Plan §11)
# ---------------------------------------------------------------------------

def _compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index — fully vectorized."""
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=(window - 1), min_periods=window).mean()
    avg_loss = loss.ewm(com=(window - 1), min_periods=window).mean()
    rs  = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)  # neutral default


def _compute_macd(series: pd.Series,
                  fast: int = 12, slow: int = 26, signal: int = 9
                  ) -> tuple[pd.Series, pd.Series]:
    """MACD line and signal line."""
    ema_fast   = series.ewm(span=fast,   adjust=False).mean()
    ema_slow   = series.ewm(span=slow,   adjust=False).mean()
    macd_line  = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line


def _compute_bollinger(series: pd.Series, window: int = 20, n_std: float = 2.0
                       ) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Upper band, middle SMA, lower band."""
    sma   = series.rolling(window).mean()
    std   = series.rolling(window).std()
    upper = sma + n_std * std
    lower = sma - n_std * std
    return upper, sma, lower


def _compute_atr(high: pd.Series, low: pd.Series, close: pd.Series,
                 window: int = 14) -> pd.Series:
    """Average True Range — proxy for volatility."""
    hl  = high - low
    hc  = (high - close.shift(1)).abs()
    lc  = (low  - close.shift(1)).abs()
    tr  = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.ewm(com=(window - 1), min_periods=window).mean().fillna(0)


# ---------------------------------------------------------------------------
# DataProcessor
# ---------------------------------------------------------------------------

class DataProcessor:
    """
    Fetches prices + VIX and merges optional pre-computed sentiment scores.

    Usage:
        dp = DataProcessor(tickers=["AAPL", "MSFT"])
        df = dp.build_hybrid_dataset(start="2018-01-01", end="2024-01-01")
    """

    VIX_TICKER = "^VIX"

    def __init__(
        self,
        tickers: list[str],
        sentiment_csv: Optional[Path] = None,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.tickers      = [t.upper() for t in tickers]
        self.sentiment_csv = Path(sentiment_csv) if sentiment_csv else None
        self.cache_dir    = Path(cache_dir) if cache_dir else DATA_DIR / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_hybrid_dataset(self, start: str, end: str) -> pd.DataFrame:
        """
        Downloads prices, calculates technicals, merges VIX, merges sentiment
        with strict look-ahead bias prevention, and returns a clean DataFrame.
        """
        log.info("Fetching OHLCV for %s — %s to %s", self.tickers, start, end)
        frames = []
        for ticker in self.tickers:
            df = self._fetch_ohlcv(ticker, start, end)
            df = self._add_technicals(df)
            df["ticker"] = ticker
            frames.append(df)

        combined = pd.concat(frames).sort_index()

        # --- VIX ---
        vix = self._fetch_vix(start, end)
        combined = combined.join(vix[["vix"]], how="left")
        combined["vix"] = combined["vix"].ffill().fillna(20.0)

        # --- Sentiment (strict look-ahead prevention) ---
        if self.sentiment_csv and self.sentiment_csv.exists():
            combined = self._merge_sentiment(combined)
        else:
            # Default neutral sentiment when no file provided
            combined["sentiment"]     = 0.0
            combined["sentiment_ema"] = 0.0
            combined["risk_level"]    = 3.0

        # --- Final cleanup ---
        combined.dropna(subset=["close", "rsi"], inplace=True)
        log.info("Dataset built: %d rows, %d columns", len(combined), len(combined.columns))
        return combined

    def save_hybrid_dataset(self, df: pd.DataFrame,
                            filename: str = "hybrid_data.csv") -> Path:
        out = DATA_DIR / filename
        df.to_csv(out)
        log.info("Saved hybrid dataset → %s", out)
        return out

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _fetch_ohlcv(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        """Tiingo → yfinance fallback for OHLCV data."""
        cache_file = self.cache_dir / f"{ticker}_{start}_{end}.parquet"
        if cache_file.exists():
            log.debug("Cache hit: %s", cache_file)
            return pd.read_parquet(cache_file)

        df = self._fetch_tiingo(ticker, start, end)
        if df is None:
            log.warning("Tiingo failed for %s — falling back to yfinance.", ticker)
            df = self._fetch_yfinance(ticker, start, end)

        df.to_parquet(cache_file)
        return df

    def _fetch_tiingo(self, ticker: str, start: str, end: str) -> Optional[pd.DataFrame]:
        """
        Fetches daily OHLCV from Tiingo REST API.
        Docs: https://api.tiingo.com/documentation/end-of-day
        """
        if not _TIINGO_KEY:
            return None
        url = (
            f"https://api.tiingo.com/tiingo/daily/{ticker}/prices"
            f"?startDate={start}&endDate={end}&resampleFreq=daily&token={_TIINGO_KEY}"
        )
        try:
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            if not data:
                return None
            df = pd.DataFrame(data)
            df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None)
            df = df.set_index("date").sort_index()
            # Tiingo returns adjClose / adjHigh etc. when available
            # Tiingo returns both adjusted and unadjusted columns. We prefer adjusted.
            for adj, raw_name in [("adjOpen", "open"), ("adjHigh", "high"),
                                  ("adjLow", "low"), ("adjClose", "close"),
                                  ("adjVolume", "volume")]:
                if adj in df.columns:
                    df[raw_name] = df[adj]

            df = df.loc[:, ~df.columns.duplicated()] # Safety net against any other duplicates
            df = df[["open", "high", "low", "close", "volume"]].copy()
            df = df.apply(pd.to_numeric, errors="coerce")
            log.info("Tiingo: fetched %d rows for %s", len(df), ticker)
            return df
        except Exception as exc:
            log.warning("Tiingo request failed for %s: %s", ticker, exc)
            return None

    def _fetch_yfinance(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        """yfinance fallback OHLCV fetcher."""
        raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        if raw.empty:
            raise ValueError(f"Both Tiingo and yfinance returned no data for {ticker}")

        # Handle MultiIndex columns (yfinance >= 0.2.x)
        if isinstance(raw.columns, pd.MultiIndex):
            new_cols = []
            for col in raw.columns:
                # col is a tuplelike ('Open', 'AAPL') or ('AAPL', 'Open')
                # Find the part that is NOT the ticker
                attr_parts = [p for p in col if str(p).upper() != ticker.upper()]
                if attr_parts:
                    new_cols.append(attr_parts[0])
                else:
                    new_cols.append(col[0]) # Fallback to first part
            raw.columns = new_cols

        # Standardise column names (case-insensitive)
        col_map = {str(c).lower(): c for c in raw.columns}
        df = pd.DataFrame(index=raw.index)
        for target in ["open", "high", "low", "close", "volume"]:
            if target in raw.columns:
                df[target] = raw[target]
            elif target.capitalize() in raw.columns:
                df[target] = raw[target.capitalize()]
            elif target in col_map:
                df[target] = raw[col_map[target]]
            else:
                # Some versions use 'Adj Close' even with auto_adjust
                if target == "close" and "Adj Close" in raw.columns:
                    df[target] = raw["Adj Close"]
                else:
                    raise ValueError(f"Required column '{target}' missing from yfinance: {list(raw.columns)}")

        df.index = pd.to_datetime(df.index)
        return df
        return df

    def _add_technicals(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]
        high  = df["high"]
        low   = df["low"]

        df["rsi"]          = _compute_rsi(close)
        df["macd"], df["macd_signal"] = _compute_macd(close)
        df["macd_hist"]    = df["macd"] - df["macd_signal"]
        df["bb_upper"], df["bb_mid"], df["bb_lower"] = _compute_bollinger(close)
        df["atr"]          = _compute_atr(high, low, close)
        df["ema_20"]       = close.ewm(span=20, adjust=False).mean()
        df["ema_50"]       = close.ewm(span=50, adjust=False).mean()

        # Normalise price columns by rolling 252-day mean
        df["close_norm"]   = close / close.rolling(252, min_periods=1).mean()
        df["volume_norm"]  = df["volume"] / df["volume"].rolling(252, min_periods=1).mean()

        return df

    def _fetch_vix(self, start: str, end: str) -> pd.DataFrame:
        try:
            vix_raw = yf.download(self.VIX_TICKER, start=start, end=end,
                                  progress=False, auto_adjust=True)
            if isinstance(vix_raw.columns, pd.MultiIndex):
                vix_raw.columns = [c[0] for c in vix_raw.columns]
                
            vix_df = pd.DataFrame(index=pd.to_datetime(vix_raw.index))
            if "Close" in vix_raw.columns:
                vix_col = vix_raw["Close"]
                if isinstance(vix_col, pd.DataFrame):
                    vix_col = vix_col.iloc[:, 0]
                vix_df["vix"] = vix_col
            else:
                vix_df["vix"] = 20.0
            return vix_df
        except Exception as exc:
            log.warning("Could not fetch VIX (%s). Using default 20.0", exc)
            return pd.DataFrame(columns=["vix"])

    def _merge_sentiment(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Merge pre-computed sentiment with strict look-ahead bias prevention.

        Order of operations (Plan §5.1):
          1. Read raw Ψ_t from CSV.
          2. Shift forward by 1 day → sentiment becomes available only next day.
          3. Compute 7-day EMA on the shifted column.
        """
        sent = pd.read_csv(self.sentiment_csv, index_col=0, parse_dates=True)

        required = {"ticker", "sentiment", "risk_level"}
        if not required.issubset(sent.columns):
            raise ValueError(f"Sentiment CSV must have columns: {required}")

        # Group by ticker, shift, then EMA
        frames = []
        for ticker, grp in sent.groupby("ticker"):
            grp = grp.sort_index()
            grp["sentiment_shifted"] = grp["sentiment"].shift(1)          # Step 2
            grp["sentiment_ema"]     = (                                   # Step 3
                grp["sentiment_shifted"]
                .ewm(span=7, adjust=False)
                .mean()
            )
            grp["sentiment"]         = grp["sentiment_shifted"]
            frames.append(grp[["ticker", "sentiment", "sentiment_ema", "risk_level"]])

        sentiment_clean = pd.concat(frames)

        df = df.join(
            sentiment_clean.set_index(["ticker"], append=True)
                           .reindex(pd.MultiIndex.from_arrays([df.index, df["ticker"]])),
            rsuffix="_sent",
        )
        df["sentiment"]     = df["sentiment"].fillna(0.0)
        df["sentiment_ema"] = df["sentiment_ema"].fillna(0.0)
        df["risk_level"]    = df["risk_level"].fillna(3.0)
        return df

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @staticmethod
    def hash_text(text: str) -> str:
        """MD5 hash of text for deduplication / cache keying (Plan §5.3)."""
        return hashlib.md5(text.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Alpha Vantage News Fetcher
# ---------------------------------------------------------------------------

def fetch_news_alphavantage(
    tickers: list[str],
    limit:   int  = 50,
    sort:    str  = "LATEST",
) -> list[dict]:
    """
    Fetches news articles for a list of tickers from Alpha Vantage News Sentiment API.
    Docs: https://www.alphavantage.co/documentation/#news-sentiment

    Returns a list of dicts with keys:
      {ticker, title, summary, url, time_published, overall_sentiment_score,
       overall_sentiment_label, source}

    Falls back to an empty list if the key is missing or the API is unreachable.
    """
    if not _ALPHA_VANTAGE_KEY:
        log.warning("ALPHA_VANTAGE_API_KEY not set — skipping news fetch.")
        return []

    ticker_str = ",".join(tickers)
    url = (
        "https://www.alphavantage.co/query"
        f"?function=NEWS_SENTIMENT"
        f"&tickers={ticker_str}"
        f"&limit={limit}"
        f"&sort={sort}"
        f"&apikey={_ALPHA_VANTAGE_KEY}"
    )

    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        log.error("Alpha Vantage news request failed: %s", exc)
        return []

    if "feed" not in data:
        log.warning("Alpha Vantage response missing 'feed': %s", list(data.keys()))
        return []

    articles = []
    for item in data["feed"]:
        # Extract per-ticker sentiment if available
        ticker_sentiments = {
            ts["ticker"]: ts
            for ts in item.get("ticker_sentiment", [])
        }
        for ticker in tickers:
            ts_data = ticker_sentiments.get(ticker, {})
            articles.append({
                "ticker":                   ticker,
                "title":                    item.get("title", ""),
                "summary":                  item.get("summary", ""),
                "url":                      item.get("url", ""),
                "time_published":           item.get("time_published", ""),
                "source":                   item.get("source", ""),
                "overall_sentiment_score":  float(item.get("overall_sentiment_score", 0.0)),
                "overall_sentiment_label":  item.get("overall_sentiment_label", "Neutral"),
                # Per-ticker fields (may be empty if article doesn't mention this ticker)
                "ticker_sentiment_score":   float(ts_data.get("ticker_sentiment_score", 0.0)),
                "ticker_relevance_score":   float(ts_data.get("relevance_score", 0.0)),
            })

    log.info("Alpha Vantage: fetched %d articles for %s", len(articles), tickers)
    return articles


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    tickers = sys.argv[1:] if len(sys.argv) > 1 else ["AAPL", "MSFT", "NVDA"]
    dp  = DataProcessor(tickers=tickers)
    out = dp.build_hybrid_dataset(start="2019-01-01", end="2024-12-31")
    path = dp.save_hybrid_dataset(out)
    print(f"Saved → {path}")
    print(out.tail())

    print("\n--- Alpha Vantage News Sample ---")
    news = fetch_news_alphavantage(tickers[:1], limit=3)
    for art in news:
        print(f"  [{art['ticker']}] {art['title'][:70]} (sent={art['overall_sentiment_score']:.2f})")
