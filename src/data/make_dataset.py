from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import pandas as pd
import yfinance as yf
import yaml
from tqdm import tqdm


# =========================
# Config
# =========================
@dataclass
class DataConfig:
    tickers: List[str]
    start_date: str
    end_date: Optional[str]
    interval: str


def load_config(path: str) -> DataConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return DataConfig(
        tickers=raw["tickers"],
        start_date=raw["start_date"],
        end_date=raw.get("end_date"),
        interval=raw.get("interval", "1d"),
    )


# =========================
# Helpers
# =========================
def parquet_available() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except Exception:
        try:
            import fastparquet  # noqa: F401
            return True
        except Exception:
            return False


def save_raw(df: pd.DataFrame, ticker: str) -> None:
    if parquet_available():
        df.to_parquet(f"data/raw/{ticker}.parquet", index=False)
    else:
        df.to_csv(f"data/raw/{ticker}.csv", index=False)


def save_processed(panel: pd.DataFrame) -> None:
    if parquet_available():
        panel.to_parquet("data/processed/panel.parquet", index=False)
    panel.to_csv("data/processed/panel.csv", index=False)


def _ensure_datetime_index(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Ensure the dataframe has a DatetimeIndex.
    Handles Date/date columns or string index.
    """
    if df is None or df.empty:
        raise ValueError(f"No rows for {ticker}")

    if isinstance(df.index, pd.DatetimeIndex):
        return df

    if "Date" in df.columns:
        out = df.copy()
        out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
        out = out.set_index("Date")
        return out

    if "date" in df.columns:
        out = df.copy()
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
        out = out.set_index("date")
        return out

    # try parsing the index
    idx = pd.to_datetime(df.index, errors="coerce")
    if idx.notna().any():
        out = df.copy()
        out.index = idx
        return out

    raise ValueError(
        f"Data returned but no usable date index/column for {ticker}. "
        f"Index type={type(df.index)} columns={list(df.columns)} head:\n{df.head()}"
    )


def _standardize_ohlcv(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Output columns:
      date, open, high, low, close, volume, ticker
    """
    df = _ensure_datetime_index(df, ticker)
    df = df.rename(columns=str.lower)

    expected = ["open", "high", "low", "close", "volume"]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing OHLCV columns for {ticker}: {missing}. "
            f"Got columns: {list(df.columns)} head:\n{df.head()}"
        )

    df = df[expected].copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    df["ticker"] = ticker

    # IMPORTANT FIX:
    # reset_index creates a column with the index name (e.g., "Date"), not "index"
    idx_name = df.index.name or "index"
    df = df.reset_index()

    # Rename the index column (whatever its name is) to "date"
    if idx_name in df.columns:
        df = df.rename(columns={idx_name: "date"})
    else:
        # ultra-safe fallback: first column is the former index
        df = df.rename(columns={df.columns[0]: "date"})

    if "date" not in df.columns:
        raise ValueError(
            f"Standardization failed; still no 'date' for {ticker}. Columns: {list(df.columns)}")

    return df


# =========================
# Data sources
# =========================
def download_with_yfinance(ticker: str, start: str, end: Optional[str], interval: str) -> pd.DataFrame:
    last_err: Exception | None = None

    for attempt in range(1, 4):
        try:
            df = yf.download(
                tickers=ticker,
                start=start,
                end=end,
                interval=interval,
                auto_adjust=False,
                progress=False,
                group_by="column",
                threads=False,
            )
            return _standardize_ohlcv(df, ticker)
        except Exception as e:
            last_err = e
            time.sleep(1.5 * attempt + random.random())

    try:
        hist = yf.Ticker(ticker).history(
            start=start,
            end=end,
            interval=interval,
            auto_adjust=False,
        )
        return _standardize_ohlcv(hist, ticker)
    except Exception as e:
        last_err = e

    raise ValueError(f"yfinance failed for {ticker}. Last error: {last_err}")


def download_with_stooq(ticker: str, start: str, end: Optional[str]) -> pd.DataFrame:
    from pandas_datareader import data as pdr

    symbol = ticker.lower()
    df = pdr.DataReader(symbol, "stooq", start=start, end=end)

    if df is None or df.empty:
        raise ValueError(
            f"stooq returned no rows for {ticker} (symbol tried: {symbol})")

    # often newest->oldest, sort ascending
    df = df.sort_index()

    return _standardize_ohlcv(df, ticker)


def download_one(ticker: str, start: str, end: Optional[str], interval: str) -> Tuple[pd.DataFrame, str]:
    # Directly use Stooq to avoid Yahoo/yfinance errors
    return download_with_stooq(ticker, start, end), "stooq"

# =========================
# Feature engineering
# =========================


def add_returns(panel: pd.DataFrame) -> pd.DataFrame:
    required = {"ticker", "date", "close"}
    missing = required - set(panel.columns)
    if missing:
        raise ValueError(
            f"Panel missing required columns: {missing}. Got: {list(panel.columns)}")

    panel = panel.sort_values(["ticker", "date"]).copy()
    panel["ret_1d"] = panel.groupby("ticker")["close"].pct_change(1)
    panel["ret_5d_fwd"] = panel.groupby(
        "ticker")["close"].shift(-5) / panel["close"] - 1.0
    return panel


# =========================
# Main
# =========================
def main() -> None:
    config = load_config("configs/data.yaml")

    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    frames: List[pd.DataFrame] = []
    failures: List[Tuple[str, str]] = []
    sources: List[Tuple[str, str]] = []

    for t in tqdm(config.tickers, desc="Downloading tickers"):
        try:
            df_t, src = download_one(
                t, config.start_date, config.end_date, config.interval)

            print(
                f"SOURCE: {t} -> {src} | rows={len(df_t)} | "
                f"{df_t['date'].min()} -> {df_t['date'].max()}"
            )

            frames.append(df_t)
            sources.append((t, src))

            try:
                save_raw(df_t, t)
            except Exception as save_err:
                print(
                    f"[WARN] Could not save raw for {t}: {save_err} (continuing)")

        except Exception as e:
            failures.append((t, str(e)))
            print(f"[WARN] Skipping {t}: {e}")

    if not frames:
        raise RuntimeError("All tickers failed (no dataframes collected).")

    panel = pd.concat(frames, ignore_index=True)
    panel = add_returns(panel).sort_values(
        ["ticker", "date"]).reset_index(drop=True)

    save_processed(panel)

    print("\nSaved processed dataset:")
    if parquet_available():
        print(" - data/processed/panel.parquet")
    print(" - data/processed/panel.csv")
    print("Rows:", len(panel))
    print("Tickers:", panel["ticker"].nunique())
    print("Date range:", panel["date"].min(), "->", panel["date"].max())

    if sources:
        print("\nSources used:")
        for t, src in sources:
            print(f"  - {t}: {src}")

    if failures:
        print("\nFailed tickers:")
        for t, msg in failures:
            print(f"  - {t}: {msg}")


if __name__ == "__main__":
    main()
