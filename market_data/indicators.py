"""
market_data/indicators.py — Shared technical indicator computation.

Extracted from AnalysisAgent._compute_indicators() so both the main
analysis cycle and the 5-minute position monitor can compute indicators
without circular imports or code duplication.

Two functions:
  compute_full_indicators(df)    — Full set. Drop-in replacement for
                                   AnalysisAgent._compute_indicators().
                                   Called once per ticker per 60-min cycle.

  compute_monitor_indicators(df) — Lightweight subset (RSI, MACD, EMA20,
                                   ATR). Called every 5 min per open position.
                                   Same key names as full set for consistency.
"""
import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

_MIN_CANDLES_MONITOR = 40   # MACD slow period minimum
_MIN_CANDLES_FULL    = 60   # matches existing AnalysisAgent guard


def _safe_float(val) -> Optional[float]:
    try:
        f = float(val)
        return None if (f != f) else f   # NaN check
    except Exception:
        return None


def compute_monitor_indicators(df: pd.DataFrame) -> dict:
    """
    Lightweight indicator subset for 5-minute position monitoring.

    Returns: rsi_14, macd_line, macd_signal, macd_histogram,
             ema_20, atr_14, current_price.

    Key names intentionally match compute_full_indicators() so reversal
    gate code works against either output without changes.

    Returns empty dict if insufficient data or computation fails.
    """
    if df is None or len(df) < _MIN_CANDLES_MONITOR:
        logger.debug(
            "compute_monitor_indicators: insufficient candles (%d)",
            len(df) if df is not None else 0
        )
        return {}

    try:
        import pandas_ta as ta

        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["close"]).copy()

        result = {}
        result["current_price"] = _safe_float(df["close"].iloc[-1])

        # RSI-14
        try:
            rsi = ta.rsi(df["close"], length=14)
            result["rsi_14"] = _safe_float(rsi.iloc[-1]) if rsi is not None and len(rsi) > 0 else None
        except Exception:
            result["rsi_14"] = None

        # MACD (12/26/9) — positional indexing matches AnalysisAgent convention
        try:
            macd_df = ta.macd(df["close"], fast=12, slow=26, signal=9)
            if macd_df is not None and len(macd_df) > 0:
                result["macd_line"]           = _safe_float(macd_df.iloc[-1, 0])
                result["macd_signal"]         = _safe_float(macd_df.iloc[-1, 2])
                result["macd_histogram"]      = _safe_float(macd_df.iloc[-1, 1])
                result["macd_histogram_prev"] = _safe_float(macd_df.iloc[-2, 1]) if len(macd_df) > 1 else None
            else:
                result["macd_line"] = result["macd_signal"] = result["macd_histogram"] = None
        except Exception:
            result["macd_line"] = result["macd_signal"] = result["macd_histogram"] = None

        # EMA-20
        try:
            ema20 = ta.ema(df["close"], length=20)
            result["ema_20"] = _safe_float(ema20.iloc[-1]) if ema20 is not None and len(ema20) > 0 else None
        except Exception:
            result["ema_20"] = None

        # ATR-14
        try:
            atr = ta.atr(df["high"], df["low"], df["close"], length=14)
            result["atr_14"] = _safe_float(atr.iloc[-1]) if atr is not None and len(atr) > 0 else None
        except Exception:
            result["atr_14"] = None

        return result

    except Exception as e:
        logger.warning("compute_monitor_indicators failed: %s", str(e))
        return {}


def compute_full_indicators(df: pd.DataFrame) -> dict:
    """
    Full indicator set. Drop-in replacement for AnalysisAgent._compute_indicators().
    Identical logic, identical key names, identical output structure.

    Called once per ticker per 60-minute analysis cycle.
    """
    if df is None or len(df) < _MIN_CANDLES_FULL:
        return {}

    try:
        import pandas_ta as ta

        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["close"]).copy()

        result = {}
        current = df["close"].iloc[-1]
        result["current_price"] = _safe_float(current)

        # RSI (14)
        try:
            rsi = ta.rsi(df["close"], length=14)
            result["rsi_14"] = _safe_float(rsi.iloc[-1]) if rsi is not None and len(rsi) > 0 else None
        except Exception:
            result["rsi_14"] = None

        # MACD (12/26/9)
        try:
            macd_df = ta.macd(df["close"], fast=12, slow=26, signal=9)
            if macd_df is not None and len(macd_df) > 0:
                # Explicit column names — never rely on positional order
                col_line = f"MACD_12_26_9"
                col_hist = f"MACDh_12_26_9"
                col_sig  = f"MACDs_12_26_9"

                result["macd_line"]           = _safe_float(macd_df[col_line].iloc[-1])
                result["macd_signal"]         = _safe_float(macd_df[col_sig].iloc[-1])
                result["macd_histogram"]      = _safe_float(macd_df[col_hist].iloc[-1])
                result["macd_histogram_prev"] = (
                    _safe_float(macd_df[col_hist].iloc[-2])
                    if len(macd_df) > 1 else None
                )
            else:
                result["macd_line"] = result["macd_signal"] = result["macd_histogram"] = result["macd_histogram_prev"] = None
        except Exception:
            result["macd_line"] = result["macd_signal"] = result["macd_histogram"] = result["macd_histogram_prev"] = None

        # Bollinger Bands (20)
        try:
            bb = ta.bbands(df["close"], length=20)
            if bb is not None and len(bb) > 0:
                result["bb_upper"]     = _safe_float(bb.iloc[-1, 0])
                result["bb_mid"]       = _safe_float(bb.iloc[-1, 1])
                result["bb_lower"]     = _safe_float(bb.iloc[-1, 2])
                result["bb_pct_b"]     = _safe_float(bb.iloc[-1, 3])
                result["bb_bandwidth"] = _safe_float(bb.iloc[-1, 4])
        except Exception:
            result["bb_upper"] = result["bb_mid"] = result["bb_lower"] = None

        # EMAs (20, 50, 200)
        for period in [20, 50, 200]:
            try:
                ema = ta.ema(df["close"], length=period)
                result[f"ema_{period}"] = _safe_float(ema.iloc[-1]) if ema is not None and len(ema) > 0 else None
            except Exception:
                result[f"ema_{period}"] = None

        # ATR (14)
        try:
            atr = ta.atr(df["high"], df["low"], df["close"], length=14)
            result["atr_14"] = _safe_float(atr.iloc[-1]) if atr is not None and len(atr) > 0 else None
        except Exception:
            result["atr_14"] = None

        # Volume ratio
        try:
            if "volume" in df.columns and len(df) >= 20:
                avg_vol = df["volume"].iloc[-20:].mean()
                current_vol = df["volume"].iloc[-1]
                result["volume_ratio"]    = _safe_float(current_vol / avg_vol) if avg_vol > 0 else None
                result["current_volume"]  = _safe_float(current_vol)
                result["avg_volume_20d"]  = _safe_float(avg_vol)
        except Exception:
            result["volume_ratio"] = None

        # Price changes
        try:
            result["pct_change_1d"]  = _safe_float(
                (df["close"].iloc[-1] - df["close"].iloc[-2]) / df["close"].iloc[-2] * 100
            ) if len(df) >= 2 else None
            result["pct_change_5d"]  = _safe_float(
                (df["close"].iloc[-1] - df["close"].iloc[-6]) / df["close"].iloc[-6] * 100
            ) if len(df) >= 6 else None
            result["pct_change_20d"] = _safe_float(
                (df["close"].iloc[-1] - df["close"].iloc[-21]) / df["close"].iloc[-21] * 100
            ) if len(df) >= 21 else None
        except Exception:
            pass

        # ADX (14)
        try:
            adx_df = ta.adx(df["high"], df["low"], df["close"], length=14)
            if adx_df is not None and len(adx_df) > 0:
                adx_col = [c for c in adx_df.columns if c.startswith("ADX")]
                dmp_col = [c for c in adx_df.columns if c.startswith("DMP")]
                dmn_col = [c for c in adx_df.columns if c.startswith("DMN")]
                result["adx_14"]  = _safe_float(adx_df[adx_col[0]].iloc[-1]) if adx_col else None
                result["adx_dmp"] = _safe_float(adx_df[dmp_col[0]].iloc[-1]) if dmp_col else None
                result["adx_dmn"] = _safe_float(adx_df[dmn_col[0]].iloc[-1]) if dmn_col else None
        except Exception:
            result["adx_14"] = result["adx_dmp"] = result["adx_dmn"] = None

        # 20-day high/low
        try:
            if len(df) >= 20:
                result["high_20d"] = _safe_float(df["high"].iloc[-20:].max())
                result["low_20d"]  = _safe_float(df["low"].iloc[-20:].min())
                range_20d = result["high_20d"] - result["low_20d"]
                if range_20d > 0 and current:
                    result["range_position"] = _safe_float(
                        (current - result["low_20d"]) / range_20d
                    )
        except Exception:
            result["high_20d"] = result["low_20d"] = result["range_position"] = None

        # EMA slopes
        try:
            for period in [20, 50]:
                ema = ta.ema(df["close"], length=period)
                if ema is not None and len(ema) >= 6:
                    slope = (ema.iloc[-1] - ema.iloc[-6]) / ema.iloc[-6] * 100
                    result[f"ema_{period}_slope_5d_pct"] = _safe_float(slope)
        except Exception:
            result["ema_20_slope_5d_pct"] = result["ema_50_slope_5d_pct"] = None

        return result

    except Exception as e:
        logger.warning("compute_full_indicators failed: %s", str(e))
        return {}