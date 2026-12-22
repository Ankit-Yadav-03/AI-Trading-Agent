"""
scheduler/jobs.py - APScheduler job definitions.

Key fix: before running orchestrator for a ticker, check if a valid thesis
already exists for that ticker TODAY (status pending or approved).
If yes - skip. Prevents same thesis regenerating every cycle.
"""
import os
import asyncio
import uuid
import json
import logging
from datetime import datetime, time
from zoneinfo import ZoneInfo
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from utils.trading_calendar import trading_days_between, is_in_earnings_blackout
from utils.time_utils import today_ist, now_ist, now_ist_naive
from utils.input_archive import current_ticker as _archive_ticker
from scheduler.cycle_tracker import CycleTracker
from models.signal import WatchlistItem, SystemFlag, Signal, TickerSignalCache, SignalOutput
from models.thesis import TradeThesis
from models.trade import Trade
from models.no_trade_log import NoTradeLog
from models.paper_trading import PaperPosition
from market_data.nse_earnings_calendar import get_days_to_earnings
from config import settings
import json as _json
import pandas as pd

logger = logging.getLogger(__name__)



_SYSTEMATIC_REJECTION_REASONS = (
    "RR_TOO_LOW",
    "ZERO_ENTRY_PRICE",
    "INSUFFICIENT_CASH",
    "MAX_POSITIONS_REACHED",
    "SECTOR_CONCENTRATION",
)

_MIN_POSITION_VALUE = 8_000.0

_MAX_POSITIONS_SIDEWAYS  = 5
_MAX_POSITIONS_TRENDING  = 7
_MAX_POSITIONS_UNKNOWN   = 5   # conservative when regime unclassified

# Capital rotation thresholds
_ROTATION_MIN_WEAKNESS_SCORE  = 2.0   # position must score this weak to be rotatable
_ROTATION_STRENGTH_ADVANTAGE  = 1.20  # candidate must be 20% stronger than weakest
_ROTATION_MAX_PNL_PCT         = 0.5   # only rotate positions below this unrealized %
_ROTATION_AVG_SWING_DAYS      = 12    # assumed average swing duration for stagnation calc


class _PositionProxy:
    def __init__(self, ticker, unrealized_pnl_pct):
        self.ticker = ticker
        self.unrealized_pnl_pct = unrealized_pnl_pct


async def _set_halt_flag(session: AsyncSession, reason: str):
    """Set HALT_FLAG in SQLite. Only user can clear via dashboard."""
    flag = await session.get(SystemFlag, "HALT_FLAG")
    if flag:
        flag.value = "true"
        flag.reason = reason
        flag.updated_at = now_ist_naive()
    else:
        flag = SystemFlag(key="HALT_FLAG", value="true", reason=reason)
        session.add(flag)
    await session.commit()
    logger.critical("HALT_FLAG SET: %s", reason)


def classify_market_regime(index_data: dict) -> dict:
    """
    Classify the current market regime from NIFTY OHLCV data.
    Pure deterministic pandas - no LLM, no randomness.
    Runs once per cycle before the ticker loop.

    Returns a regime context dict injected into every agent's prompt context,
    so every agent knows the current market environment before evaluating any ticker.

    Regime classification:
      bull_trend:  EMA20 slope positive + 5d return positive + price above EMA50
      bear_trend:  EMA20 slope negative + 5d return negative + price below EMA50
      sideways:    EMA20 slope flat or conflicting signals
      high_vol:    ATR% > 1.5% of price
      low_vol:     ATR% < 0.6% of price

    Bias injection:
      bull_trend  → prefer longs, be skeptical of shorts
      bear_trend  → prefer shorts, be skeptical of longs
      sideways    → no directional preference, tighter filters on both sides
    """
    try:
        df = index_data.get("data")
        if df is None or df.empty or len(df) < 21:
            logger.warning("Regime classifier: insufficient NIFTY data (%d rows)", len(df) if df is not None else 0)
            return _default_regime()

        # Ensure numeric
        for col in ["open", "high", "low", "close"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["close"]).copy()

        close = df["close"]
        high  = df["high"]
        low   = df["low"]
        current_price = float(close.iloc[-1])

        # EMA slopes - 5-day rate of change
        ema20 = close.ewm(span=20, adjust=False).mean()
        ema50 = close.ewm(span=50, adjust=False).mean()
        ema20_val = float(ema20.iloc[-1])
        ema50_val = float(ema50.iloc[-1])

        ema20_slope = (float(ema20.iloc[-1]) - float(ema20.iloc[-6])) / float(ema20.iloc[-6]) * 100 \
            if len(ema20) >= 6 and float(ema20.iloc[-6]) > 0 else 0.0

        # Returns
        ret_1d  = (float(close.iloc[-1]) - float(close.iloc[-2]))  / float(close.iloc[-2]) * 100 if len(close) >= 2  else 0.0
        ret_5d  = (float(close.iloc[-1]) - float(close.iloc[-6]))  / float(close.iloc[-6]) * 100 if len(close) >= 6  else 0.0
        ret_20d = (float(close.iloc[-1]) - float(close.iloc[-21])) / float(close.iloc[-21]) * 100 if len(close) >= 21 else 0.0

        # ATR as % of price (volatility proxy)
        atr_series = (high - low).rolling(14).mean()
        atr_val = float(atr_series.iloc[-1]) if not pd.isna(atr_series.iloc[-1]) else 0.0
        atr_pct = (atr_val / current_price * 100) if current_price > 0 else 0.0

        # Classify trend
        price_above_ema20 = current_price > ema20_val
        price_above_ema50 = current_price > ema50_val

        if ema20_slope > 0.15 and ret_5d > 0 and price_above_ema50:
            trend = "bull_trend"
            bias = "long_preferred"
            bias_note = (
                "NIFTY in uptrend: EMA20 rising, price above EMA50, positive 5d return. "
                "Prefer long setups. Short setups require stronger signal alignment."
            )
        elif ema20_slope < -0.15 and ret_5d < 0 and not price_above_ema50:
            trend = "bear_trend"
            bias = "short_preferred"
            bias_note = (
                "NIFTY in downtrend: EMA20 falling, price below EMA50, negative 5d return. "
                "Prefer short setups. Long setups require stronger signal alignment and "
                "must show independent sector strength."
            )
        elif abs(ema20_slope) <= 0.15 or (ret_5d > 0) != (ema20_slope > 0):
            trend = "sideways"
            bias = "neutral"
            bias_note = (
                "NIFTY sideways: EMA20 slope flat or signals conflicting. "
                "No directional market bias. Apply standard signal thresholds for both longs and shorts."
            )
        else:
            trend = "sideways"
            bias = "neutral"
            bias_note = "NIFTY signals mixed. No clear directional bias."

        # Volatility regime
        if atr_pct > 1.5:
            volatility = "high_volatility"
            vol_note = f"Elevated volatility (ATR={atr_pct:.2f}% of price). Widen stops, reduce position size."
        elif atr_pct < 0.6:
            volatility = "low_volatility"
            vol_note = f"Low volatility (ATR={atr_pct:.2f}% of price). Breakouts may be false - wait for volume."
        else:
            volatility = "normal_volatility"
            vol_note = f"Normal volatility (ATR={atr_pct:.2f}% of price)."

        regime = {
            "trend": trend,
            "volatility": volatility,
            "bias": bias,
            "bias_note": bias_note,
            "vol_note": vol_note,
            "metrics": {
                "nifty_price": round(current_price, 2),
                "ema20": round(ema20_val, 2),
                "ema50": round(ema50_val, 2),
                "ema20_slope_5d_pct": round(ema20_slope, 3),
                "ret_1d_pct": round(ret_1d, 3),
                "ret_5d_pct": round(ret_5d, 3),
                "ret_20d_pct": round(ret_20d, 3),
                "atr_pct": round(atr_pct, 3),
                "price_above_ema20": price_above_ema20,
                "price_above_ema50": price_above_ema50,
            }
        }

        logger.info(
            "Market regime: trend=%s volatility=%s bias=%s | "
            "NIFTY=%.0f EMA20_slope=%.3f%% ret_5d=%.2f%% ATR=%.2f%%",
            trend, volatility, bias,
            current_price, ema20_slope, ret_5d, atr_pct
        )
        return regime

    except Exception as e:
        logger.error("Regime classifier failed: %s", str(e))
        return _default_regime()


def _default_regime() -> dict:
    """Fallback regime when NIFTY data is unavailable."""
    return {
        "trend": "unknown",
        "volatility": "unknown",
        "bias": "neutral",
        "bias_note": "Market regime unknown - insufficient NIFTY data. Apply neutral filters.",
        "vol_note": "Volatility unknown.",
        "metrics": {}
    }


async def _get_conservative_day_pnl_pct(session_factory, initial_capital: float) -> float:
    """
    Conservative fallback for day P&L when broker.get_portfolio_state() fails.

    Reads unrealized PnL directly from PaperPosition records in SQLite.
    Used ONLY when live broker fetch fails — ensures the daily loss limit
    check is never silently bypassed due to a broker API error.

    Returns day_pnl_pct as a negative float if losing (e.g. -6.5 means -6.5%).
    Returns 0.0 if no positions found (safe — no loss detected).
    Returns -999.0 as sentinel if even DB read fails — caller must HALT.

    Why conservative: unrealized_pnl in PaperPosition may be slightly stale
    (last updated on previous monitor tick), but it's the best available signal
    when the broker is unreachable. Better to halt on stale data than to trade
    blind on a day where losses may already exceed the limit.
    """
    try:
        from models.paper_trading import PaperPosition
        async with session_factory() as session:
            result = await session.execute(select(PaperPosition))
            positions = result.scalars().all()

        if not positions:
            return 0.0  # No open positions — no unrealized loss possible

        total_unrealized = sum(
            p.unrealized_pnl for p in positions
            if p.unrealized_pnl is not None
        )
        base = initial_capital if initial_capital and initial_capital > 0 else 50_000.0
        pct = (total_unrealized / base) * 100
        logger.warning(
            "Conservative day P&L fallback: unrealized_pnl=%.2f pct=%.3f%% "
            "(from %d PaperPosition records, base=%.2f)",
            total_unrealized, pct, len(positions), base
        )
        return round(pct, 3)

    except Exception as e:
        logger.error(
            "Conservative day P&L fallback ALSO failed: %s — "
            "returning sentinel -999 to force HALT",
            str(e)
        )
        return -999.0  # Sentinel: caller must HALT unconditionally


async def check_halt_flag(session_factory) -> bool:
    """Return True if HALT_FLAG is set."""
    try:
        async with session_factory() as session:
            result = await session.execute(
                select(SystemFlag).where(SystemFlag.key == "HALT_FLAG")
            )
            flag = result.scalar_one_or_none()
            if flag and flag.value == "true":
                logger.warning("HALT_FLAG is set - all trading halted")
                return True
    except Exception as e:
        logger.error("Error checking halt flag: %s", str(e))
    return False


def _get_regime_position_cap(regime_trend: str) -> int:
    """
    Return the maximum concurrent positions allowed for the current regime.
    'trending' (bull or bear) → higher cap, cleaner setups.
    'sideways' or unknown     → lower cap, reduce exposure in choppy market.
    """
    t = (regime_trend or "unknown").lower()
    if "trend" in t or t in ("bull_trend", "bear_trend"):
        return _MAX_POSITIONS_TRENDING
    elif t == "sideways":
        return _MAX_POSITIONS_SIDEWAYS
    else:
        return _MAX_POSITIONS_UNKNOWN


async def _thesis_exists_today(ticker: str, session_factory) -> bool | str:
    """
    Check if a valid thesis already exists for this ticker today.
    Returns:
      False        - no thesis today, proceed with analysis
      "skip"       - pending/approved thesis exists, skip silently
      "skip_rr"    - rejected for systematic reason, skip silently
      "allow"      - rejected for signal-based reason, allow re-evaluation
    Callers treat any truthy return as skip.
    """
    try:
        today_start = datetime.combine(today_ist(), datetime.min.time())
        async with session_factory() as session:
            result = await session.execute(
                select(TradeThesis).where(
                    TradeThesis.ticker == ticker,
                    TradeThesis.created_at >= today_start,
                ).order_by(TradeThesis.created_at.desc()).limit(1)
            )
            existing = result.scalar_one_or_none()

            if not existing:
                return False

            # Pending or approved - always skip
            if existing.status in ("pending", "approved"):
                logger.info(
                    "Skipping %s - thesis already exists today "
                    "(id=%s status=%s created=%s)",
                    ticker, existing.id, existing.status,
                    existing.created_at.strftime("%H:%M:%S")
                )
                return "skip"

            # Rejected - check if systematic or signal-based
            if existing.status == "rejected":
                reason = existing.rejected_reason or ""
                is_systematic = any(
                    r in reason for r in _SYSTEMATIC_REJECTION_REASONS
                )
                if is_systematic:
                    logger.info(
                        "Skipping %s - rejected today for systematic reason (%s)",
                        ticker, reason[:60]
                    )
                    return "skip_rr"
                
                # Signal-based - count how many times rejected today already
                count_result = await session.execute(
                    select(func.count(TradeThesis.id)).where(
                        TradeThesis.ticker == ticker,
                        TradeThesis.created_at >= today_start,
                        TradeThesis.status == "rejected",
                    )
                )
                rejection_count = count_result.scalar_one()
                
                if rejection_count >= 2:
                    logger.info(
                        "Skipping %s - signal-rejected %d times today already, "
                        "market data unchanged",
                        ticker, rejection_count
                    )
                    return "skip_rr"
                
                logger.debug(
                    "Re-evaluating %s - signal rejection #%d today: %s",
                    ticker, rejection_count, reason[:60]
                )
                return False

        return False
    except Exception as e:
        logger.error("Error checking existing thesis for %s: %s", ticker, str(e))
        return False  # On error, don't block


async def _is_ticker_cooled_down(ticker: str, market_data, session_factory) -> bool:
    """
    Returns True if this ticker should be skipped this cycle due to
    repeated no-trade decisions with no meaningful price change since.

    Rules:
      - 0 no-trade entries today → allow
      - 1 no-trade entry today → allow one retry
      - 2+ no-trade entries today → skip UNLESS price moved ≥0.5% since
        last signal generation (checked via signal cache + live LTP)

    Price check is skipped if:
      - Signal cache has no entry for today (signals never generated)
      - LTP fetch fails (fails open — ticker allowed through)

    Fires BEFORE ingestion and signal generation — zero LLM calls burned.
    """
    try:
        today_start = datetime.combine(today_ist(), time.min)

        async with session_factory() as session:
            count_result = await session.execute(
                select(func.count(NoTradeLog.id)).where(
                    NoTradeLog.ticker == ticker,
                    NoTradeLog.cycle_date >= today_start.date(),
                    NoTradeLog.no_trade_reason.isnot(None)
                )
            )
            count = count_result.scalar()

        if count == 0:
            return False

        if count == 1:
            logger.debug(
                "Ticker %s has 1 no-trade entry today - allowing one retry",
                ticker
            )
            return False

        # 2+ entries — only block if signal cache is still valid for today
        # If cache is stale or missing, signals may have changed — allow through
        async with session_factory() as session:
            cache_result = await session.execute(
                select(TickerSignalCache).where(
                    TickerSignalCache.ticker == ticker
                )
            )
            cache = cache_result.scalar_one_or_none()

        # No cache entry for today — we have no price baseline to compare against.
        # Signals may have changed since the last no-trade decision.
        # Fail open: allow the ticker through so agents can re-evaluate.
        if cache is None or cache.last_updated_date != today_ist():
            logger.info(
                "Cooldown override: %s — no valid signal cache for today, "
                "allowing through despite %d no-trade entries "
                "(cannot verify price movement without baseline)",
                ticker, count
            )
            return False

        # Cache exists for today — get current LTP and check price movement
        current_price = await market_data.get_ltp(ticker)
        if current_price and current_price > 0 and cache.last_signal_price:
            price_move = abs(current_price - cache.last_signal_price) / cache.last_signal_price
            if price_move >= _SIGNAL_CACHE_PRICE_THRESHOLD:
                logger.info(
                    "Cooldown override: %s — price moved %.2f%% since last signals, "
                    "re-evaluating despite %d no-trade entries today",
                    ticker, price_move * 100, count
                )
                return False

        logger.info(
            "Skipping %s - %d no-trade entries today, "
            "signal conditions unlikely to have changed",
            ticker, count
        )
        return True

    except Exception as e:
        logger.error(
            "Error checking no-trade cooldown for %s: %s - allowing through",
            ticker, str(e)
        )
        return False

_SIGNAL_CACHE_PRICE_THRESHOLD = 0.005  # 0.5% price move triggers regeneration


async def _is_signal_cache_valid(
    ticker: str,
    current_price: float,
    current_regime: str,
    session_factory,
) -> bool:
    """
    Returns True if cached signals are still valid for this ticker.
    False means: run full ingestion + agent pipeline.

    Caller is responsible for providing current_price from a live quote
    or the most recent ingestion close price.
    """
    try:
        async with session_factory() as session:
            result = await session.execute(
                select(TickerSignalCache).where(
                    TickerSignalCache.ticker == ticker
                )
            )
            cache = result.scalar_one_or_none()

        if cache is None:
            logger.debug("Signal cache: %s - no entry, regenerating", ticker)
            return False

        # Rule 1: stale if from a previous IST calendar day
        if cache.last_updated_date != today_ist():
            logger.debug(
                "Signal cache: %s - date stale (%s vs today %s), regenerating",
                ticker, cache.last_updated_date, today_ist()
            )
            return False

        # Rule 2: stale if regime changed
        if cache.last_signal_regime != current_regime:
            logger.debug(
                "Signal cache: %s - regime changed (%s → %s), regenerating",
                ticker, cache.last_signal_regime, current_regime
            )
            return False

        # Rule 3: stale if price moved >= 0.5%
        if cache.last_signal_price and cache.last_signal_price > 0:
            price_move = abs(current_price - cache.last_signal_price) / cache.last_signal_price
            if price_move >= _SIGNAL_CACHE_PRICE_THRESHOLD:
                logger.debug(
                    "Signal cache: %s - price moved %.3f%% (threshold %.1f%%), regenerating",
                    ticker, price_move * 100, _SIGNAL_CACHE_PRICE_THRESHOLD * 100
                )
                return False

        logger.info(
            "Signal cache: %s - HIT (price=%.2f regime=%s), skipping agent calls",
            ticker, current_price, current_regime
        )
        return True

    except Exception as e:
        logger.error(
            "Signal cache check failed for %s: %s - regenerating to be safe",
            ticker, str(e)
        )
        return False


async def _update_signal_cache(
    ticker: str,
    current_price: float,
    current_regime: str,
    session_factory,
) -> None:
    """
    Upsert cache entry after successful signal generation.
    Called only after all three agent signals are written to DB.
    """
    try:
        async with session_factory() as session:
            result = await session.execute(
                select(TickerSignalCache).where(
                    TickerSignalCache.ticker == ticker
                )
            )
            cache = result.scalar_one_or_none()

            if cache is None:
                cache = TickerSignalCache(ticker=ticker)
                session.add(cache)

            cache.last_signal_price = current_price
            cache.last_signal_regime = current_regime
            cache.last_updated = now_ist_naive()
            cache.last_updated_date = today_ist()
            await session.commit()

        logger.debug(
            "Signal cache updated: %s price=%.2f regime=%s",
            ticker, current_price, current_regime
        )
    except Exception as e:
        logger.error(
            "Signal cache update failed for %s: %s - cache will be stale next cycle",
            ticker, str(e)
        )


def _score_position_weakness(position, trade: "Trade") -> float:
    """
    Score how weak/rotation-eligible an open position is.
    Higher score = weaker = more eligible for rotation.
    Returns -inf if position should never be rotated (profitable with trailing stop).
    """
    # Never rotate a position that has momentum (trailing stop active + profit)
    if (
        getattr(trade, "trailing_stop_pct", None)
        and position.unrealized_pnl_pct > 0
    ):
        return float("-inf")

    # Never rotate positions in profit above threshold
    if position.unrealized_pnl_pct >= _ROTATION_MAX_PNL_PCT:
        return float("-inf")

    weakness = 0.0

    # Loss contribution - heaviest weight
    weakness += -(position.unrealized_pnl_pct) * 2.0

    # Stagnation contribution - held long with no movement
    if trade.opened_at:
        from utils.time_utils import today_ist
        from datetime import date
        _opened = (
            trade.opened_at.date()
            if hasattr(trade.opened_at, "date")
            else today_ist()
        )
        days_held = (today_ist() - _opened).days
        halfway   = _ROTATION_AVG_SWING_DAYS / 2
        if days_held > halfway:
            weakness += (days_held - halfway) * 1.5

    # No trailing stop = no momentum confirmation
    if not getattr(trade, "trailing_stop_pct", None):
        weakness += 1.0

    return round(weakness, 3)


def _score_candidate_strength(thesis: "TradeThesis", aligned_signals: int) -> float:
    """
    Score how strong a candidate thesis is for rotation entry.
    Higher score = stronger = better rotation candidate.
    """
    _conviction_map = {"high": 3.0, "medium": 2.0, "low": 0.5}
    _agreement_map  = {"strong": 2.0, "moderate": 1.0, "weak": 0.0, "conflicting": -1.0}

    strength = 0.0
    strength += _conviction_map.get(thesis.conviction or "low", 0.5) * 3.0
    strength += aligned_signals * 2.0
    strength += max(0.0, (thesis.risk_reward_ratio or 0.0) - 1.45) * 2.0
    strength += _agreement_map.get(thesis.signal_agreement or "weak", 0.0)

    return round(strength, 3)


async def _attempt_capital_rotation(
    ticker: str,
    thesis: "TradeThesis",
    aligned_signals: int,
    portfolio_value: float,
    available_cash: float,
    session_factory,
    execution_agent,
    ws_manager=None,
) -> bool:
    """
    Attempt to rotate capital from the weakest open position into a new candidate.

    Called only when available_cash < _MIN_POSITION_VALUE and a new thesis
    has been approved by the risk agent.

    Returns True if rotation was initiated, False otherwise.
    Rotation = close weakest position + execute new thesis immediately.
    Maximum 1 rotation per cycle.
    """
    # Score the candidate
    candidate_score = _score_candidate_strength(thesis, aligned_signals)
    logger.info(
        "Capital rotation: evaluating %s candidate_score=%.3f",
        ticker, candidate_score
    )

    # Fetch all open trades with their positions for scoring
    try:
        async with session_factory() as session:
            _trade_result = await session.execute(
                select(Trade).where(Trade.status == "open")
            )
            open_trades = _trade_result.scalars().all()
    except Exception as e:
        logger.error("Capital rotation: failed to fetch open trades: %s", e)
        return False

    if not open_trades:
        logger.info("Capital rotation: no open trades to rotate from")
        return False

    # Score each open trade - need position data for unrealized_pnl_pct
    # Build ticker → unrealized_pnl_pct map from DB positions
    try:
        async with session_factory() as session:
            _pos_result = await session.execute(
                select(PaperPosition).where(PaperPosition.quantity > 0)
            )
            _db_positions = _pos_result.scalars().all()
            _pos_map = {p.ticker: p for p in _db_positions}
    except Exception as e:
        logger.error("Capital rotation: failed to fetch positions: %s", e)
        return False

    # Find weakest eligible position
    weakest_trade    = None
    weakest_position = None
    weakest_score    = float("-inf")

    for _trade in open_trades:
        _pos = _pos_map.get(_trade.ticker)
        if not _pos:
            continue

        # Build a lightweight position-like object for scoring
        _entry_val = _pos.avg_entry_price * _pos.quantity
        _unreal_pct = (
            (_pos.unrealized_pnl / _entry_val * 100)
            if _entry_val > 0 else 0.0
        )

        _proxy   = _PositionProxy(_trade.ticker, _unreal_pct)
        _score   = _score_position_weakness(_proxy, _trade)

        logger.debug(
            "Capital rotation: %s weakness_score=%.3f unrealized_pct=%.2f%%",
            _trade.ticker, _score, _unreal_pct
        )

        if _score > weakest_score:
            weakest_score    = _score
            weakest_trade    = _trade
            weakest_position = _pos

    if weakest_trade is None or weakest_score == float("-inf"):
        logger.info(
            "Capital rotation: no eligible positions found "
            "(all profitable with trailing stops or above threshold)"
        )
        return False

    if weakest_score < _ROTATION_MIN_WEAKNESS_SCORE:
        logger.info(
            "Capital rotation: weakest position %s score=%.3f below "
            "minimum weakness threshold %.3f - rotation not justified",
            weakest_trade.ticker, weakest_score, _ROTATION_MIN_WEAKNESS_SCORE
        )
        return False

    # Candidate must be meaningfully stronger than the weakest position's score
    required_strength = weakest_score * _ROTATION_STRENGTH_ADVANTAGE
    if candidate_score < required_strength:
        logger.info(
            "Capital rotation: candidate %s strength=%.3f insufficient vs "
            "required=%.3f (weakest=%s score=%.3f) - rotation not justified",
            ticker, candidate_score, required_strength,
            weakest_trade.ticker, weakest_score
        )
        return False

    # Rotation justified - log the decision clearly
    logger.info(
        "Capital rotation JUSTIFIED: closing %s (weakness=%.3f) "
        "to fund %s (strength=%.3f required=%.3f)",
        weakest_trade.ticker, weakest_score,
        ticker, candidate_score, required_strength
    )

    # Close the weakest position
    try:
        async with session_factory() as session:
            # Re-fetch trade in this session to avoid detached instance
            _trade_fresh = await session.get(Trade, weakest_trade.id)
            if not _trade_fresh:
                logger.error("Capital rotation: could not re-fetch trade %s", weakest_trade.id)
                return False

            _closed = await execution_agent.close_position(
                _trade_fresh, session, reason="capital_rotation"
            )

        if not _closed:
            logger.error(
                "Capital rotation: close failed for %s - aborting rotation",
                weakest_trade.ticker
            )
            return False

        logger.info(
            "Capital rotation: closed %s successfully",
            weakest_trade.ticker
        )

    except Exception as e:
        logger.error("Capital rotation: close raised exception for %s: %s",
                     weakest_trade.ticker, e)
        return False

    # Status is "pending" from risk agent - set to "approved" for execution
    thesis.status = "approved"
    async with session_factory() as session:
        _thesis_db = await session.get(TradeThesis, thesis.id)
        if _thesis_db:
            _thesis_db.status = "approved"
            _thesis_db.approved_by = "capital_rotation"
            await session.commit()

    # Execute the new thesis
    try:
        async with session_factory() as session:
            _new_trade = await execution_agent.execute_approved_thesis(
                thesis=thesis,
                session=session
            )

        if _new_trade:
            logger.info(
                "Capital rotation: new position opened - %s %s "
                "entry=%.2f stop=%.2f target=%.2f",
                thesis.ticker, thesis.direction,
                thesis.entry_price_target,
                thesis.stop_loss, thesis.take_profit
            )
            if ws_manager:
                await ws_manager.broadcast({
                    "type": "capital_rotation",
                    "closed_ticker": weakest_trade.ticker,
                    "new_ticker": thesis.ticker,
                    "message": (
                        f"ROTATION: closed {weakest_trade.ticker} "
                        f"(weakness={weakest_score:.1f}) → "
                        f"opened {thesis.ticker} "
                        f"(strength={candidate_score:.1f})"
                    )
                })
            return True
        else:
            logger.error(
                "Capital rotation: new thesis execution failed for %s - "
                "capital freed but not redeployed. Available cash increased.",
                thesis.ticker
            )
            return False

    except Exception as e:
        logger.error(
            "Capital rotation: new thesis execution raised exception "
            "for %s: %s",
            thesis.ticker, e
        )
        return False


async def run_analysis_cycle(
    data_ingestion_agent,
    technical_agent,
    fundamental_agent,
    macro_agent,
    orchestrator_agent,
    risk_agent,
    broker,
    calendar,
    session_factory,
    ws_manager=None,
    execution_agent=None,
    auto_approve_high_conviction=True,
):
    """
    Full analysis cycle: ingestion → analysis → orchestration → risk → alert.
    Sequential - never parallel.
    Skips tickers that already have a pending/approved thesis today.
    """
    if not calendar.is_market_open_now():
        logger.info("Analysis cycle skipped - market is not open")
        return

    _IST = ZoneInfo("Asia/Kolkata")
    if not calendar.is_trading_day(datetime.now(_IST).date()):
        logger.info("Analysis cycle skipped - not a trading day")
        return

    if await check_halt_flag(session_factory):
        return

    logger.info("=== Analysis cycle starting ===")

    try:
        async with session_factory() as session:
            tickers = await data_ingestion_agent.get_active_watchlist(session)

        if not tickers:
            logger.info("Analysis cycle: no tickers in watchlist")
            return

        # Portfolio state
        portfolio_value      = 50_000.0
        available_cash       = 50_000.0
        open_positions_count = 0
        positions            = []
        portfolio            = None          # FIXED: initialize before try block

        try:
            portfolio            = await broker.get_portfolio_state()
            portfolio_value      = portfolio.total_value
            available_cash       = portfolio.cash
            open_positions_count = len(portfolio.positions)
            positions            = portfolio.positions
        except Exception as e:
            logger.warning(
                "Could not fetch portfolio state: %s. Using defaults.", str(e)
            )

        has_open_positions = open_positions_count > 0

        # ── Cycle-local portfolio ledger ──────────────────────────────────────
        # Portfolio state is fetched once at cycle start. With async fills,
        # broker.get_portfolio_state() won't reflect pending entries placed
        # this cycle. Instead, maintain a cycle-local ledger that tracks
        # intra-cycle cash commitments and position count changes.
        #
        # These shadow variables are passed to risk_agent.run() for every
        # thesis in this cycle — each approved thesis decrements cycle_cash
        # and increments cycle_positions so subsequent theses are sized
        # against the remaining capital, not the original full balance.
        #
        # Conservative approximation: reserves entry_price_target × shares
        # even though async fill may differ slightly. Over-estimating cash
        # commitment is safer than under-estimating.
        _cycle_available_cash    = available_cash
        _cycle_open_positions    = open_positions_count

        # ── Market regime classification ──────────────────────────────────────
        market_regime = {"trend": "unknown", "bias": "neutral", "bias_note": "Not yet classified"}
        try:
            nifty_index_data = await data_ingestion_agent._market_data.get_market_index_data(days=60)
            if nifty_index_data:
                market_regime = classify_market_regime(nifty_index_data)
                if ws_manager:
                    await ws_manager.broadcast({
                        "type": "market_regime",
                        "trend": market_regime["trend"],
                        "volatility": market_regime["volatility"],
                        "bias": market_regime["bias"],
                        "metrics": market_regime.get("metrics", {})
                    })
        except Exception as _re:
            logger.warning("Could not classify market regime: %s", str(_re))

        # ── Cycle tracker ─────────────────────────────────────────────────────
        tracker = CycleTracker(
            tickers_total=len(tickers),
            portfolio_value=portfolio_value,
            available_cash=available_cash,
            open_positions_count=open_positions_count,
            market_regime=market_regime,
        )

        # ── Cash constraint check ─────────────────────────────────────────────
        # If cash is below minimum AND no open positions exist, nothing can be
        # done - no new entries possible, no rotation candidates. Skip and save.
        # If cash is low BUT positions exist, continue into ticker loop so
        # capital rotation can fire and redeploy freed capital.
        _cash_constrained = available_cash < _MIN_POSITION_VALUE
        if _cash_constrained and open_positions_count == 0:
            logger.info(
                "Analysis cycle: cash ₹%.2f below minimum ₹%.2f with no open "
                "positions - nothing to rotate, skipping ticker analysis. "
                "Cycle summary saved.",
                available_cash, _MIN_POSITION_VALUE
            )
            await tracker.save(session_factory)
            return
        if _cash_constrained:
            logger.info(
                "Analysis cycle: cash ₹%.2f below minimum ₹%.2f - "
                "skipping normal entries. Capital rotation eligible if "
                "strong candidate found.",
                available_cash, _MIN_POSITION_VALUE
            )
        
        # ── Daily loss limit check (UNCONDITIONAL) ───────────────────────────
        # This check must NEVER be skipped, even when broker fetch fails.
        # When portfolio is available, use live day_pnl_pct.
        # When portfolio fetch failed, use conservative DB fallback.
        # If even the fallback fails, HALT — cannot verify loss exposure.
        #
        # The check runs HERE, before any ticker analysis or trade execution,
        # so a loss-limit breach always aborts the cycle before any new orders.
        try:
            if portfolio is not None:
                _day_pnl_pct = portfolio.day_pnl_pct
                _pnl_source = "live broker"
            else:
                # Broker fetch failed — use conservative PaperPosition fallback
                logger.warning(
                    "Portfolio fetch failed — using conservative DB fallback "
                    "for daily loss limit check. Trading continues only if "
                    "fallback confirms loss is within limit."
                )
                _day_pnl_pct = await _get_conservative_day_pnl_pct(
                    session_factory,
                    initial_capital=portfolio_value  # uses default 50_000 if fetch failed
                )
                _pnl_source = "DB fallback (broker unreachable)"

            _loss_limit_pct = -(settings.MAX_DAILY_LOSS_PCT * 100)

            if _day_pnl_pct == -999.0:
                # Sentinel: both broker and DB fallback failed
                # Cannot verify loss exposure — HALT unconditionally
                logger.critical(
                    "HALT: Cannot verify daily P&L — broker fetch failed AND "
                    "DB fallback failed. Setting HALT_FLAG as safety measure."
                )
                async with session_factory() as session:
                    await _set_halt_flag(
                        session,
                        reason="Cannot verify daily P&L: broker unreachable and DB fallback failed"
                    )
                if ws_manager:
                    await ws_manager.broadcast({
                        "type": "error",
                        "message": (
                            "HALT: Cannot verify daily P&L. "
                            "Broker unreachable and DB fallback failed. Trading halted."
                        )
                    })
                return

            if _day_pnl_pct <= _loss_limit_pct:
                logger.critical(
                    "DAILY LOSS LIMIT HIT: %.2f%% (source=%s limit=%.2f%%) "
                    "— setting HALT_FLAG",
                    _day_pnl_pct, _pnl_source, _loss_limit_pct
                )
                async with session_factory() as session:
                    await _set_halt_flag(
                        session,
                        reason=(
                            f"Daily loss limit hit: {_day_pnl_pct:.2f}% "
                            f"(source={_pnl_source})"
                        )
                    )
                if ws_manager:
                    await ws_manager.broadcast({
                        "type": "error",
                        "message": (
                            f"HALT: Daily loss limit hit "
                            f"({_day_pnl_pct:.2f}% via {_pnl_source}). "
                            f"All trading halted."
                        )
                    })
                return

            logger.info(
                "Daily loss limit check passed: %.2f%% (source=%s limit=%.2f%%)",
                _day_pnl_pct, _pnl_source, _loss_limit_pct
            )

        except Exception as e:
            # Catching this is last resort only — the fallback logic above
            # already handles expected failure paths.
            # An exception here means something structurally wrong (e.g. DB down).
            # HALT — do not trade when loss verification itself is broken.
            logger.critical(
                "HALT: Daily loss limit check raised unexpected exception: %s — "
                "setting HALT_FLAG as safety measure.",
                str(e)
            )
            try:
                async with session_factory() as session:
                    await _set_halt_flag(
                        session,
                        reason=f"Daily loss limit check failed unexpectedly: {str(e)}"
                    )
            except Exception as _hf_err:
                logger.critical(
                    "HALT_FLAG could not be written either: %s — "
                    "system in unknown state. Returning from cycle.",
                    str(_hf_err)
                )
            return

        # ── Skip analysis if at regime-appropriate position cap ───────────────
        _regime_trend = market_regime.get("trend", "unknown")
        _regime_cap   = _get_regime_position_cap(_regime_trend)

        if open_positions_count >= _regime_cap:
            logger.info(
                "Analysis cycle: %d/%d positions open for '%s' regime - "
                "at regime capacity, skipping ticker analysis. "
                "Cycle summary will still be saved.",
                open_positions_count, _regime_cap, _regime_trend
            )
            await tracker.save(session_factory)
            return

        # Process each ticker sequentially
        for ticker in tickers:
            try:
                logger.info("Processing ticker: %s", ticker)
                _archive_ticker.set(ticker)

                # ── Skip if valid thesis already exists today ──
                if await _thesis_exists_today(ticker, session_factory):
                    tracker.skipped_thesis_exists(ticker)
                    continue

                # ── Skip if ticker has exhausted signal-based retries today ──
                if await _is_ticker_cooled_down(ticker, data_ingestion_agent._market_data, session_factory):
                    tracker.skipped_thesis_exists(ticker)   # cooldown = no new info, treat as thesis-exists skip
                    logger.info("Cooldown skip: %s", ticker)
                    continue

                # ── Skip tickers with existing open positions ─────────────────
                open_position_tickers = {p.ticker for p in positions}
                if ticker in open_position_tickers:
                    logger.info(
                        "Skipping %s - open position exists, "
                        "position monitor handles this ticker",
                        ticker
                    )
                    tracker.skipped_position(ticker)
                    continue

                # ── Per-ticker cycle cap recheck ──────────────────────────────
                # The regime cap was checked before the loop, but intra-cycle
                # approvals may have pushed _cycle_open_positions to the cap.
                # Recheck here so we don't analyse tickers when the cycle has
                # already filled the regime position limit.
                if _cycle_open_positions >= _regime_cap:
                    logger.info(
                        "Cycle position cap reached: %d/%d positions "
                        "(%s regime) — skipping %s and remaining tickers",
                        _cycle_open_positions, _regime_cap, _regime_trend, ticker
                    )
                    tracker.no_trade(ticker, "cycle_position_cap_reached")
                    continue
                _earnings_days = await get_days_to_earnings(ticker)
                _trading_days_to_earnings = None
                _in_blackout = False

                if _earnings_days is not None:
                    from market_data.nse_earnings_calendar import _get_from_json
                    _edate_str = _get_from_json(ticker)
                    if _edate_str:
                        try:
                            _ed = datetime.fromisoformat(_edate_str).date()
                            _today = today_ist()
                            _trading_days_to_earnings = trading_days_between(_ed, _today)
                            _in_blackout = is_in_earnings_blackout(_ed, _today)
                        except ValueError:
                            _trading_days_to_earnings = _earnings_days
                            _in_blackout = abs(_earnings_days) <= 5

                    if _trading_days_to_earnings is not None and _in_blackout:
                        logger.info(
                            "Skipping %s - earnings %s (%+d trading days): "
                            "within blackout window [-5, +5]",
                            ticker,
                            "upcoming" if _trading_days_to_earnings < 0 else "recent",
                            _trading_days_to_earnings
                        )
                        tracker.skipped_earnings(ticker)
                        continue

                    elif _trading_days_to_earnings is not None and -7 <= _trading_days_to_earnings <= 7:
                        logger.info(
                            "EARNINGS PROXIMITY: %s results %+d trading days away - "
                            "flagging for orchestrator",
                            ticker, _trading_days_to_earnings
                        )
                        _earnings_proximity = True
                    else:
                        _earnings_proximity = False
                else:
                    _earnings_proximity = False

                # Inject earnings proximity into market_regime per-ticker
                market_regime["earnings_proximity"]    = _earnings_proximity
                market_regime["earnings_trading_days"] = _trading_days_to_earnings

                # Ingest data
                async with session_factory() as session:
                    ingestion_results = await data_ingestion_agent.run(
                        tickers=[ticker], session=session
                    )
                ingestion = ingestion_results.get(ticker)
                if not ingestion or not ingestion.success:
                    logger.warning("Skipping %s - ingestion failed", ticker)
                    tracker.ingestion_failed(ticker)
                    continue
                ingestion.earnings_proximity = _earnings_proximity

                # Capture FII/DII for cycle summary
                if ingestion.fii_dii_flow and ingestion.fii_dii_flow.data_available:
                    tracker.set_fii_dii(
                        fii_net=ingestion.fii_dii_flow.fii_net_crore,
                        dii_net=ingestion.fii_dii_flow.dii_net_crore,
                        mood=ingestion.fii_dii_flow.market_mood,
                    )

                # ── Signal cache check ────────────────────────────────────────
                # If price and regime haven't moved since last signal generation,
                # reuse today's signals from DB - skip 3 sequential LLM calls.
                _current_price = await data_ingestion_agent._market_data.get_ltp(ticker) or 0.0
                if _current_price == 0.0:
                    logger.warning(
                        "Signal cache: %s — LTP fetch returned 0, cache will be busted "
                        "if last_signal_price > 0. Full regeneration will fire.",
                        ticker
                    )

                _current_regime = market_regime.get("trend", "unknown")
                _cache_valid = await _is_signal_cache_valid(
                    ticker, _current_price, _current_regime, session_factory
                )

                if _cache_valid:
                    # Load today's signals from DB instead of regenerating
                    try:
                        async with session_factory() as session:
                            _today_start = datetime.combine(today_ist(), time.min)
                            _sig_result = await session.execute(
                                select(Signal).where(
                                    Signal.ticker == ticker,
                                    Signal.generated_at >= _today_start,
                                ).order_by(Signal.generated_at.desc())
                            )
                            _today_signals = _sig_result.scalars().all()

                        # Need exactly one of each agent type
                        _sig_map = {}
                        for _s in _today_signals:
                            if _s.agent_type not in _sig_map:
                                _sig_map[_s.agent_type] = _s

                        if len(_sig_map) == 3:
                            # Reconstruct SignalOutput objects from DB records
                            import json as _json
                            technical_signal = SignalOutput(
                                agent_type="technical",
                                ticker=ticker,
                                market=_sig_map["technical"].market,
                                direction_bias=_sig_map["technical"].direction_bias,
                                confidence=_sig_map["technical"].confidence,
                                key_factors=_json.loads(_sig_map["technical"].key_factors_json or "[]"),
                                risk_factors=_json.loads(_sig_map["technical"].risk_factors_json or "[]"),
                                raw_data_summary=_sig_map["technical"].raw_data_summary or "",
                            )
                            fundamental_signal = SignalOutput(
                                agent_type="fundamental",
                                ticker=ticker,
                                market=_sig_map["fundamental"].market,
                                direction_bias=_sig_map["fundamental"].direction_bias,
                                confidence=_sig_map["fundamental"].confidence,
                                key_factors=_json.loads(_sig_map["fundamental"].key_factors_json or "[]"),
                                risk_factors=_json.loads(_sig_map["fundamental"].risk_factors_json or "[]"),
                                raw_data_summary=_sig_map["fundamental"].raw_data_summary or "",
                            )
                            macro_signal = SignalOutput(
                                agent_type="macro",
                                ticker=ticker,
                                market=_sig_map["macro"].market,
                                direction_bias=_sig_map["macro"].direction_bias,
                                confidence=_sig_map["macro"].confidence,
                                key_factors=_json.loads(_sig_map["macro"].key_factors_json or "[]"),
                                risk_factors=_json.loads(_sig_map["macro"].risk_factors_json or "[]"),
                                raw_data_summary=_sig_map["macro"].raw_data_summary or "",
                            )
                            logger.info(
                                "Signal cache HIT: %s - reusing today's signals, "
                                "skipping 3 LLM agent calls",
                                ticker
                            )
                        else:
                            # DB doesn't have all 3 signals for today - cache is lying,
                            # fall through to full regeneration
                            logger.warning(
                                "Signal cache claimed HIT for %s but DB only has "
                                "%d/3 signals today - regenerating",
                                ticker, len(_sig_map)
                            )
                            _cache_valid = False
                    except Exception as _cache_load_err:
                        logger.error(
                            "Signal cache load failed for %s: %s - regenerating",
                            ticker, _cache_load_err
                        )
                        _cache_valid = False

                if not _cache_valid:
                    # Three analysis agents in PARALLEL via asyncio.gather().
                    # technical / fundamental / macro are fully independent —
                    # no shared state, no ordering dependency between them.
                    # Each routes to GeminiLite (API, no GPU contention) so
                    # parallel calls are safe. Max concurrent calls = 3 (one
                    # ticker at a time — ticker loop is still sequential), well
                    # within GeminiLite's 15 RPM limit.
                    # Per-ticker time: ~3-5s vs ~90s sequential on Ollama.
                    (
                        technical_signal,
                        fundamental_signal,
                        macro_signal,
                    ) = await asyncio.gather(
                        technical_agent.run(ticker, ingestion),
                        fundamental_agent.run(ticker, ingestion),
                        macro_agent.run(ticker, ingestion),
                    )

                    signals = [technical_signal, fundamental_signal, macro_signal]

                    # Persist signals to DB
                    try:
                        async with session_factory() as session:
                            for s in signals:
                                session.add(Signal(
                                    id=str(uuid.uuid4()),
                                    ticker=ticker,
                                    agent_type=s.agent_type,
                                    market=s.market,
                                    direction_bias=s.direction_bias,
                                    confidence=s.confidence,
                                    key_factors_json=json.dumps(s.key_factors),
                                    risk_factors_json=json.dumps(s.risk_factors),
                                    raw_data_summary=s.raw_data_summary,
                                    generated_at=s.generated_at,
                                ))
                            await session.commit()
                    except Exception as e:
                        logger.error("Signal DB write failed for %s: %s", ticker, e)
                        try:
                            await session.rollback()
                        except Exception:
                            pass

                    # Update cache after successful signal generation
                    if _current_price > 0:
                        await _update_signal_cache(
                            ticker, _current_price, _current_regime, session_factory
                        )

                signals = [technical_signal, fundamental_signal, macro_signal]

                # ── Orchestrator Gemini skip ──────────────────────────────────────────
                # Two conditions independently justify skipping the orchestrator:
                #
                # Condition A (cache hit): signals are unchanged since last generation.
                #   If the orchestrator already said no-trade on these exact signals,
                #   calling it again will produce the same answer. Skip.
                #
                # Condition B (cache miss, same cycle): signals were just regenerated
                #   this cycle (cache was stale) BUT a no-trade already exists from
                #   EARLIER in this same cycle for this ticker. This means a prior
                #   cycle pass already evaluated fresh signals and decided no-trade.
                #   Skip — same fresh signals, same orchestrator, same outcome.
                #
                # Both conditions require the no-trade reason to be signal-based
                # (not RISK_BLOCKED / INSUFFICIENT_ALIGNED / SHORT_SUPPRESSED —
                # those are post-orchestrator gates, not orchestrator decisions).
                #
                # This is the primary Gemini RPD conservation mechanism.
                # Without it, 16 tickers × 1 call = 16 Gemini calls on every
                # cache-cold cycle, exhausting the 19 RPD budget before cycle ends.
                _skip_orch = False
                try:
                    async with session_factory() as _orch_check_session:
                        _today_start_orch = datetime.combine(today_ist(), time.min)
                        _nt_result = await _orch_check_session.execute(
                            select(NoTradeLog).where(
                                NoTradeLog.ticker == ticker,
                                NoTradeLog.created_at >= _today_start_orch,
                                NoTradeLog.no_trade_reason.isnot(None),
                                ~NoTradeLog.no_trade_reason.like("RISK_BLOCKED%"),
                                ~NoTradeLog.no_trade_reason.like("INSUFFICIENT_ALIGNED%"),
                                ~NoTradeLog.no_trade_reason.like("SHORT_SUPPRESSED%"),
                            ).order_by(NoTradeLog.created_at.desc()).limit(1)
                        )
                        _last_nt = _nt_result.scalar_one_or_none()
                        if _last_nt:
                            if _cache_valid:
                                _skip_reason = "cache hit + signal-based no-trade"
                            else:
                                _skip_reason = "cache miss but no-trade already logged this cycle on fresh signals"
                            _skip_orch = True
                            logger.info(
                                "Orchestrator skip: %s — %s at %s (%s). Saving Gemini call.",
                                ticker, _skip_reason,
                                _last_nt.created_at.strftime("%H:%M"),
                                _last_nt.no_trade_reason[:80] if _last_nt.no_trade_reason else "?"
                            )

                except Exception as _orch_skip_err:
                    logger.warning(
                        "Orchestrator skip check failed for %s: %s — proceeding normally",
                        ticker, _orch_skip_err
                    )
                    _skip_orch = False

                if _skip_orch:
                    tracker.no_trade(ticker)
                    continue

                # Orchestrate
                thesis = await orchestrator_agent.run(
                    ticker=ticker,
                    signals=signals,
                    portfolio_value=portfolio_value,
                    open_positions_count=_cycle_open_positions,
                    has_open_positions=_cycle_open_positions > 0,
                    market_regime=market_regime
                )

                # ── Conviction sanity check ──────────────────────────────────
                if thesis is not None and thesis.direction is not None:
                    tech_conf  = technical_signal.confidence
                    fund_conf  = fundamental_signal.confidence
                    macro_conf = macro_signal.confidence

                    active_signals = sum(1 for c in [tech_conf, fund_conf, macro_conf] if c > 0.1)

                    _thesis_bias = (
                        "bullish" if thesis.direction == "long"
                        else "bearish" if thesis.direction == "short"
                        else thesis.direction
                    )

                    # Opposite bias - what would conflict with the thesis
                    _opposite_bias = "bearish" if _thesis_bias == "bullish" else "bullish"

                    # Count signals actively aligned WITH thesis direction
                    aligned = sum(
                        1 for s in [technical_signal, fundamental_signal, macro_signal]
                        if s.confidence > 0.1 and s.direction_bias == _thesis_bias
                    )

                    # Count signals actively OPPOSING thesis direction
                    opposing = sum(
                        1 for s in [technical_signal, fundamental_signal, macro_signal]
                        if s.confidence > 0.1 and s.direction_bias == _opposite_bias
                    )

                    original_conviction = thesis.conviction

                    # Downgrade high→medium if insufficient data
                    if active_signals < 3 and thesis.conviction == "high":
                        thesis.conviction = "medium"
                        logger.info(
                            "Conviction downgraded: %s high→medium "
                            "(only %d/3 signals have data)",
                            ticker, active_signals
                        )
                    # Downgrade to low only if signals are actively OPPOSING, not merely neutral
                    # Rule: 2+ signals opposing = genuine conflict → low
                    # Neutral signals do not conflict - they simply provide no edge
                    elif opposing >= 2 and thesis.conviction in ("high", "medium"):
                        thesis.conviction = "low"
                        logger.info(
                            "Conviction downgraded: %s %s→low "
                            "(%d/3 signals actively opposing %s)",
                            ticker, original_conviction, opposing, thesis.direction
                        )
                    # Also downgrade if zero aligned signals (no signal supports the thesis)
                    # This catches cases where Orchestrator generated a thesis on pure noise
                    elif aligned == 0 and thesis.conviction in ("high", "medium"):
                        thesis.conviction = "low"
                        logger.info(
                            "Conviction downgraded: %s %s→low "
                            "(0/3 signals aligned with %s - no signal support)",
                            ticker, original_conviction, thesis.direction
                        )

                    # ── Minimum aligned signal gate ───────────────────────────
                    # Require at least 2 signals actively aligned with thesis
                    # direction before proceeding to risk agent.
                    # 1 aligned signal = one agent's opinion, not an edge.
                    # This fires after conviction check so conviction downgrades
                    # are already applied - low conviction + 1 aligned = skip.
                    #
                    # NOTE: aligned counts only signals with direction_bias
                    # strictly equal to _thesis_bias ("bullish"/"bearish").
                    # "neutral" signals are neither aligned nor opposing — they
                    # are excluded from both counts. A valid 2-signal setup
                    # (e.g. tech=bearish + macro=bearish + fund=neutral) will
                    # have aligned=2 and pass correctly.
                    # If this gate fires unexpectedly, the log below shows the
                    # exact direction_bias values from each agent to diagnose
                    # whether agents are returning "neutral" instead of a
                    # directional bias that the orchestrator relied on.
                    logger.info(
                        "Signal alignment: %s thesis=%s | "
                        "tech=%s(%.2f) fund=%s(%.2f) macro=%s(%.2f) | "
                        "aligned=%d opposing=%d active=%d conviction=%s",
                        ticker, _thesis_bias,
                        technical_signal.direction_bias, technical_signal.confidence,
                        fundamental_signal.direction_bias, fundamental_signal.confidence,
                        macro_signal.direction_bias, macro_signal.confidence,
                        aligned, opposing, active_signals, thesis.conviction,
                    )
                    if aligned < 2:
                        logger.info(
                            "Skipping %s - only %d/3 signals aligned with %s "
                            "(minimum 2 required). No risk agent call.",
                            ticker, aligned, thesis.direction
                        )
                        tracker.no_trade(ticker)
                        try:
                            _nt_weak = NoTradeLog(
                                ticker=ticker,
                                cycle_date=today_ist(),
                                tech_bias=technical_signal.direction_bias,
                                tech_conf=technical_signal.confidence,
                                fund_bias=fundamental_signal.direction_bias,
                                fund_conf=fundamental_signal.confidence,
                                macro_bias=macro_signal.direction_bias,
                                macro_conf=macro_signal.confidence,
                                no_trade_reason=(
                                    f"INSUFFICIENT_ALIGNED_SIGNALS: "
                                    f"{aligned}/3 aligned with {thesis.direction}"
                                ),
                                would_trade_if="2+ signals aligned with thesis direction",
                                market_regime=market_regime.get("trend"),
                                signal_agreement=thesis.signal_agreement,
                                pe_ratio=(
                                    ingestion.fundamentals.pe_ratio
                                    if ingestion.fundamentals else None
                                ),
                                sector=(
                                    ingestion.fundamentals.sector
                                    if ingestion.fundamentals else None
                                ),
                                news_count=len(ingestion.news) if ingestion.news else 0,
                            )
                            async with session_factory() as _nt_session:
                                _nt_session.add(_nt_weak)
                                await _nt_session.commit()
                        except Exception as _nt_err:
                            logger.warning(
                                "NoTradeLog write failed (weak alignment) for %s: %s",
                                ticker, str(_nt_err)
                            )
                        continue

                # ── Short suppression gate ────────────────────────────────────
                # Historical replay shows short conditions have no systemic edge
                # in bullish or sideways regimes - Nifty 50's upward drift
                # erodes short P&L. Only allow shorts in confirmed bear regimes.
                if (
                    thesis is not None
                    and thesis.direction == "short"
                    and market_regime.get("trend", "unknown") in
                        ("bull_trend", "sideways", "unknown")
                ):
                    logger.info(
                        "Short thesis suppressed: %s - regime is '%s'. "
                        "Short edge only exists in confirmed bear regimes. "
                        "Logging as no-trade.",
                        ticker, market_regime.get("trend", "unknown")
                    )
                    tracker.no_trade(ticker)
                    try:
                        _nt_short = NoTradeLog(
                            ticker=ticker,
                            cycle_date=today_ist(),
                            tech_bias=technical_signal.direction_bias,
                            tech_conf=technical_signal.confidence,
                            fund_bias=fundamental_signal.direction_bias,
                            fund_conf=fundamental_signal.confidence,
                            macro_bias=macro_signal.direction_bias,
                            macro_conf=macro_signal.confidence,
                            no_trade_reason=(
                                f"SHORT_SUPPRESSED: regime='"
                                f"{market_regime.get('trend', 'unknown')}' "
                                f"- short edge only in 'bear_trend' regime"
                            ),
                            would_trade_if="market_regime == 'bear_trend'",
                            market_regime=market_regime.get("trend"),
                            signal_agreement=thesis.signal_agreement,
                            pe_ratio=(
                                ingestion.fundamentals.pe_ratio
                                if ingestion.fundamentals else None
                            ),
                            sector=(
                                ingestion.fundamentals.sector
                                if ingestion.fundamentals else None
                            ),
                            news_count=len(ingestion.news) if ingestion.news else 0,
                        )
                        async with session_factory() as _nt_session:
                            _nt_session.add(_nt_short)
                            await _nt_session.commit()
                    except Exception as _nt_err:
                        logger.warning(
                            "NoTradeLog write failed (short suppressed) "
                            "for %s: %s", ticker, _nt_err
                        )
                    continue

                if thesis is None:
                    logger.info("No trade thesis for %s", ticker)
                    tracker.no_trade(ticker)

                    # ── No-trade journal insert ──────────────────────────────
                    try:
                        _parsed = getattr(orchestrator_agent, "_last_no_trade_parsed", {}) or {}
                        orchestrator_agent._last_no_trade_parsed = {}
                        _raw_reason = _parsed.get("no_trade_reason") or ""
                        _would_trade_if = None
                        if "would trade if:" in _raw_reason:
                            _would_trade_if = _raw_reason.split("would trade if:")[-1].strip()

                        _nt_entry = NoTradeLog(
                            ticker=ticker,
                            cycle_date=today_ist(),
                            tech_bias=technical_signal.direction_bias,
                            tech_conf=technical_signal.confidence,
                            fund_bias=fundamental_signal.direction_bias,
                            fund_conf=fundamental_signal.confidence,
                            macro_bias=macro_signal.direction_bias,
                            macro_conf=macro_signal.confidence,
                            no_trade_reason=_raw_reason or None,
                            would_trade_if=_would_trade_if,
                            market_regime=_parsed.get("market_regime"),
                            signal_agreement=_parsed.get("signal_agreement"),
                            pe_ratio=(
                                ingestion.fundamentals.pe_ratio
                                if ingestion.fundamentals else None
                            ),
                            sector=(
                                ingestion.fundamentals.sector
                                if ingestion.fundamentals else None
                            ),
                            news_count=len(ingestion.news) if ingestion.news else 0,
                        )
                        async with session_factory() as _nt_session:
                            _nt_session.add(_nt_entry)
                            await _nt_session.commit()
                        logger.debug(
                            "No-trade logged: %s tech=%s/%.2f fund=%s/%.2f macro=%s/%.2f regime=%s",
                            ticker,
                            technical_signal.direction_bias, technical_signal.confidence,
                            fundamental_signal.direction_bias, fundamental_signal.confidence,
                            macro_signal.direction_bias, macro_signal.confidence,
                            _parsed.get("market_regime", "?"),
                        )
                    except Exception as _nt_err:
                        logger.warning(
                            "No-trade journal write failed for %s: %s",
                            ticker, str(_nt_err)
                        )

                    continue

                # Sector exposure
                ticker_sector = (
                    ingestion.fundamentals.sector
                    if ingestion.fundamentals else "Unknown"
                )
                sector_exposure_pct = _compute_sector_exposure(
                    positions, ticker_sector, portfolio_value
                )

                # Trade history count for Kelly sizing
                async with session_factory() as session:
                    approved, thesis, evaluation = await risk_agent.run(
                        thesis=thesis,
                        portfolio_value=portfolio_value,
                        available_cash=_cycle_available_cash,
                        open_positions_count=_cycle_open_positions,
                        sector_exposure_pct=sector_exposure_pct,
                        ticker_sector=ticker_sector or "Unknown",
                        session=session
                    )

                # Save thesis regardless of approval
                async with session_factory() as session:
                    session.add(thesis)
                    await session.commit()

                if approved:
                    _auto_approved = False

                    # ── Capital rotation check ────────────────────────────────
                    # If cash is too low for normal entry but thesis is strong,
                    # attempt to rotate from weakest open position.
                    # Only fires when cash is genuinely constrained.
                    _rotation_attempted = False
                    if (
                        _cycle_available_cash < _MIN_POSITION_VALUE
                        and execution_agent is not None
                        and _cycle_open_positions > 0
                    ):
                        _rotation_attempted = await _attempt_capital_rotation(
                            ticker=ticker,
                            thesis=thesis,
                            aligned_signals=aligned,
                            portfolio_value=portfolio_value,
                            available_cash=_cycle_available_cash,
                            session_factory=session_factory,
                            execution_agent=execution_agent,
                            ws_manager=ws_manager,
                        )
                        if _rotation_attempted:
                            tracker.thesis_generated(ticker, approved=True, auto_approved=True)
                            logger.info(
                                "Capital rotation completed for %s - "
                                "skipping normal approval flow",
                                ticker
                            )
                            continue  # skip normal auto-approval, rotation handled it

                    _rr = thesis.risk_reward_ratio or 0.0
                    _high_conv = (
                        thesis.conviction == "high"
                        and thesis.signal_agreement == "strong"
                        and technical_signal.confidence >= 0.55
                        and fundamental_signal.confidence >= 0.55
                        and macro_signal.confidence >= 0.55
                    )
                    _medium_conv = (
                        thesis.conviction == "medium"
                        and aligned >= 2                   
                        and _rr >= 1.6
                        and not market_regime.get("earnings_proximity", False)
                        and technical_signal.confidence >= 0.60
                        and fundamental_signal.confidence >= 0.45
                        and macro_signal.confidence >= 0.60
                        and not (
                            fundamental_signal.direction_bias not in ("neutral", _thesis_bias)
                            and fundamental_signal.confidence >= 0.55
                        )
                    )
                    if (
                        auto_approve_high_conviction
                        and execution_agent is not None
                        and (_high_conv or _medium_conv)
                    ):
                        try:
                            _conv_path = "high_conviction" if _high_conv else "medium_conviction_rr"
                            logger.info(
                                "AUTO-APPROVAL: %s %s conviction=%s R:R=%.2f path=%s",
                                thesis.ticker, thesis.direction,
                                thesis.conviction, thesis.risk_reward_ratio or 0,
                                _conv_path
                            )
                            # Write audit fields before execution so they're
                            # persisted even if execution fails partway through
                            async with session_factory() as _audit_session:
                                _audit_thesis = await _audit_session.get(
                                    TradeThesis, thesis.id
                                )
                                if _audit_thesis:
                                    _audit_thesis.approved_by    = "auto"
                                    _audit_thesis.approval_notes = (
                                        f"AUTO_APPROVED: {_conv_path} threshold met. "
                                        f"R:R={thesis.risk_reward_ratio or 0:.3f} "
                                        f"tech={technical_signal.confidence:.2f} "
                                        f"fund={fundamental_signal.confidence:.2f} "
                                        f"macro={macro_signal.confidence:.2f}"
                                    )
                                    _audit_thesis.status = "approved"  
                                    await _audit_session.commit()

                            # Also update in-memory object so execute_approved_thesis sees it
                            thesis.status = "approved"  

                            async with session_factory() as session:
                                trade = await execution_agent.execute_approved_thesis(
                                    thesis=thesis,
                                    session=session
                                )
                            if trade:
                                _auto_approved = True
                                logger.info(
                                    "AUTO-APPROVAL executed: %s %s shares=%d "
                                    "entry=₹%.2f stop=₹%.2f target=₹%.2f",
                                    thesis.ticker, thesis.direction,
                                    trade.shares, trade.entry_price,
                                    thesis.stop_loss, thesis.take_profit
                                )

                                # ── Update cycle-local portfolio ledger ───────
                                # Decrement available cash by reserved amount so
                                # subsequent theses in this cycle are sized against
                                # remaining capital, not the original full balance.
                                # Use entry_price_target × shares as conservative
                                # reservation (async fill may differ slightly).
                                _cash_reserved = round(
                                    thesis.entry_price_target * thesis.position_size_shares, 2
                                )
                                _cycle_available_cash = max(
                                    0.0,
                                    _cycle_available_cash - _cash_reserved
                                )
                                _cycle_open_positions += 1
                                logger.info(
                                    "Cycle ledger updated after %s approval: "
                                    "cash_reserved=₹%.2f cycle_cash_remaining=₹%.2f "
                                    "cycle_positions=%d/%d",
                                    thesis.ticker, _cash_reserved,
                                    _cycle_available_cash,
                                    _cycle_open_positions, _regime_cap
                                )

                                if ws_manager:
                                    await ws_manager.broadcast({
                                        "type": "auto_approved_trade",
                                        "thesis_id": thesis.id,
                                        "ticker": thesis.ticker,
                                        "direction": thesis.direction,
                                        "conviction": thesis.conviction,
                                        "message": (
                                            f"AUTO-APPROVED: {thesis.ticker} "
                                            f"{thesis.direction} - high conviction "
                                            f"with all signals aligned"
                                        )
                                    })
                            else:
                                logger.warning(
                                    "AUTO-APPROVAL: execute_thesis returned None for %s",
                                    thesis.ticker
                                )
                        except Exception as _ae:
                            logger.error(
                                "AUTO-APPROVAL failed for %s: %s - "
                                "thesis remains pending for manual review",
                                thesis.ticker, str(_ae)
                            )

                    tracker.thesis_generated(
                        ticker, approved=True, auto_approved=_auto_approved
                    )
                    if not _auto_approved:
                        logger.info(
                            "New thesis pending review: %s %s conviction=%s R:R=%.2f",
                            thesis.ticker, thesis.direction,
                            thesis.conviction,
                            thesis.risk_reward_ratio or 0
                        )
                        if ws_manager:
                            await ws_manager.broadcast({
                                "type": "new_thesis",
                                "thesis_id": thesis.id,
                                "ticker": thesis.ticker,
                                "direction": thesis.direction,
                                "conviction": thesis.conviction
                            })
                else:
                    logger.info(
                        "Thesis blocked by risk agent for %s: %s",
                        ticker, thesis.rejected_reason
                    )
                    tracker.thesis_generated(ticker, approved=False)

                    # ── NoTradeLog for risk-blocked theses ───────────────────
                    # Thesis is saved to DB above but no position is taken.
                    # Log it so the no_trade_log table has a complete picture
                    # of every ticker the system decided not to enter, and why.
                    # Prefixed RISK_BLOCKED: to distinguish from orchestrator
                    # no-trade decisions in the same table.
                    try:
                        _nt_risk = NoTradeLog(
                            ticker=ticker,
                            cycle_date=today_ist(),
                            tech_bias=technical_signal.direction_bias,
                            tech_conf=technical_signal.confidence,
                            fund_bias=fundamental_signal.direction_bias,
                            fund_conf=fundamental_signal.confidence,
                            macro_bias=macro_signal.direction_bias,
                            macro_conf=macro_signal.confidence,
                            no_trade_reason=f"RISK_BLOCKED: {thesis.rejected_reason or 'unknown'}",
                            would_trade_if=None,
                            market_regime=market_regime.get("trend"),
                            signal_agreement=thesis.signal_agreement,
                            pe_ratio=(
                                ingestion.fundamentals.pe_ratio
                                if ingestion.fundamentals else None
                            ),
                            sector=(
                                ingestion.fundamentals.sector
                                if ingestion.fundamentals else None
                            ),
                            news_count=len(ingestion.news) if ingestion.news else 0,
                        )
                        async with session_factory() as _nt_session:
                            _nt_session.add(_nt_risk)
                            await _nt_session.commit()
                    except Exception as _nt_err:
                        logger.warning(
                            "NoTradeLog write failed (risk-blocked) for %s: %s",
                            ticker, str(_nt_err)
                        )

            except Exception as e:
                logger.error(
                    "Error processing ticker %s in analysis cycle: %s",
                    ticker, str(e)
                )
                continue

        # Save cycle summary to SQLite
        await tracker.save(session_factory)

        if ws_manager:
            await ws_manager.broadcast({
                "type": "cycle_complete",
                "tickers_processed": len(tickers),
                "theses_generated": tracker._theses_approved,
                "timestamp": now_ist().isoformat()
            })

        logger.info("=== Analysis cycle complete: %d tickers ===", len(tickers))

    except Exception as e:
        logger.error("Analysis cycle critical error: %s", str(e))


async def run_position_monitor(execution_agent, session_factory, ws_manager=None):
    """
    Monitor open positions every 5 minutes during market hours.

    Sequence (order matters):
      1. simulate_pending_fills()  — check pending limit orders against OHLCV,
                                     mark filled ones, cancel EOD-expired ones
      2. process_filled_entries()  — for newly-filled entries: place stop,
                                     deduct cash, create PaperPosition + Trade
      3. monitor_positions()       — check existing open trades for stop/target
                                     triggers, trailing stop updates, reversal checks
    """
    if not execution_agent._calendar.is_market_open_now():
        return

    if await check_halt_flag(session_factory):
        return

    # ── Step 1: simulate pending limit order fills ────────────────────────────
    try:
        filled_order_ids = await execution_agent._broker.simulate_pending_fills()
        if filled_order_ids:
            logger.info(
                "run_position_monitor: %d pending orders filled this tick: %s",
                len(filled_order_ids), filled_order_ids
            )
    except Exception as e:
        logger.error("simulate_pending_fills error: %s", str(e))
        filled_order_ids = []

    # ── Step 2: process confirmed fills → Trade + stop + PaperPosition ────────
    try:
        async with session_factory() as session:
            new_trades = await execution_agent.process_filled_entries(session)

        if new_trades and ws_manager:
            for trade in new_trades:
                await ws_manager.broadcast({
                    "type": "trade_opened",
                    "trade_id": trade.id,
                    "ticker": trade.ticker,
                    "direction": trade.direction,
                    "entry_price": trade.entry_price,
                    "message": (
                        f"Entry filled: {trade.ticker} {trade.direction} "
                        f"@ ₹{trade.entry_price:.2f}"
                    )
                })
    except Exception as e:
        logger.error("process_filled_entries error: %s", str(e))

    # ── Step 3: monitor existing open positions ───────────────────────────────
    try:
        async with session_factory() as session:
            triggered = await execution_agent.monitor_positions(session)

        if triggered and ws_manager:
            for trade_id in triggered:
                await ws_manager.broadcast({
                    "type": "trade_closed",
                    "trade_id": trade_id
                })
    except Exception as e:
        logger.error("Position monitor error: %s", str(e))


async def run_quota_reset(quota_manager):
    """Reset LLM quota counters at midnight."""
    logger.info("Running daily quota reset")
    try:
        await quota_manager.reset_daily()
        status = await quota_manager.get_status()
        for tier, info in status.items():
            if info.get("pct_used", 0) >= 80:
                logger.warning(
                    "Quota warning: tier=%s used=%d/%d (%.0f%%)",
                    tier, info["calls_used"], info["calls_limit"], info["pct_used"]
                )
    except Exception as e:
        logger.error("Quota reset error: %s", str(e))


async def run_review_pending(review_agent, session_factory):
    """Review any closed trades that haven't been reviewed yet."""
    try:
        async with session_factory() as session:
            result = await session.execute(
                select(Trade).where(
                    Trade.status.in_(["closed", "stopped_out"]),
                    Trade.review_completed == 0
                )
            )
            unreviewed = result.scalars().all()

        for trade in unreviewed:
            logger.info("Running review for trade: %s", trade.id)
            try:
                async with session_factory() as session:
                    await review_agent.run(trade.id, session)
            except Exception as e:
                logger.error("Review failed for trade %s: %s", trade.id, str(e))

    except Exception as e:
        logger.error("Review sweep error: %s", str(e))


async def run_weekly_summary(session_factory, ws_manager=None):
    """Generate weekly performance summary."""
    logger.info("Generating weekly summary")
    try:
        async with session_factory() as session:
            from sqlalchemy import func
            result = await session.execute(
                select(
                    func.count(Trade.id).label("total_trades"),
                    func.sum(Trade.net_pnl).label("total_net_pnl"),
                    func.sum(Trade.gross_pnl).label("total_gross_pnl")
                ).where(Trade.status.in_(["closed", "stopped_out"]))
            )
            row = result.one_or_none()
            summary = {
                "total_trades":    row.total_trades    or 0 if row else 0,
                "total_net_pnl":   round(row.total_net_pnl   or 0, 2) if row else 0,
                "total_gross_pnl": round(row.total_gross_pnl or 0, 2) if row else 0,
                "generated_at": now_ist().isoformat()
            }

        logger.info("Weekly summary: %s", summary)
        if ws_manager:
            await ws_manager.broadcast({"type": "weekly_summary", **summary})

    except Exception as e:
        logger.error("Weekly summary error: %s", str(e))


# Sector map - mirrors the one in analysis_agent.py
_TICKER_SECTOR_MAP = {
            # ── Energy ────────────────────────────────────────────────────────
            "RELIANCE":    "Energy",
            "ONGC":        "Energy",
            "BPCL":        "Energy",
            "NTPC":        "Energy",
            "POWERGRID":   "Energy",
            "ADANIGREEN":  "Energy",
            "COALINDIA":   "Energy",
            "IOC":         "Energy",
            "GAIL":        "Energy",
            "TATAPOWER":   "Energy",
 
            # ── Technology ────────────────────────────────────────────────────
            "TCS":         "Technology",
            "INFY":        "Technology",
            "WIPRO":       "Technology",
            "HCLTECH":     "Technology",
            "TECHM":       "Technology",
            "LTIM":        "Technology",
            "MPHASIS":     "Technology",
            "PERSISTENT":  "Technology",
            "COFORGE":     "Technology",
 
            # ── Financials ────────────────────────────────────────────────────
            "HDFCBANK":    "Financials",
            "ICICIBANK":   "Financials",
            "KOTAKBANK":   "Financials",
            "AXISBANK":    "Financials",
            "SBIN":        "Financials",
            "INDUSINDBK":  "Financials",
            "BAJFINANCE":  "Financials",
            "BAJAJFINSV":  "Financials",
            "BANDHANBNK":  "Financials",
            "FEDERALBNK":  "Financials",
            "IDFCFIRSTB":  "Financials",
            "PNB":         "Financials",
            "BANKBARODA":  "Financials",
            "CANBK":       "Financials",
            "CHOLAFIN":    "Financials",
            "MUTHOOTFIN":  "Financials",
            "SHRIRAMFIN":  "Financials",
            "HDFCLIFE":    "Financials",
            "SBILIFE":     "Financials",
            "ICICIPRULI":  "Financials",
            "ICICIGI":     "Financials",
 
            # ── Automobile ────────────────────────────────────────────────────
            "MARUTI":      "Automobile",
            "TMPV":  "Automobile",
            "M&M":         "Automobile",
            "BAJAJ-AUTO":  "Automobile",
            "HEROMOTOCO":  "Automobile",
            "EICHERMOT":   "Automobile",
            "ASHOKLEY":    "Automobile",
            "TIINDIA":     "Automobile",
            "BOSCHLTD":    "Automobile",
 
            # ── Healthcare ────────────────────────────────────────────────────
            "SUNPHARMA":   "Healthcare",
            "DRREDDY":     "Healthcare",
            "CIPLA":       "Healthcare",
            "DIVISLAB":    "Healthcare",
            "APOLLOHOSP":  "Healthcare",
            "BIOCON":      "Healthcare",
            "LUPIN":       "Healthcare",
            "AUROPHARMA":  "Healthcare",
            "MAXHEALTH":   "Healthcare",
            "FORTIS":      "Healthcare",
 
            # ── FMCG ──────────────────────────────────────────────────────────
            "HINDUNILVR":  "FMCG",
            "ITC":         "FMCG",
            "NESTLEIND":   "FMCG",
            "BRITANNIA":   "FMCG",
            "TATACONSUM":  "FMCG",
            "DABUR":       "FMCG",
            "MARICO":      "FMCG",
            "COLPAL":      "FMCG",
            "GODREJCP":    "FMCG",
            "EMAMILTD":    "FMCG",
 
            # ── Metals ────────────────────────────────────────────────────────
            "TATASTEEL":   "Metals",
            "JSWSTEEL":    "Metals",
            "HINDALCO":    "Metals",
            "VEDL":        "Metals",
            "SAIL":        "Metals",
            "NMDC":        "Metals",
            "NATIONALUM":  "Metals",
 
            # ── Materials ─────────────────────────────────────────────────────
            "ULTRACEMCO":  "Materials",
            "GRASIM":      "Materials",
            "ASIANPAINT":  "Materials",
            "SHREECEM":    "Materials",
            "AMBUJACEM":   "Materials",
            "ACC":         "Materials",
            "BERGERPAINTS":"Materials",
            "PIDILITIND":  "Materials",
            "ATUL":        "Materials",
            "DEEPAKNITR":  "Materials",
 
            # ── Industrials ───────────────────────────────────────────────────
            "LT":          "Industrials",
            "SIEMENS":     "Industrials",
            "ABB":         "Industrials",
            "BHEL":        "Industrials",
            "HAVELLS":     "Industrials",
            "ADANIPORTS":  "Industrials",
            "ADANIENT":    "Industrials",
            "DELHIVERY":   "Industrials",
 
            # ── Consumer ──────────────────────────────────────────────────────
            "TITAN":       "Consumer",
            "DMART":       "Consumer",
            "TRENT":       "Consumer",
            "NYKAA":       "Consumer",
            "ZOMATO":      "Consumer",
 
            # ── Telecom ───────────────────────────────────────────────────────
            "BHARTIARTL":  "Telecom",
            "VODAFONEIDEA":"Telecom",
 
            # ── Real Estate ───────────────────────────────────────────────────
            "DLF":         "Real Estate",
            "GODREJPROP":  "Real Estate",
            "OBEROIRLTY":  "Real Estate",
            "PRESTIGE":    "Real Estate",
        }

def _compute_sector_exposure(
    positions, ticker_sector: str, portfolio_value: float
) -> float:
    """
    Compute what percentage of portfolio is already in ticker_sector.
    Uses market_value from Position objects.
    Falls back to ticker sector map when position.sector is unavailable.
    """
    if not positions or not ticker_sector or portfolio_value <= 0:
        return 0.0

    sector_value = 0.0
    for p in positions:
        # Get sector for this position - try attribute first, then map
        pos_sector = getattr(p, "sector", None)
        if not pos_sector:
            pos_sector = _TICKER_SECTOR_MAP.get(p.ticker.upper())
        if pos_sector and pos_sector.lower() == ticker_sector.lower():
            sector_value += getattr(p, "market_value", 0.0)

    exposure = sector_value / portfolio_value
    if exposure > 0:
        logger.debug(
            "Sector exposure: sector=%s exposure=%.1f%% value=%.2f portfolio=%.2f",
            ticker_sector, exposure * 100, sector_value, portfolio_value
        )
    return round(exposure, 4)