"""
agents/analysis_agent.py — AnalysisAgent
Runs specialist analysis (technical/fundamental/macro) on normalized data.
Uses pandas-ta for indicator computation. Calls Tier 1 (Ollama) LLM.
Three instances run sequentially per cycle — never parallel.
No broker or data SDK imports.
"""
import json
import logging
import os
from typing import Optional

import pandas as pd
import pandas_ta as ta

from utils.time_utils import now_ist_naive
from agents.base_agent import BaseAgent
from agents.data_ingestion_agent import IngestionResult
from llm.router import LLMRouter
from utils.input_archive import ArchivingRouter
from models.signal import SignalOutput
from market_data.indicators import compute_full_indicators
from config import settings

logger = logging.getLogger(__name__)

_PROMPT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "prompts")


def _load_prompt(filename: str) -> str:
    path = os.path.join(_PROMPT_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _safe_float(val) -> Optional[float]:
    try:
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return None
        return round(float(val), 4)
    except (TypeError, ValueError):
        return None


def _parse_llm_json(text: str, agent_type: str) -> dict:
    """
    Parse JSON from LLM output, stripping markdown fences if present.
    Raises json.JSONDecodeError on failure — callers must handle this
    and retry or return a degraded signal. Never silently returns {}.
    """
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        # Some providers prepend a short explanation even when JSON was
        # requested. Accept exactly one complete object in that wrapper, but
        # never attempt to repair an incomplete/truncated object.
        decoder = json.JSONDecoder()
        start = text.find("{")
        if start >= 0:
            try:
                value, end = decoder.raw_decode(text, start)
                if isinstance(value, dict) and not text[end:].strip().strip("`"):
                    return value
            except json.JSONDecodeError:
                pass
        logger.error(
            "JSON parse error for %s: %s\nRaw text (first 500 chars): %s",
            agent_type, str(e), text[:500]
        )
        raise  # Caller handles retry — never silently return {}


class AnalysisAgent(BaseAgent):
    """
    Specialist analysis agent. Run as three separate instances:
    - AnalysisAgent("technical")
    - AnalysisAgent("fundamental")
    - AnalysisAgent("macro")
    
    Always run sequentially. The LLM router enforces Ollama sequential lock.
    """

    def __init__(self, analysis_type: str, llm_router: LLMRouter, calendar=None):
        """
        analysis_type: "technical", "fundamental", or "macro"
        calendar: MarketCalendarInterface — required for macro agent only
        """
        assert analysis_type in ("technical", "fundamental", "macro"), \
            f"Invalid analysis_type: {analysis_type}"
        super().__init__(f"AnalysisAgent.{analysis_type}")
        self._type = analysis_type
        self._router = ArchivingRouter(llm_router, self.name)
        self._calendar = calendar  # Only used by macro agent
        self._system_prompt = _load_prompt(f"{analysis_type}_analysis.txt")

    async def run(self, ticker: str, ingestion_result: IngestionResult) -> SignalOutput:
        """
        Run analysis on ingested data for a single ticker.
        Returns SignalOutput with direction bias, confidence, and key factors.
        """
        self._log_run_start(f"ticker={ticker} type={self._type}")

        if self._type == "technical":
            result = await self._run_technical(ticker, ingestion_result)
        elif self._type == "fundamental":
            result = await self._run_fundamental(ticker, ingestion_result)
        elif self._type == "macro":
            result = await self._run_macro(ticker, ingestion_result)
        else:
            raise ValueError(f"Unknown analysis type: {self._type}")

        self._log_run_end(success=True, summary=f"{result.direction_bias} conf={result.confidence}")
        return result

    # ─────────────────────────────────────────────────────────────────────────
    # Technical Analysis
    # ─────────────────────────────────────────────────────────────────────────

    def _interpret_indicators(self, ind: dict) -> dict:
        """
        Convert raw indicator values into deterministic interpretations.
        Every interpretation is a pure function of the numbers — no LLM involved.
        The LLM receives these interpretations and synthesizes them, not the raw values.
        This eliminates signal instability: same data always produces same interpretation.
        """
        interp = {}
        price = ind.get("current_price") or 0.0

        # ── RSI ──────────────────────────────────────────────────────────────
        rsi = ind.get("rsi_14")
        if rsi is not None:
            if rsi >= 70:
                rsi_signal = "overbought"
                rsi_bias = "bearish_warning"
            elif rsi <= 30:
                rsi_signal = "oversold"
                rsi_bias = "bullish_warning"
            elif rsi >= 55:
                rsi_signal = "bullish_momentum"
                rsi_bias = "bullish"
            elif rsi <= 45:
                rsi_signal = "bearish_momentum"
                rsi_bias = "bearish"
            else:
                rsi_signal = "neutral_zone"
                rsi_bias = "neutral"
            interp["rsi"] = {
                "value": round(rsi, 1),
                "signal": rsi_signal,
                "bias": rsi_bias
            }

        # ── MACD ─────────────────────────────────────────────────────────────
        macd_hist = ind.get("macd_histogram")
        macd_hist_prev = ind.get("macd_histogram_prev")
        macd_line = ind.get("macd_line")
        macd_sig = ind.get("macd_signal")
        if macd_hist is not None:
            hist_rising = (
                macd_hist > macd_hist_prev
                if macd_hist_prev is not None else None
            )
            above_zero = macd_hist > 0
            if above_zero and hist_rising:
                macd_signal = "bullish_accelerating"
                macd_bias = "bullish"
            elif above_zero and not (hist_rising is True):
                macd_signal = "bullish_decelerating"
                macd_bias = "neutral_bullish"
            elif not above_zero and hist_rising is False:
                macd_signal = "bearish_accelerating"
                macd_bias = "bearish"
            elif not above_zero and hist_rising:
                macd_signal = "bearish_recovering"
                macd_bias = "neutral_bearish"
            else:
                macd_signal = "neutral"
                macd_bias = "neutral"

            # Crossover detection
            crossover = None
            if macd_line is not None and macd_sig is not None:
                if macd_line > macd_sig and macd_hist > 0:
                    crossover = "bullish_crossover_confirmed"
                elif macd_line < macd_sig and macd_hist < 0:
                    crossover = "bearish_crossover_confirmed"

            interp["macd"] = {
                "histogram": round(macd_hist, 4),
                "histogram_rising": hist_rising,
                "above_zero": above_zero,
                "signal": macd_signal,
                "bias": macd_bias,
                "crossover": crossover
            }

        # ── EMA TREND ────────────────────────────────────────────────────────
        ema20 = ind.get("ema_20")
        ema50 = ind.get("ema_50")
        ema200 = ind.get("ema_200")
        if price and ema20:
            above_ema20 = price > ema20
            above_ema50 = price > ema50 if ema50 else None
            above_ema200 = price > ema200 if ema200 else None

            # EMA alignment
            if ema20 and ema50 and ema200:
                if ema20 > ema50 > ema200:
                    ema_alignment = "bullish_stack"
                    trend_bias = "bullish"
                elif ema20 < ema50 < ema200:
                    ema_alignment = "bearish_stack"
                    trend_bias = "bearish"
                else:
                    ema_alignment = "mixed"
                    trend_bias = "neutral"
            elif ema20 and ema50:
                if ema20 > ema50:
                    ema_alignment = "short_term_bullish"
                    trend_bias = "bullish"
                else:
                    ema_alignment = "short_term_bearish"
                    trend_bias = "bearish"
            else:
                ema_alignment = "insufficient_data"
                trend_bias = "neutral"

            # Price vs key EMAs
            price_vs_ema = []
            if above_ema20 is not None:
                price_vs_ema.append(f"{'above' if above_ema20 else 'below'} EMA20({round(ema20, 2)})")
            if above_ema50 is not None:
                price_vs_ema.append(f"{'above' if above_ema50 else 'below'} EMA50({round(ema50, 2)})")
            if above_ema200 is not None:
                price_vs_ema.append(f"{'above' if above_ema200 else 'below'} EMA200({round(ema200, 2)})")

            interp["ema_trend"] = {
                "alignment": ema_alignment,
                "bias": trend_bias,
                "price_vs_emas": price_vs_ema,
                "ema20": round(ema20, 2) if ema20 else None,
                "ema50": round(ema50, 2) if ema50 else None,
                "ema200": round(ema200, 2) if ema200 else None,
            }

        # ── BOLLINGER BANDS ──────────────────────────────────────────────────
        bb_upper = ind.get("bb_upper")
        bb_lower = ind.get("bb_lower")
        bb_mid = ind.get("bb_mid")
        bb_pct_b = ind.get("bb_pct_b")
        bb_bw = ind.get("bb_bandwidth")
        if bb_upper and bb_lower and price:
            if bb_pct_b is not None:
                if bb_pct_b >= 1.0:
                    bb_position = "above_upper_band"
                    bb_bias = "overbought_warning"
                elif bb_pct_b >= 0.8:
                    bb_position = "near_upper_band"
                    bb_bias = "bullish_extended"
                elif bb_pct_b <= 0.0:
                    bb_position = "below_lower_band"
                    bb_bias = "oversold_warning"
                elif bb_pct_b <= 0.2:
                    bb_position = "near_lower_band"
                    bb_bias = "bearish_extended"
                else:
                    bb_position = "mid_band"
                    bb_bias = "neutral"
            else:
                bb_position = "unknown"
                bb_bias = "neutral"

            squeeze = bb_bw < 0.1 if bb_bw is not None else None

            interp["bollinger"] = {
                "position": bb_position,
                "bias": bb_bias,
                "pct_b": round(bb_pct_b, 3) if bb_pct_b is not None else None,
                "bandwidth": round(bb_bw, 4) if bb_bw is not None else None,
                "squeeze": squeeze,
                "upper": round(bb_upper, 2),
                "lower": round(bb_lower, 2),
            }

        # ── VOLUME ───────────────────────────────────────────────────────────
        vol_ratio = ind.get("volume_ratio")
        if vol_ratio is not None:
            if vol_ratio >= 2.0:
                vol_signal = "very_high_volume"
                vol_confirms = "strong_confirmation"
            elif vol_ratio >= 1.5:
                vol_signal = "high_volume"
                vol_confirms = "confirmation"
            elif vol_ratio >= 0.8:
                vol_signal = "average_volume"
                vol_confirms = "neutral"
            else:
                vol_signal = "low_volume"
                vol_confirms = "weak_move_suspect"
            interp["volume"] = {
                "ratio_vs_20d_avg": round(vol_ratio, 3),
                "signal": vol_signal,
                "confirmation_quality": vol_confirms
            }

        # ── ADX TREND STRENGTH ───────────────────────────────────────────────
        adx = ind.get("adx_14")
        dmp = ind.get("adx_dmp")  # +DI (bullish directional movement)
        dmn = ind.get("adx_dmn")  # -DI (bearish directional movement)
        if adx is not None:
            if adx >= 25:
                adx_strength = "trending"
                adx_note = "trend signals dominate — ignore oscillators"
            elif adx >= 20:
                adx_strength = "weak_trend"
                adx_note = "mild trend — use both trend and oscillator signals"
            else:
                adx_strength = "ranging"
                adx_note = "no trend — oscillators and mean-reversion more relevant"

            di_bias = "neutral"
            if dmp is not None and dmn is not None:
                if dmp > dmn:
                    di_bias = "bullish_directional"
                elif dmn > dmp:
                    di_bias = "bearish_directional"

            interp["adx"] = {
                "value": round(adx, 1),
                "strength": adx_strength,
                "di_bias": di_bias,
                "note": adx_note,
                "+DI": round(dmp, 1) if dmp else None,
                "-DI": round(dmn, 1) if dmn else None,
            }

        # ── RANGE POSITION ───────────────────────────────────────────────────
        range_pos = ind.get("range_position")
        high_20d = ind.get("high_20d")
        low_20d = ind.get("low_20d")
        if range_pos is not None:
            if range_pos >= 0.85:
                range_signal = "near_20d_high"
                range_bias = "breakout_candidate"
            elif range_pos <= 0.15:
                range_signal = "near_20d_low"
                range_bias = "breakdown_or_reversal_candidate"
            elif range_pos >= 0.6:
                range_signal = "upper_half_of_range"
                range_bias = "mild_bullish"
            elif range_pos <= 0.4:
                range_signal = "lower_half_of_range"
                range_bias = "mild_bearish"
            else:
                range_signal = "mid_range"
                range_bias = "neutral"
            interp["range_position"] = {
                "position_in_20d_range": round(range_pos, 3),
                "signal": range_signal,
                "bias": range_bias,
                "20d_high": round(high_20d, 2) if high_20d else None,
                "20d_low": round(low_20d, 2) if low_20d else None,
            }

        # ── EMA SLOPES ───────────────────────────────────────────────────────
        slope_20 = ind.get("ema_20_slope_5d_pct")
        slope_50 = ind.get("ema_50_slope_5d_pct")
        if slope_20 is not None:
            interp["ema_slopes"] = {
                "ema20_slope_5d_pct": round(slope_20, 3),
                "ema50_slope_5d_pct": round(slope_50, 3) if slope_50 else None,
                "ema20_direction": "rising" if slope_20 > 0.05 else "falling" if slope_20 < -0.05 else "flat",
                "ema50_direction": "rising" if slope_50 and slope_50 > 0.05 else "falling" if slope_50 and slope_50 < -0.05 else "flat",
            }

        # ── PRICE MOMENTUM ───────────────────────────────────────────────────
        p1d = ind.get("pct_change_1d")
        p5d = ind.get("pct_change_5d")
        p20d = ind.get("pct_change_20d")
        if p5d is not None:
            if p5d > 3.0:
                momentum_5d = "strong_bullish"
            elif p5d > 1.0:
                momentum_5d = "mild_bullish"
            elif p5d < -3.0:
                momentum_5d = "strong_bearish"
            elif p5d < -1.0:
                momentum_5d = "mild_bearish"
            else:
                momentum_5d = "flat"
            interp["price_momentum"] = {
                "1d_pct": round(p1d, 2) if p1d is not None else None,
                "5d_pct": round(p5d, 2),
                "20d_pct": round(p20d, 2) if p20d is not None else None,
                "momentum_5d_signal": momentum_5d,
                "bias": (                                          # <-- add this
                    "bullish" if "bullish" in momentum_5d
                    else "bearish" if "bearish" in momentum_5d
                    else "neutral"
                ),
            }

        # ── OVERALL SIGNAL SUMMARY ───────────────────────────────────────────
        bias_votes = {"bullish": 0, "bearish": 0, "neutral": 0}
        bias_field_map = {
            "rsi": "bias",
            "macd": "bias",
            "ema_trend": "bias",
            "bollinger": "bias",
            "price_momentum": "bias",
            "adx": "di_bias",          # <-- adx uses di_bias, not bias
            "range_position": "bias",
        }
        for key, field in bias_field_map.items():
            if key in interp:
                b = interp[key].get(field, "neutral")
                if "bullish" in b:
                    bias_votes["bullish"] += 1
                elif "bearish" in b:
                    bias_votes["bearish"] += 1
                else:
                    bias_votes["neutral"] += 1

        dominant = max(bias_votes, key=bias_votes.get)
        interp["signal_summary"] = {
            "bias_votes": bias_votes,
            "dominant_bias": dominant,
            "note": (
                "Synthesize the above interpretations. "
                "Do not recompute from raw values — they are not provided."
            )
        }

        # Include ATR and price for stop sizing (raw values needed here)
        interp["stop_sizing"] = {
            "current_price": round(price, 2) if price else None,
            "atr_14": round(ind.get("atr_14", 0), 4) if ind.get("atr_14") else None,
            "atr_pct_of_price": round(
                ind.get("atr_14", 0) / price * 100, 3
            ) if price and ind.get("atr_14") else None,
        }

        return interp

    async def _run_technical(self, ticker: str, data: IngestionResult) -> SignalOutput:
        if data.ohlcv is None or data.ohlcv.empty:
            return self._default_signal(ticker, "No OHLCV data available")

        indicators = compute_full_indicators(data.ohlcv.copy())
        if not indicators:
            return self._default_signal(ticker, "Could not compute indicators (insufficient data)")

        interpretations = self._interpret_indicators(indicators)

        atr_val = indicators.get("atr_14", 0.0) or 0.0
        price_val = indicators.get("current_price", 0.0) or 0.0

        # NEWS CONTEXT
        news_items = data.news or []
        if news_items:
            headlines = [
                f"  - [{item.source}] {item.headline}"
                for item in news_items[:5]
            ]
            news_context = (
                "\n\nRecent news headlines (last 7 days — use to adjust sentiment, "
                "do not override technical signals):\n"
                + "\n".join(headlines)
            )
        else:
            news_context = ""

        # Stock OI context
        stock_oi = data.stock_oi
        oi_context = ""
        if stock_oi and stock_oi.data_available:
            oi_lines = [
                f"\n\nOptions OI (do not override technical signals — use as confirmation only):",
                f"  PCR: {stock_oi.pcr:.2f} | Bias: {stock_oi.net_oi_bias}",
                f"  Call OI: {stock_oi.total_call_oi:,} | Put OI: {stock_oi.total_put_oi:,}",
            ]
            if stock_oi.unusual_call_strike:
                oi_lines.append(
                    f"  Unusual call OI at strike {stock_oi.unusual_call_strike} "
                    f"(potential resistance)"
                )
            if stock_oi.unusual_put_strike:
                oi_lines.append(
                    f"  Unusual put OI at strike {stock_oi.unusual_put_strike} "
                    f"(potential support)"
                )
            oi_context = "\n".join(oi_lines)

        # Delivery % context
        delivery_context = ""
        dv = data.delivery
        if dv and dv.data_available:
            avg_str = f"{dv.avg_delivery_pct:.1f}%" if dv.avg_delivery_pct else "N/A"
            delivery_context = (
                f"\n\nDelivery data (use as volume conviction filter only):"
                f"\n  Today's delivery %: {dv.delivery_pct:.1f}%"
                f"\n  20-day average: {avg_str}"
                f"\n  Signal: {dv.delivery_signal} | vs average: {dv.vs_avg}"
                f"\n  Interpretation: "
                + (
                    f"Strong conviction — {dv.delivery_pct:.1f}% delivery confirms genuine accumulation"
                    if dv.delivery_signal == "high_conviction" else
                    f"Weak conviction — {dv.delivery_pct:.1f}% delivery suggests speculative activity, treat price move with caution"
                    if dv.delivery_signal == "low_conviction" else
                    f"Normal delivery at {dv.delivery_pct:.1f}% — no strong conviction signal"
                )
            )

        prompt = (
            f"Synthesize the following pre-computed technical signal interpretations for {ticker}.\n"
            f"These interpretations are deterministic — trust them and synthesize into one coherent signal.\n\n"
            f"{json.dumps(interpretations, indent=2)}"
            f"{news_context}"
            f"{oi_context}\n\n"
            f"{delivery_context}\n\n"
            f"Provide your technical analysis signal based on the interpretations above."
        )

        try:
            text, tokens, tier = await self._router.complete(
                prompt=prompt,
                system=self._system_prompt,
                task="technical_analysis"
            )
            # ── JSON parse with one retry on failure ──────────────────────────
            # A parse failure means the LLM returned malformed JSON — not a
            # transport error. Retry once with the same prompt: often the model
            # self-corrects on a second attempt.
            # If retry also fails, return degraded signal with confidence=0.0
            # so downstream gates treat it identically to a transport failure.
            # Never silently return confidence=0.5 (indistinguishable from neutral).
            try:
                parsed = _parse_llm_json(text, "technical")
            except json.JSONDecodeError:
                logger.warning(
                    "Technical JSON parse failed for %s — retrying LLM call once",
                    ticker
                )
                try:
                    text, tokens, tier = await self._router.complete(
                        prompt=prompt,
                        system=self._system_prompt,
                        task="technical_analysis"
                    )
                    parsed = _parse_llm_json(text, "technical")
                except (json.JSONDecodeError, Exception) as retry_err:
                    logger.error(
                        "Technical JSON parse failed on retry for %s: %s — "
                        "returning degraded signal (confidence=0.0)",
                        ticker, str(retry_err)
                    )
                    return self._default_signal(
                        ticker,
                        f"JSON parse failed after retry: {str(retry_err)}"
                    )
            llm_summary = parsed.get("raw_data_summary", "")
            enriched_summary = (
                f"current_price={price_val:.4f} ATR(14)={atr_val:.4f} | {llm_summary}"
            )
            parsed["raw_data_summary"] = enriched_summary
            signal = self._build_signal(ticker, parsed, indicators)
            signal.atr_value = atr_val
            signal.current_price_value = price_val
            return signal
        except Exception as e:
            logger.error("Technical LLM call failed for %s: %s", ticker, str(e))
            return self._default_signal(ticker, f"LLM error: {str(e)}")

        
    # ─────────────────────────────────────────────────────────────────────────
    # Fundamental Analysis
    # ─────────────────────────────────────────────────────────────────────────

    async def _run_fundamental(self, ticker: str, data: IngestionResult) -> SignalOutput:
        """Run fundamental analysis."""
        if data.fundamentals is None:
            return self._default_signal(ticker, "No fundamental data available")

        f = data.fundamentals
        news_summary = []
        for item in data.news[:10]:
            news_summary.append({
                "headline":  item.headline,
                "source":    item.source,
                "sentiment": item.sentiment_hint,
                "published": item.published_at.isoformat() if item.published_at else None
            })

        # Bulk/block deal context
        bulk_deal_context = None
        bd = data.bulk_deals
        if bd and bd.data_available:
            bulk_deal_context = {
                "signal":             bd.signal,
                "net_buy_qty":        bd.net_buy_qty,
                "total_deal_value_cr": bd.total_deal_value_cr,
                "bulk_deals": [
                    {
                        "client": d.client_name,
                        "action": d.buy_sell,
                        "qty":    d.qty,
                        "value_cr": d.deal_value_cr
                    }
                    for d in bd.bulk_deals[:5]   # cap at 5 to avoid prompt bloat
                ],
                "block_deals": [
                    {
                        "client": d.client_name,
                        "action": d.buy_sell,
                        "qty":    d.qty,
                        "value_cr": d.deal_value_cr
                    }
                    for d in bd.block_deals[:5]
                ]
            }


        fundamental_data = {
            "ticker":          f.ticker,
            "pe_ratio":        f.pe_ratio,
            "market_cap":      f.market_cap,
            "revenue_growth":  f.revenue_growth,
            "profit_margin":   f.profit_margin,
            "debt_to_equity":  f.debt_to_equity,
            "sector":          f.sector,
            "industry":        f.industry,
            "week_52_high":    f.week_52_high,
            "week_52_low":     f.week_52_low,
            "recent_news":     news_summary
        }

        if bulk_deal_context:
            fundamental_data["institutional_activity_today"] = bulk_deal_context

        prompt = (
            f"Analyze the following fundamental data and news for {ticker}:\n\n"
            f"{json.dumps(fundamental_data, indent=2)}\n\n"
            "Provide your fundamental analysis signal."
        )

        try:
            text, tokens, tier = await self._router.complete(
                prompt=prompt,
                system=self._system_prompt,
                task="fundamental_analysis"
            )
            try:
                parsed = _parse_llm_json(text, "fundamental")
            except json.JSONDecodeError:
                logger.warning(
                    "Fundamental JSON parse failed for %s — retrying LLM call once",
                    ticker
                )
                try:
                    text, tokens, tier = await self._router.complete(
                        prompt=prompt,
                        system=self._system_prompt,
                        task="fundamental_analysis"
                    )
                    parsed = _parse_llm_json(text, "fundamental")
                except (json.JSONDecodeError, Exception) as retry_err:
                    logger.error(
                        "Fundamental JSON parse failed on retry for %s: %s — "
                        "returning degraded signal (confidence=0.0)",
                        ticker, str(retry_err)
                    )
                    return self._default_signal(
                        ticker,
                        f"JSON parse failed after retry: {str(retry_err)}"
                    )
            raw_summary = (
                f"PE: {f.pe_ratio}, Sector: {f.sector}, "
                f"MarketCap: {f.market_cap}, "
                f"BulkDeal: {bd.signal if bd and bd.data_available else 'none'}"
            )
            return self._build_signal(ticker, parsed, {"summary": raw_summary})
        except Exception as e:
            logger.error("Fundamental LLM call failed for %s: %s", ticker, str(e))
            return self._default_signal(ticker, f"LLM error: {str(e)}")

    # ─────────────────────────────────────────────────────────────────────────
    # Macro Analysis
    # ─────────────────────────────────────────────────────────────────────────

    async def _run_macro(self, ticker: str, data: IngestionResult) -> SignalOutput:
        """Run macro analysis using index data, sector performance, and upcoming events."""
        index_data = data.index_data or {}
        sector_data = data.sector_data or {}

        # Get upcoming events from calendar (market-agnostic)
        upcoming_events = []
        if self._calendar is not None:
            try:
                upcoming_events = self._calendar.get_upcoming_high_impact_events(days_ahead=14)
                # Convert date objects to strings for JSON
                for e in upcoming_events:
                    if hasattr(e.get("date"), "isoformat"):
                        e["date"] = e["date"].isoformat()
            except Exception as ex:
                logger.warning("Could not get upcoming events: %s", str(ex))

        # VIX-equivalent proxy: use SPY ATR as volatility measure if no VIX
        vix_proxy = None
        if "data" in index_data and not index_data["data"].empty:
            try:
                idx_df = index_data["data"].copy()
                for col in ["high", "low", "close"]:
                    if col in idx_df.columns:
                        idx_df[col] = pd.to_numeric(idx_df[col], errors="coerce")
                atr = ta.atr(idx_df["high"], idx_df["low"], idx_df["close"], length=14)
                if atr is not None and len(atr) > 0:
                    last_close = idx_df["close"].iloc[-1]
                    if last_close > 0:
                        vix_proxy = _safe_float(atr.iloc[-1] / last_close * 100)
            except Exception:
                pass

        # Get ticker's sector performance
        ticker_sector = data.fundamentals.sector if data.fundamentals else None

        # Screener.in returns null sector — use manual fallback map for known tickers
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

        if not ticker_sector:
            ticker_sector = _TICKER_SECTOR_MAP.get(ticker.upper())

        sector_pct = sector_data.get(ticker_sector) if ticker_sector else None

        # Compute trend direction explicitly — don't leave it to the model to infer
        benchmark_trend = "neutral"
        b1d = index_data.get("pct_change_1d", 0) or 0
        b5d = index_data.get("pct_change_5d", 0) or 0
        if b5d > 1.5 and b1d > 0:
            benchmark_trend = "bull_trend"
        elif b5d < -1.5 and b1d < 0:
            benchmark_trend = "bear_trend"
        elif abs(b5d) <= 1.5:
            benchmark_trend = "sideways"

        # FII/DII institutional flow
        fii_dii = data.fii_dii_flow
        fii_dii_context = None
        if fii_dii is not None and fii_dii.data_available:
            fii_dii_context = {
                "date": fii_dii.date,
                "fii_net_crore": fii_dii.fii_net_crore,
                "dii_net_crore": fii_dii.dii_net_crore,
                "market_mood": fii_dii.market_mood,
                "interpretation": (
                    f"FII {'bought' if fii_dii.fii_net_crore > 0 else 'sold'} "
                    f"₹{abs(fii_dii.fii_net_crore):.0f} crore, "
                    f"DII {'bought' if fii_dii.dii_net_crore > 0 else 'sold'} "
                    f"₹{abs(fii_dii.dii_net_crore):.0f} crore"
                )
            }

        # Market PCR context
        market_pcr = data.market_pcr
        pcr_context = None
        if market_pcr and market_pcr.data_available:
            pcr_context = {
                "nifty_pcr":       market_pcr.pcr,
                "sentiment":       market_pcr.sentiment,
                "total_call_oi":   market_pcr.total_call_oi,
                "total_put_oi":    market_pcr.total_put_oi,
                "max_pain_strike": market_pcr.max_pain,
                "interpretation": (
                    f"PCR {market_pcr.pcr:.2f} — "
                    f"{'heavy put buying signals hedging/bearish caution' if market_pcr.pcr > 1.2 else 'heavy call buying signals bullish speculation' if market_pcr.pcr < 0.8 else 'balanced options activity'}"
                )
            }

        macro_context = {
            "benchmark_ticker": index_data.get("ticker", "NIFTY50"),
            "benchmark_1d_return_pct": index_data.get("pct_change_1d"),
            "benchmark_5d_return_pct": index_data.get("pct_change_5d"),
            "benchmark_current_price": index_data.get("current_price"),
            "benchmark_trend": benchmark_trend,
            "volatility_proxy_pct": vix_proxy,
            "sector_performances": sector_data,
            "ticker_sector": ticker_sector,
            "ticker_sector_1d_pct": sector_pct,
            "institutional_flow": fii_dii_context,   # None if unavailable
            "options_pcr": pcr_context,    # None if unavailable
            "earnings_trading_days": None,  # set by jobs.py via market_regime
            "upcoming_high_impact_events": upcoming_events[:5]
        }

        prompt = (
            f"Analyze the following macro environment context for evaluating {ticker} ({ticker_sector}):\n\n"
            f"{json.dumps(macro_context, indent=2)}\n\n"
            "Provide your macro analysis signal."
        )

        try:
            text, tokens, tier = await self._router.complete(
                prompt=prompt,
                system=self._system_prompt,
                task="macro_analysis"
            )
            try:
                parsed = _parse_llm_json(text, "macro")
            except json.JSONDecodeError:
                logger.warning(
                    "Macro JSON parse failed for %s — retrying LLM call once",
                    ticker
                )
                try:
                    text, tokens, tier = await self._router.complete(
                        prompt=prompt,
                        system=self._system_prompt,
                        task="macro_analysis"
                    )
                    parsed = _parse_llm_json(text, "macro")
                except (json.JSONDecodeError, Exception) as retry_err:
                    logger.error(
                        "Macro JSON parse failed on retry for %s: %s — "
                        "returning degraded signal (confidence=0.0)",
                        ticker, str(retry_err)
                    )
                    return self._default_signal(
                        ticker,
                        f"JSON parse failed after retry: {str(retry_err)}"
                    )
            fii_summary = (
                f"FII={fii_dii.fii_net_crore:+.0f}cr DII={fii_dii.dii_net_crore:+.0f}cr"
                if fii_dii and fii_dii.data_available else "FII/DII=unavailable"
            )
            raw_summary = (
                f"Benchmark 1d: {index_data.get('pct_change_1d')}%, "
                f"5d: {index_data.get('pct_change_5d')}%, "
                f"Sector ({ticker_sector}): {sector_pct}%, "
                f"{fii_summary}, "
                f"Events: {len(upcoming_events)} in next 14d"
            )
            return self._build_signal(ticker, parsed, {"summary": raw_summary})
        except Exception as e:
            logger.error("Macro LLM call failed for %s: %s", ticker, str(e))
            return self._default_signal(ticker, f"LLM error: {str(e)}")

    # ─────────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _build_signal(self, ticker: str, parsed: dict, raw_context: dict) -> SignalOutput:
        """Build a SignalOutput from parsed LLM JSON."""
        direction = parsed.get("direction_bias", "neutral")
        if direction not in ("bullish", "bearish", "neutral"):
            direction = "neutral"

        confidence = parsed.get("confidence", 0.5)
        try:
            confidence = max(0.0, min(1.0, float(confidence)))
        except (TypeError, ValueError):
            confidence = 0.5

        key_factors = parsed.get("key_factors", [])[:5]
        risk_factors = parsed.get("risk_factors", [])[:3]
        raw_summary = parsed.get("raw_data_summary", str(raw_context)[:300])

        return SignalOutput(
            agent_type=self._type,
            ticker=ticker,
            market=settings.MARKET,
            direction_bias=direction,
            confidence=confidence,
            key_factors=key_factors if isinstance(key_factors, list) else [],
            risk_factors=risk_factors if isinstance(risk_factors, list) else [],
            raw_data_summary=raw_summary,
            generated_at=now_ist_naive()
        )

    def _default_signal(self, ticker: str, reason: str) -> SignalOutput:
        """Return a neutral signal when analysis cannot be completed."""
        logger.warning("Returning default neutral signal for %s: %s", ticker, reason)
        return SignalOutput(
            agent_type=self._type,
            ticker=ticker,
            market=settings.MARKET,
            direction_bias="neutral",
            confidence=0.0,
            key_factors=[],
            risk_factors=[reason],
            raw_data_summary=reason,
            generated_at=now_ist_naive()
        )
