"""
agents/orchestrator_agent.py — OrchestratorAgent

Synthesizes all signals + RAG memories into a structured TradeThesis.
Uses Tier 2 LLMs (NVIDIA NIM → Gemini → Azure escalation).
Market-filtered RAG retrieval ensures cross-market isolation.

PRICE COMPUTATION POLICY:
LLM outputs ATR multipliers only — never raw prices.
All prices (entry, stop, target) are computed mechanically here from ATR.
This eliminates LLM price hallucination entirely.

Price computation:
  entry     = current_price (from technical signal)
  stop_loss = entry - (stop_atr_multiplier × atr)      [long]
            = entry + (stop_atr_multiplier × atr)      [short]
  take_profit = entry + (target_atr_multiplier × atr)  [long]
              = entry - (target_atr_multiplier × atr)  [short]
"""
import json
import logging
import os
import uuid
from typing import Optional

from utils.time_utils import now_ist_naive
from agents.base_agent import BaseAgent
from llm.router import LLMRouter
from utils.input_archive import ArchivingRouter
from memory.vector_store import VectorStore
from models.signal import SignalOutput
from models.thesis import TradeThesis
from config import settings

logger = logging.getLogger(__name__)

_PROMPT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "prompts")
_RAG_N_RESULTS = 5
# Minimum memories required before RAG is used — below this, retrieval is noise
_MIN_MEMORIES_FOR_RAG = 10

# Safety bounds on ATR multipliers — reject LLM outputs outside these
_MIN_STOP_MULTIPLIER = 0.5
_MAX_STOP_MULTIPLIER = 3.0
_MIN_TARGET_MULTIPLIER = 1.0
_MAX_TARGET_MULTIPLIER = 6.0

# Fallback multipliers if LLM gives invalid values
_DEFAULT_STOP_MULTIPLIER = 2.0
_DEFAULT_TARGET_MULTIPLIER = 2.5

# Minimum gross reward:risk for a thesis. The risk agent requires R:R >= 1.45 after round-trip
# costs (before tax); with the broker's flat DP charge that needs roughly 1.6-1.7 gross for
# 3-6% stops on positions of Rs 10k+, so 1.7 leaves a margin. Theses below it get their target
# pushed out to exactly this ratio.
_MIN_TARGET_RR = 1.7


def _load_prompt(filename: str) -> str:
    path = os.path.join(_PROMPT_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _parse_llm_json(text: str) -> dict:
    """
    Strip markdown fences and parse JSON.
    Raises json.JSONDecodeError on failure — caller must handle and retry.
    Never silently returns {} (which would produce a silent no_trade with null reason).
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
        # Tolerate a provider wrapper around one complete JSON object. Do not
        # salvage partial JSON: that could silently change a trade decision.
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
            "Orchestrator JSON parse error: %s\nRaw (first 800 chars): %s",
            str(e), text[:800]
        )
        raise  # Caller retries — never silently return {}


def _extract_atr(signals: list) -> float:
    """Extract ATR from technical SignalOutput field. Falls back to regex on summary string."""
    for signal in signals:
        if signal.agent_type == "technical":
            # Prefer explicit field set by AnalysisAgent
            if hasattr(signal, "atr_value") and signal.atr_value > 0:
                logger.debug("ATR from signal field: %.4f", signal.atr_value)
                return signal.atr_value
            # Fallback: regex parse from summary string
            import re
            summary = signal.raw_data_summary or ""
            patterns = [
                r"ATR[_\s]*(?:\(14\))?[:\s=]+([0-9]+\.?[0-9]*)",
                r"atr[_\s]*(?:14)?[:\s=]+([0-9]+\.?[0-9]*)",
            ]
            for pattern in patterns:
                match = re.search(pattern, summary, re.IGNORECASE)
                if match:
                    try:
                        atr = float(match.group(1))
                        if atr > 0:
                            logger.debug("ATR from regex fallback: %.4f", atr)
                            return atr
                    except ValueError:
                        continue
    logger.warning("Could not extract ATR from signals — prices will be zero.")
    return 0.0


def _extract_current_price(signals: list) -> float:
    """Extract current price from technical SignalOutput field. Falls back to regex."""
    for signal in signals:
        if signal.agent_type == "technical":
            # Prefer explicit field set by AnalysisAgent
            if hasattr(signal, "current_price_value") and signal.current_price_value > 0:
                logger.debug("Price from signal field: %.4f", signal.current_price_value)
                return signal.current_price_value
            # Fallback: regex parse from summary string
            import re
            summary = signal.raw_data_summary or ""
            patterns = [
                r"current_price[:\s=]+([0-9]+\.?[0-9]*)",
                r"current[_\s]*price[:\s=]+([0-9]+\.?[0-9]*)",
            ]
            for pattern in patterns:
                match = re.search(pattern, summary, re.IGNORECASE)
                if match:
                    try:
                        price = float(match.group(1))
                        if price > 0:
                            logger.debug("Price from regex fallback: %.4f", price)
                            return price
                    except ValueError:
                        continue
    logger.warning("Could not extract current price from signals — using 0.0.")
    return 0.0


def _compute_prices(
    direction: str,
    current_price: float,
    atr: float,
    stop_multiplier: float,
    target_multiplier: float
) -> tuple:
    """
    Compute entry, stop_loss, take_profit from ATR multipliers.
    Returns (entry_price, stop_loss, take_profit).
    Returns (0, 0, 0) if current_price or ATR is zero.
    """
    if current_price <= 0 or atr <= 0:
        logger.error(
            "Cannot compute prices: current_price=%.4f atr=%.4f",
            current_price, atr
        )
        return 0.0, 0.0, 0.0

    # Clamp multipliers to safety bounds
    stop_mult = max(_MIN_STOP_MULTIPLIER, min(_MAX_STOP_MULTIPLIER, stop_multiplier))
    target_mult = max(_MIN_TARGET_MULTIPLIER, min(_MAX_TARGET_MULTIPLIER, target_multiplier))

    entry = round(current_price, 2)

    if direction == "long":
        stop_loss = round(entry - (stop_mult * atr), 2)
        take_profit = round(entry + (target_mult * atr), 2)
    else:  # short
        stop_loss = round(entry + (stop_mult * atr), 2)
        take_profit = round(entry - (target_mult * atr), 2)

    logger.info(
        "Prices computed: direction=%s entry=%.2f stop=%.2f target=%.2f "
        "atr=%.4f stop_mult=%.2f target_mult=%.2f",
        direction, entry, stop_loss, take_profit, atr, stop_mult, target_mult
    )
    return entry, stop_loss, take_profit


def _validate_multiplier(value, default: float, name: str) -> float:
    """Validate and return a safe ATR multiplier from LLM output."""
    try:
        v = float(value)
        if v <= 0:
            raise ValueError("non-positive")
        return v
    except (TypeError, ValueError):
        logger.warning(
            "Invalid %s from LLM: %s. Using default %.2f", name, value, default
        )
        return default


class OrchestratorAgent(BaseAgent):
    """
    Synthesizes all signals + market-filtered RAG memories into a TradeThesis.

    RAG is always filtered by settings.MARKET to prevent US/India cross-contamination.
    Prices computed from ATR multipliers — never from raw LLM price outputs.
    Thesis requires human approval before any order is placed.
    """

    def __init__(self, llm_router: LLMRouter, vector_store: VectorStore):
        super().__init__("OrchestratorAgent")
        self._router = ArchivingRouter(llm_router, self.name)
        self._vector_store = vector_store
        self._system_prompt = _load_prompt("orchestrator.txt")
        self._last_no_trade_parsed = {}

    async def run(
        self,
        ticker: str,
        signals: list,
        portfolio_value: float,
        open_positions_count: int,
        has_open_positions: bool = False,
        market_regime: dict = None
    ) -> Optional[TradeThesis]:
        """
        Run orchestration for a single ticker.
        Returns a TradeThesis (status="pending") or None if no trade.
        """
        self._log_run_start(f"ticker={ticker} signals={len(signals)}")
        self._last_no_trade_parsed = {}

        # Extract ATR and current price from technical signal BEFORE calling LLM
        atr = _extract_atr(signals)
        current_price = _extract_current_price(signals)

        if atr <= 0 or current_price <= 0:
            logger.warning(
                "Skipping orchestration for %s — ATR=%.4f current_price=%.4f. "
                "Technical signal must provide both values.",
                ticker, atr, current_price
            )
            self._log_run_end(False, "missing ATR or price")
            return None

        # Build signal summaries for prompt
        signal_summaries = []
        for s in signals:
            signal_summaries.append({
                "type": s.agent_type,
                "direction_bias": s.direction_bias,
                "confidence": s.confidence,
                "key_factors": s.key_factors,
                "risk_factors": s.risk_factors,
                "summary": s.raw_data_summary
            })

        # Build regime context block — injected before signals so orchestrator
        # has market-wide context before evaluating individual ticker signals.
        # MUST be extracted BEFORE the RAG block which references _regime_trend.
        _regime = market_regime or {}
        _regime_trend = _regime.get("trend", "unknown")

        # RAG retrieval — gated by minimum memory count
        # Below threshold, retrieval is statistically meaningless and injects noise
        query = (
            f"{ticker} swing trade setup "
            f"{' '.join([s.direction_bias for s in signals])}"
        )
        try:
            total_memories = self._vector_store.get_collection_stats().get("total_memories", 0)
        except Exception:
            total_memories = 0

        if total_memories >= _MIN_MEMORIES_FOR_RAG:
            # Pass market_regime to filter memories to same market environment.
            # Bull-regime memories in a bear regime are actively harmful context.
            # Use _regime_trend (bull/bear/sideways) which matches how regime
            # is stored in memory metadata at review time.
            # Fall back to None when regime is unknown — retrieves across all
            # regimes rather than injecting wrong-regime context.
            _rag_regime = _regime_trend if _regime_trend not in ("unknown", "") else None
            memories = self._vector_store.retrieve_similar(
                query=query,
                market=settings.MARKET,
                n_results=_RAG_N_RESULTS,
                market_regime=_rag_regime
            )
            memory_texts = [
                {
                    "memory": m["text"],
                    "outcome": m["metadata"].get("outcome"),
                    "pnl_pct": m["metadata"].get("pnl_pct"),
                    "similarity": m.get("similarity_score")
                }
                for m in memories
            ]
        else:
            memory_texts = []
            logger.info(
                "RAG skipped: only %d memories stored (minimum %d). "
                "Decision based on current signals only.",
                total_memories, _MIN_MEMORIES_FOR_RAG
            )
        _regime_volatility = _regime.get("volatility", "unknown")
        _regime_bias = _regime.get("bias", "neutral")
        _regime_bias_note = _regime.get("bias_note", "No regime data available.")
        _regime_vol_note = _regime.get("vol_note", "")
        _regime_metrics = _regime.get("metrics", {})

        prompt = (
            f"Ticker: {ticker}\n"
            f"Market: {settings.MARKET} (NSE India)\n"
            f"Portfolio value: ₹{portfolio_value:,.2f}\n"
            f"Open positions: {open_positions_count}\n"
            f"Current price: ₹{current_price:.2f}\n"
            f"ATR(14): {atr:.4f}\n\n"
            f"MARKET REGIME CONTEXT (computed from NIFTY50 — read before evaluating signals):\n"
            f"  trend:      {_regime_trend}\n"
            f"  volatility: {_regime_volatility}\n"
            f"  bias:       {_regime_bias}\n"
            f"  guidance:   {_regime_bias_note}\n"
            f"  vol_note:   {_regime_vol_note}\n"
            f"  nifty_metrics: {json.dumps(_regime_metrics)}\n\n"
            f"SIGNAL SUMMARIES:\n{json.dumps(signal_summaries, indent=2)}\n\n"
            f"RETRIEVED PAST MEMORIES (filtered to {settings.MARKET} market):\n"
            f"{json.dumps(memory_texts, indent=2) if memory_texts else 'INSUFFICIENT HISTORY: fewer than ' + str(_MIN_MEMORIES_FOR_RAG) + ' memories stored. Base decision entirely on current signals.'}\n\n"
            "Synthesize the above into a trade decision. "
            "The MARKET REGIME CONTEXT above sets the directional bias for today — "
            "align your thesis with it unless individual signals strongly contradict it. "
            "Remember: output ATR multipliers only, NOT specific prices."
        )

        try:
            text, tokens, tier = await self._router.complete(
                prompt=prompt,
                system=self._system_prompt,
                task="orchestrator",
                has_open_positions=has_open_positions
            )
            logger.info(
                "Orchestrator LLM: ticker=%s tier=%s tokens=%d",
                ticker, tier, tokens
            )
        except Exception as e:
            logger.error("Orchestrator LLM failed for %s: %s", ticker, str(e))
            self._log_run_end(False, f"LLM failed: {str(e)}")
            return None

        # ── JSON parse with one retry on failure ──────────────────────────────
        # Parse failure means the LLM returned malformed JSON — not transport.
        # Retry once with same prompt. On second failure, return None (no trade)
        # with an explicit reason logged. This prevents silent no_trade with
        # null no_trade_reason which breaks the cooldown null-reason fix (T0.5).
        try:
            parsed = _parse_llm_json(text)
        except json.JSONDecodeError:
            logger.warning(
                "Orchestrator JSON parse failed for %s — retrying LLM call once",
                ticker
            )
            try:
                # Retry uses same router — quota is checked inside router.complete().
                # If Gemini is exhausted, router will fall back to next tier (Ollama).
                # This is acceptable — a malformed-JSON retry on Ollama is better
                # than burning the last Gemini slot or crashing the orchestrator.
                text, tokens, tier = await self._router.complete(
                    prompt=prompt,
                    system=self._system_prompt,
                    task="orchestrator",
                    has_open_positions=has_open_positions
                )
                logger.info(
                    "Orchestrator retry LLM: ticker=%s tier=%s tokens=%d",
                    ticker, tier, tokens
                )
                parsed = _parse_llm_json(text)
            except json.JSONDecodeError as retry_parse_err:
                logger.error(
                    "Orchestrator JSON parse failed on retry for %s: %s — "
                    "returning no_trade with explicit reason",
                    ticker, str(retry_parse_err)
                )
                # Populate _last_no_trade_parsed so no_trade_reason is not null
                self._last_no_trade_parsed = {
                    "no_trade_reason": f"json_parse_failure_after_retry: {str(retry_parse_err)}"
                }
                self._log_run_end(False, "JSON parse failed after retry")
                return None
            except Exception as retry_llm_err:
                logger.error(
                    "Orchestrator retry LLM call also failed for %s: %s",
                    ticker, str(retry_llm_err)
                )
                self._last_no_trade_parsed = {
                    "no_trade_reason": f"llm_retry_failed: {str(retry_llm_err)}"
                }
                self._log_run_end(False, "LLM retry failed")
                return None

        if not parsed:
            logger.error(
                "Orchestrator produced unparseable output for %s", ticker
            )
            self._last_no_trade_parsed = {
                "no_trade_reason": "json_parse_empty_result"
            }
            self._log_run_end(False, "JSON parse failed")
            return None

        decision = parsed.get("decision", "no_trade")
        if decision != "trade":
            reason = parsed.get("no_trade_reason", "No trade decision by orchestrator")
            logger.info(
                "Orchestrator NO_TRADE: ticker=%s reason=%s", ticker, reason
            )
            self._log_run_end(True, f"no_trade: {reason}")
            self._last_no_trade_parsed = parsed
            return None

        direction = parsed.get("direction", "long")
        if direction not in ("long", "short"):
            logger.error(
                "Orchestrator returned invalid direction '%s' for %s",
                direction, ticker
            )
            self._log_run_end(False, "invalid direction")
            return None

        # Extract and validate ATR multipliers
        stop_mult = _validate_multiplier(
            parsed.get("stop_atr_multiplier"),
            _DEFAULT_STOP_MULTIPLIER,
            "stop_atr_multiplier"
        )
        target_mult = _validate_multiplier(
            parsed.get("target_atr_multiplier"),
            _DEFAULT_TARGET_MULTIPLIER,
            "target_atr_multiplier"
        )

        # Compute prices mechanically — LLM never touches these
        entry_price, stop_loss, take_profit = _compute_prices(
            direction=direction,
            current_price=current_price,
            atr=atr,
            stop_multiplier=stop_mult,
            target_multiplier=target_mult
        )

        if entry_price <= 0 or stop_loss <= 0 or take_profit <= 0:
            logger.error(
                "Price computation failed for %s: entry=%.2f stop=%.2f target=%.2f",
                ticker, entry_price, stop_loss, take_profit
            )
            self._log_run_end(False, "price computation failed")
            return None

        # Quick R:R sanity check before sending to RiskAgent
        risk = abs(entry_price - stop_loss)
        reward = abs(take_profit - entry_price)
        rr = reward / risk if risk > 0 else 0
        if rr < _MIN_TARGET_RR:
            logger.warning(
                "Orchestrator R:R too low: ticker=%s R:R=%.2f (min %.2f). "
                "Increasing target multiplier to meet minimum.",
                ticker, rr, _MIN_TARGET_RR
            )
            # Auto-correct: set target multiplier to achieve exactly _MIN_TARGET_RR : 1
            corrected_target_mult = stop_mult * _MIN_TARGET_RR
            _, stop_loss, take_profit = _compute_prices(
                direction=direction,
                current_price=current_price,
                atr=atr,
                stop_multiplier=stop_mult,
                target_multiplier=corrected_target_mult
            )
            target_mult = corrected_target_mult
            logger.info(
                "Target multiplier corrected to %.2f for minimum R:R",
                corrected_target_mult
            )

        # Build TradeThesis
        try:
            # Derive signal_agreement from LLM output if provided,
            # otherwise compute mechanically from signal direction consensus.
            _llm_agreement = parsed.get("signal_agreement")
            if _llm_agreement in ("strong", "moderate", "weak", "conflicting"):
                _signal_agreement = _llm_agreement
            else:
                # Mechanical fallback: count how many signals agree on direction
                _biases = [s.direction_bias for s in signals if s.direction_bias]
                _dominant = max(set(_biases), key=_biases.count) if _biases else None
                _agree_count = _biases.count(_dominant) if _dominant else 0
                _total = len(_biases)
                if _total == 0:
                    _signal_agreement = "weak"
                elif _agree_count == _total:
                    _signal_agreement = "strong"
                elif _agree_count >= _total * 0.67:
                    _signal_agreement = "moderate"
                else:
                    _signal_agreement = "conflicting"
                logger.debug(
                    "signal_agreement computed mechanically: %s (%d/%d agree on %s)",
                    _signal_agreement, _agree_count, _total, _dominant
                )

            thesis = TradeThesis(
                id=str(uuid.uuid4()),
                ticker=ticker,
                direction=direction,
                conviction=parsed.get("conviction", "medium"),
                thesis_text=parsed.get("thesis_text", ""),
                entry_price_target=entry_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                position_size_shares=0,         # RiskAgent fills this
                position_size_pct=0.0,          # RiskAgent fills this
                estimated_transaction_cost=0.0, # RiskAgent fills this
                minimum_viable_profit=0.0,      # RiskAgent fills this
                signals_json=json.dumps(signal_summaries),
                retrieved_memories_json=json.dumps(memory_texts),
                market=settings.MARKET,
                status="pending",
                created_at=now_ist_naive(),
                market_regime=parsed.get("market_regime"),
                invalidation_condition=parsed.get("invalidation_condition"),
                primary_risk=parsed.get("primary_risk"),
                signal_agreement=_signal_agreement,
            )

            logger.info(
                "Orchestrator TRADE: ticker=%s direction=%s conviction=%s "
                "entry=%.2f stop=%.2f target=%.2f atr=%.4f "
                "stop_mult=%.2f target_mult=%.2f",
                ticker, thesis.direction, thesis.conviction,
                entry_price, stop_loss, take_profit,
                atr, stop_mult, target_mult
            )
            self._log_run_end(True, f"trade thesis: {direction} {ticker}")
            return thesis

        except Exception as e:
            logger.error("Failed to build TradeThesis for %s: %s", ticker, str(e))
            self._log_run_end(False, f"thesis build error: {str(e)}")
            return None
