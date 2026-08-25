"""
agents/review_agent.py — ReviewAgent
Scores closed trades, generates structured critique via Tier 1 LLM,
and stores the result as a TradeMemory in ChromaDB with market stamp.
"""
import json
import logging
import os

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from utils.time_utils import today_ist
from agents.base_agent import BaseAgent
from llm.router import LLMRouter
from memory.vector_store import VectorStore
from memory.schemas import TradeMemory, Critique
from models.trade import Trade
from models.thesis import TradeThesis
from cost_model.base import CostModelInterface
from config import settings

logger = logging.getLogger(__name__)

_PROMPT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "prompts")


def _load_prompt(filename: str) -> str:
    path = os.path.join(_PROMPT_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _parse_llm_json(text: str) -> dict:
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
        logger.error("Review JSON parse error: %s\nRaw: %s", str(e), text[:600])
        return {}


class ReviewAgent(BaseAgent):
    """
    Reviews closed trades. Generates critique via LLM (Tier 1 preferred).
    Stores TradeMemory in ChromaDB with market field stamped.
    Market-stamped memories enable filtered RAG retrieval — critical for migration.
    """

    def __init__(
        self,
        llm_router: LLMRouter,
        vector_store: VectorStore,
        cost_model: CostModelInterface
    ):
        super().__init__("ReviewAgent")
        self._router = llm_router
        self._vector_store = vector_store
        self._cost_model = cost_model
        self._system_prompt = _load_prompt("review.txt")

    async def run(self, trade_id: str, session: AsyncSession) -> bool:
        """
        Review a closed trade by trade_id.
        Returns True if review was completed and stored successfully.
        """
        self._log_run_start(f"trade_id={trade_id}")

        # Fetch trade and thesis
        try:
            trade_result = await session.execute(
                select(Trade).where(Trade.id == trade_id)
            )
            trade = trade_result.scalar_one_or_none()
            if not trade:
                logger.error("Trade not found: %s", trade_id)
                return False

            thesis_result = await session.execute(
                select(TradeThesis).where(TradeThesis.id == trade.thesis_id)
            )
            thesis = thesis_result.scalar_one_or_none()
            if not thesis:
                logger.error("Thesis not found for trade: %s", trade_id)
                return False

        except Exception as e:
            logger.error("DB fetch failed for review: %s", str(e))
            return False

        if trade.status == "open":
            logger.warning("Cannot review open trade: %s", trade_id)
            return False

        # Deduplication guard — never review the same trade twice
        if trade.review_completed:
            logger.info("Trade already reviewed, skipping: %s", trade_id)
            self._log_run_end(True, "already reviewed")
            return True

        # Compute net P&L using cost model
        net_pnl = trade.net_pnl or 0.0
        gross_pnl = trade.gross_pnl or 0.0
        holding_days = trade.holding_days or 1

        if trade.exit_price and trade.entry_price:
            try:
                net_pnl = self._cost_model.net_pnl(
                    entry=trade.entry_price,
                    exit=trade.exit_price,
                    qty=trade.shares,
                    side=trade.direction,
                    holding_days=holding_days
                )
                if trade.direction == "long":
                    gross_pnl = (trade.exit_price - trade.entry_price) * trade.shares
                else:
                    gross_pnl = (trade.entry_price - trade.exit_price) * trade.shares
            except Exception as e:
                logger.warning("Cost model calc failed in review: %s", str(e))

        pnl_pct = 0.0
        if trade.entry_price and trade.shares and trade.entry_price > 0:
            position_value = trade.entry_price * trade.shares
            if position_value > 0:
                pnl_pct = round(gross_pnl / position_value * 100, 2)

        outcome = "win" if gross_pnl > 0 else ("breakeven" if abs(gross_pnl) < 1 else "loss")

        # Build review prompt
        review_context = {
            "ticker": trade.ticker,
            "direction": trade.direction,
            "conviction": thesis.conviction,
            "entry_price": trade.entry_price,
            "exit_price": trade.exit_price,
            "stop_loss": thesis.stop_loss,
            "take_profit": thesis.take_profit,
            "shares": trade.shares,
            "gross_pnl": round(gross_pnl, 2),
            "net_pnl": round(net_pnl, 2),
            "pnl_pct": pnl_pct,
            "holding_days": holding_days,
            "close_reason": trade.close_reason,
            "outcome": outcome,
            "original_thesis": thesis.thesis_text[:1000],
            "signals_used": thesis.signals_json[:500] if thesis.signals_json else "{}",
            "invalidation_condition": thesis.invalidation_condition,
            "primary_risk_identified": thesis.primary_risk
        }

        prompt = (
            f"Review this completed trade:\n\n"
            f"{json.dumps(review_context, indent=2)}\n\n"
            "Generate a structured critique."
        )

        try:
            text, tokens, tier = await self._router.complete(
                prompt=prompt,
                system=self._system_prompt,
                task="review"
            )
        except Exception as e:
            logger.error("Review LLM failed for trade %s: %s", trade_id, str(e))
            self._log_run_end(False, f"LLM failed: {str(e)}")
            return False

        parsed = _parse_llm_json(text)
        if not parsed:
            logger.error("Review LLM returned unparseable output for trade %s", trade_id)
            self._log_run_end(False, "JSON parse failed")
            return False

        # Build Critique dataclass
        critique = Critique(
            trade_id=trade_id,
            process_score=int(parsed.get("process_score", 5)),
            mistake_category=parsed.get("mistake_category", "none"),
            good_process=bool(parsed.get("good_process", False)),
            what_worked=parsed.get("what_worked", ""),
            what_failed=parsed.get("what_failed", ""),
            key_lesson=parsed.get("key_lesson", ""),
            would_take_again=bool(parsed.get("would_take_again", False)),
            raw_llm_output=text
        )

        # Build TradeMemory for ChromaDB — always stamp with market
        setup_type = self._infer_setup_type(thesis)
        # Build a complete, non-truncated document for ChromaDB retrieval quality
        # Short truncations (200-300 chars) produce mid-sentence fragments that
        # poison future orchestrator context. Use full text up to a sane ceiling.
        setup_desc = (thesis.thesis_text or "")[:800]
        thesis_sum  = (thesis.thesis_text or "")[:600]

        # Fix followed_rules: LLM often omits good_process or returns null.
        # Map explicitly: good_process=True → followed_rules=True, else False.
        # Also consider process_score as a secondary signal (>=7 = good process).
        process_score = int(parsed.get("process_score", 5))
        good_process_raw = parsed.get("good_process")
        if good_process_raw is True:
            followed_rules = True
        elif good_process_raw is False:
            followed_rules = False
        else:
            # LLM returned null/missing — infer from process_score
            followed_rules = process_score >= 7

        memory = TradeMemory(
            trade_id=trade_id,
            ticker=trade.ticker,
            direction=trade.direction,
            market=settings.MARKET,          # CRITICAL: always stamped
            setup_description=setup_desc,
            market_regime=thesis.market_regime or "unknown",
            setup_type=setup_type,
            conviction_was=thesis.conviction,
            thesis_summary=thesis_sum,
            outcome=outcome,
            pnl_pct=pnl_pct,
            net_pnl=round(net_pnl, 2),
            trade_date=trade.opened_at.strftime("%Y-%m-%d") if trade.opened_at else today_ist().strftime("%Y-%m-%d"),
            what_worked=critique.what_worked,
            what_failed=critique.what_failed,
            mistake=critique.mistake_category,
            followed_rules=followed_rules
        )

        # Store in ChromaDB
        stored = self._vector_store.store_memory(memory)

        if stored:
            # Mark trade as reviewed in SQLite
            trade.review_completed = 1
            try:
                await session.commit()
            except Exception as e:
                logger.error("Failed to mark trade reviewed: %s", str(e))
                try:
                    await session.rollback()
                except Exception:
                    pass
                
            logger.info(
                "Review complete: trade_id=%s outcome=%s score=%d market=%s",
                trade_id, outcome, critique.process_score, settings.MARKET
            )
            self._log_run_end(True, f"score={critique.process_score} outcome={outcome}")
            return True
        else:
            logger.error("Failed to store memory in ChromaDB for trade %s", trade_id)
            self._log_run_end(False, "ChromaDB store failed")
            return False

    def _infer_setup_type(self, thesis: TradeThesis) -> str:
        """Infer setup type from thesis text keywords."""
        if not thesis.thesis_text:
            return "unknown"
        text = thesis.thesis_text.lower()
        if "breakout" in text:
            return "breakout"
        elif "pullback" in text or "retracement" in text:
            return "pullback"
        elif "reversal" in text:
            return "reversal"
        elif "momentum" in text:
            return "momentum"
        elif "support" in text or "resistance" in text:
            return "support_resistance"
        else:
            return "other"