"""
agents/risk_agent.py — RiskAgent
Pure Python rule engine. No LLM. No SDK imports.
Validates TradeThesis against all risk rules using injected CostModelInterface.
Computes position size, costs, and net P&L projections.
Hard violations block the trade — no exceptions.
"""
import json
import logging
from datetime import datetime, UTC
from typing import Optional

from agents.base_agent import BaseAgent
from cost_model.base import CostModelInterface
from models.thesis import TradeThesis
from risk.rules import validate_thesis, RiskEvaluation
from config import settings

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from models.trade import Trade

logger = logging.getLogger(__name__)


class RiskAgent(BaseAgent):
    """
    Risk validation agent. Receives CostModelInterface via injection.
    Uses injected cost model — never imports broker or data SDKs.
    Every risk rule violation is logged. Only clean theses reach the user.
    """

    def __init__(self, cost_model: CostModelInterface):
        super().__init__("RiskAgent")
        self._cost_model = cost_model

    async def _get_trade_history_stats(self, session: AsyncSession) -> tuple[int, dict]:
        """
        Query closed trades from SQLite and compute Kelly inputs.
        Returns (trade_count, stats_dict).
        stats_dict keys: win_rate, avg_win_pct, avg_loss_pct
        """
        try:
            result = await session.execute(
                select(Trade).where(Trade.status == "closed")
            )
            closed_trades = result.scalars().all()
            count = len(closed_trades)

            if count == 0:
                return 0, {}

            wins  = [t for t in closed_trades if t.net_pnl is not None and t.net_pnl > 0]
            losses = [t for t in closed_trades if t.net_pnl is not None and t.net_pnl <= 0]

            win_rate = len(wins) / count if count > 0 else 0.0

            # Use net_pnl_pct if available, fall back to computing from net_pnl and entry
            def get_pnl_pct(trade):
                pct = getattr(trade, "net_pnl_pct", None)
                if pct is not None:
                    return abs(float(pct))
                if trade.net_pnl is not None and trade.entry_price and trade.shares and trade.entry_price > 0:
                    position_cost = trade.entry_price * trade.shares
                    return abs(float(trade.net_pnl) / position_cost) if position_cost > 0 else 0.0
                return 0.0

            avg_win_pct  = (sum(get_pnl_pct(t) for t in wins)   / len(wins))  if wins   else 0.0
            avg_loss_pct = (sum(get_pnl_pct(t) for t in losses)  / len(losses)) if losses else 0.0

            stats = {
                "win_rate":     round(win_rate, 4),
                "avg_win_pct":  round(avg_win_pct, 4),
                "avg_loss_pct": round(avg_loss_pct, 4),
            }
            logger.info(
                "Kelly stats: trades=%d win_rate=%.2f avg_win=%.4f avg_loss=%.4f",
                count, win_rate, avg_win_pct, avg_loss_pct
            )
            return count, stats

        except Exception as e:
            logger.error("Failed to compute Kelly stats: %s", str(e))
            return 0, {}

    async def run(
        self,
        thesis: TradeThesis,
        portfolio_value: float,
        available_cash: float,
        open_positions_count: int,
        sector_exposure_pct: float,
        ticker_sector: str,
        session: AsyncSession
    ) -> tuple:
        """
        Validate a thesis against all risk rules.
        Returns (approved: bool, updated_thesis: TradeThesis, evaluation: RiskEvaluation).
        If approved, thesis is updated with position size and cost fields.
        """
        self._log_run_start(
            f"ticker={thesis.ticker} direction={thesis.direction} conviction={thesis.conviction}"
        )

        # Validate all inputs before calling rule engine
        if thesis.entry_price_target <= 0:
            logger.error("Risk BLOCKED: entry_price_target=0 for %s", thesis.ticker)
            evaluation = RiskEvaluation(
                approved=False,
                position_size_shares=0,
                position_size_pct=0.0,
                risk_reward_ratio=0.0,
                net_profit_at_target=0.0,
                estimated_transaction_cost=0.0,
                minimum_viable_profit=0.0,
                violations=["ZERO_ENTRY_PRICE: Orchestrator returned zero entry price"],
                warnings=[]
            )
            thesis.status = "rejected"
            thesis.rejected_reason = "Entry price was zero — orchestrator output invalid"
            self._log_run_end(False, "zero entry price")
            return False, thesis, evaluation
        
        trade_history_count, trade_history_stats = await self._get_trade_history_stats(session=session)

        evaluation = validate_thesis(
            entry_price=thesis.entry_price_target,
            stop_loss=thesis.stop_loss,
            take_profit=thesis.take_profit,
            direction=thesis.direction,
            conviction=thesis.conviction,
            portfolio_value=portfolio_value,
            available_cash=available_cash,
            open_positions_count=open_positions_count,
            sector_exposure_pct=sector_exposure_pct,
            ticker_sector=ticker_sector,
            cost_model=self._cost_model,
            trade_history_count=trade_history_count,
            trade_history_stats=trade_history_stats
        )

        # Log every rule outcome
        logger.info(
            "Risk evaluation: ticker=%s approved=%s shares=%d R:R=%.2f violations=%d",
            thesis.ticker,
            evaluation.approved,
            evaluation.position_size_shares,
            evaluation.risk_reward_ratio,
            len(evaluation.violations)
        )

        for violation in evaluation.violations:
            logger.warning("Risk VIOLATION: %s | %s", thesis.ticker, violation)

        for warning in evaluation.warnings:
            logger.info("Risk WARNING: %s | %s", thesis.ticker, warning)

        if evaluation.approved:
            # Update thesis with risk agent outputs
            thesis.position_size_shares = evaluation.position_size_shares
            thesis.position_size_pct = evaluation.position_size_pct
            thesis.estimated_transaction_cost = evaluation.estimated_transaction_cost
            thesis.minimum_viable_profit = evaluation.minimum_viable_profit
            thesis.risk_reward_ratio = evaluation.risk_reward_ratio
            thesis.status = "pending"  # Ready for human review
            self._log_run_end(True, f"approved shares={evaluation.position_size_shares}")
        else:
            thesis.status = "rejected"
            thesis.rejected_reason = "; ".join(evaluation.violations)
            self._log_run_end(False, f"blocked: {thesis.rejected_reason[:100]}")

        return evaluation.approved, thesis, evaluation
