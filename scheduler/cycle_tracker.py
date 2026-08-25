"""
scheduler/cycle_tracker.py — CycleTracker

Accumulates per-ticker stats during run_analysis_cycle() and writes
a single CycleSummary row at the end. Keeps jobs.py clean — no
counter variables scattered across the ticker loop.

Usage in jobs.py:
    tracker = CycleTracker(
        tickers_total=len(tickers),
        portfolio_value=portfolio_value,
        available_cash=available_cash,
        open_positions_count=open_positions_count,
        market_regime=market_regime,
    )

    # During loop:
    tracker.skipped_position(ticker)
    tracker.skipped_earnings(ticker)
    tracker.skipped_thesis_exists(ticker)
    tracker.ingestion_failed(ticker)
    tracker.no_trade(ticker)
    tracker.thesis_generated(ticker, approved=True, auto_approved=False)
    tracker.thesis_blocked(ticker)

    # At end of cycle:
    await tracker.save(session_factory, fii_dii_flow=ingestion.fii_dii_flow)
"""

import logging
from typing import Optional

from utils.time_utils import now_ist_naive

logger = logging.getLogger(__name__)


class CycleTracker:
    """Accumulates cycle-level stats for a single analysis cycle."""

    def __init__(
        self,
        tickers_total: int,
        portfolio_value: float,
        available_cash: float,
        open_positions_count: int,
        market_regime: dict,
    ):
        self._started_at = now_ist_naive()
        self._tickers_total = tickers_total
        self._portfolio_value = portfolio_value
        self._available_cash = available_cash
        self._open_positions_count = open_positions_count
        self._market_regime = market_regime or {}

        # Counters
        self._processed = 0
        self._skipped_positions: list[str] = []
        self._skipped_earnings: list[str] = []
        self._skipped_thesis_exists: list[str] = []
        self._ingestion_failed: list[str] = []
        self._no_trade: list[str] = []
        self._thesis_tickers: list[str] = []
        self._theses_approved = 0
        self._theses_blocked = 0
        self._theses_auto_approved = 0

        # FII/DII — set at save time from last ingestion result
        self._fii_net: Optional[float] = None
        self._dii_net: Optional[float] = None
        self._institutional_mood: Optional[str] = None

    # ── Event recording ───────────────────────────────────────────────────────

    def skipped_position(self, ticker: str):
        self._skipped_positions.append(ticker)

    def skipped_earnings(self, ticker: str):
        self._skipped_earnings.append(ticker)

    def skipped_thesis_exists(self, ticker: str):
        self._skipped_thesis_exists.append(ticker)

    def ingestion_failed(self, ticker: str):
        self._ingestion_failed.append(ticker)
        self._processed += 1

    def no_trade(self, ticker: str):
        self._no_trade.append(ticker)
        self._processed += 1

    def thesis_generated(self, ticker: str, approved: bool, auto_approved: bool = False):
        self._thesis_tickers.append(ticker)
        self._processed += 1
        if approved:
            self._theses_approved += 1
            if auto_approved:
                self._theses_auto_approved += 1
        else:
            self._theses_blocked += 1

    def thesis_blocked(self, ticker: str):
        """Alias for thesis_generated(approved=False). Satisfies docstring contract."""
        self.thesis_generated(ticker, approved=False)

    def set_fii_dii(self, fii_net: Optional[float], dii_net: Optional[float], mood: Optional[str]):
        self._fii_net = fii_net
        self._dii_net = dii_net
        self._institutional_mood = mood

    # ── Persist ───────────────────────────────────────────────────────────────

    async def save(self, session_factory) -> None:
        """Write CycleSummary row to SQLite. Never raises — failure is logged only."""
        try:
            from models.cycle_summary import CycleSummary

            completed_at = now_ist_naive()
            duration = (completed_at - self._started_at).total_seconds()
            metrics = self._market_regime.get("metrics", {})

            summary = CycleSummary(
                started_at=self._started_at,
                completed_at=completed_at,
                duration_seconds=round(duration, 1),

                market_regime_trend=self._market_regime.get("trend"),
                market_regime_bias=self._market_regime.get("bias"),
                market_regime_volatility=self._market_regime.get("volatility"),
                nifty_price=metrics.get("nifty_price"),
                fii_net_crore=self._fii_net,
                dii_net_crore=self._dii_net,
                institutional_mood=self._institutional_mood,

                tickers_total=self._tickers_total,
                tickers_processed=self._processed,
                tickers_skipped_positions=len(self._skipped_positions),
                tickers_skipped_earnings=len(self._skipped_earnings),
                tickers_skipped_thesis_exists=len(self._skipped_thesis_exists),
                tickers_ingestion_failed=len(self._ingestion_failed),

                theses_generated=len(self._thesis_tickers),
                theses_approved=self._theses_approved,
                theses_blocked_risk=self._theses_blocked,
                theses_auto_approved=self._theses_auto_approved,
                no_trades=len(self._no_trade),

                skipped_positions_tickers=",".join(self._skipped_positions) or None,
                skipped_earnings_tickers=",".join(self._skipped_earnings) or None,
                thesis_tickers=",".join(self._thesis_tickers) or None,
                no_trade_tickers=",".join(self._no_trade) or None,

                portfolio_value=self._portfolio_value,
                cash_available=self._available_cash,
                open_positions_count=self._open_positions_count,
            )

            async with session_factory() as session:
                session.add(summary)
                await session.commit()

            logger.info(
                "Cycle summary saved: processed=%d theses=%d approved=%d "
                "no_trade=%d skipped_pos=%d skipped_earn=%d duration=%.1fs",
                self._processed,
                len(self._thesis_tickers),
                self._theses_approved,
                len(self._no_trade),
                len(self._skipped_positions),
                len(self._skipped_earnings),
                duration,
            )

        except Exception as e:
            logger.error("CycleTracker.save() failed: %s", str(e))