"""
risk/rules.py — Risk rules and position sizing logic.
Market-agnostic math only. No broker or data SDK imports.
All thresholds come from config (settings) — nothing hardcoded.
"""
import logging
import math
from dataclasses import dataclass
from typing import Optional

from config import settings

logger = logging.getLogger(__name__)

# Risk rule constants — sourced from settings
MAX_RISK_PER_TRADE_PCT = settings.MAX_PORTFOLIO_RISK_PCT
MAX_OPEN_POSITIONS = settings.MAX_OPEN_POSITIONS
MAX_SECTOR_CONCENTRATION_PCT = settings.MAX_SECTOR_CONCENTRATION
MIN_RISK_REWARD_RATIO = 1.45
CASH_BUFFER_PCT = 0.10
MAX_DAILY_LOSS_PCT = settings.MAX_DAILY_LOSS_PCT
MIN_CONVICTION_TO_TRADE = "medium"
CONVICTION_RANK = {"low": 0, "medium": 1, "high": 2}
MIN_TRADES_BEFORE_KELLY = 20  # Use flat 1% until 20 trades logged


@dataclass
class RiskEvaluation:
    """Result of RiskAgent evaluation."""
    approved: bool
    position_size_shares: int
    position_size_pct: float
    risk_reward_ratio: float
    net_profit_at_target: float
    estimated_transaction_cost: float
    minimum_viable_profit: float
    violations: list         # List of rule violation strings
    warnings: list           # Non-blocking warnings


def validate_thesis(
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    direction: str,
    conviction: str,
    portfolio_value: float,
    available_cash: float,
    open_positions_count: int,
    sector_exposure_pct: float,
    ticker_sector: str,
    cost_model,
    trade_history_count: int = 0,
    trade_history_stats: dict | None = None
) -> RiskEvaluation:
    """
    Validate a trade thesis against all hard risk rules.
    Any violation blocks the trade — RiskEvaluation.approved = False.
    
    Uses cost_model to compute net P&L projections before approving.
    Half-Kelly position sizing applied after 20 trades; flat 1% before.
    """
    trade_history_stats = trade_history_stats or {}
    violations = []
    warnings = []

    # --- Input validation ---
    if entry_price <= 0 or stop_loss <= 0 or take_profit <= 0:
        violations.append("INVALID_PRICES: entry, stop, or target price is zero or negative")

    if direction == "long" and stop_loss >= entry_price:
        violations.append("INVALID_STOP_LONG: stop_loss must be below entry for long trades")

    if direction == "long" and take_profit <= entry_price:
        violations.append("INVALID_TARGET_LONG: take_profit must be above entry for long trades")

    if direction == "short" and stop_loss <= entry_price:
        violations.append("INVALID_STOP_SHORT: stop_loss must be above entry for short trades")

    if direction == "short" and take_profit >= entry_price:
        violations.append("INVALID_TARGET_SHORT: take_profit must be below entry for short trades")

    if violations:
        return RiskEvaluation(
            approved=False,
            position_size_shares=0,
            position_size_pct=0.0,
            risk_reward_ratio=0.0,
            net_profit_at_target=0.0,
            estimated_transaction_cost=0.0,
            minimum_viable_profit=0.0,
            violations=violations,
            warnings=warnings
        )

    # --- Rule 1: Conviction threshold ---
    if CONVICTION_RANK.get(conviction, 0) < CONVICTION_RANK.get(MIN_CONVICTION_TO_TRADE, 1):
        violations.append(
            f"CONVICTION_TOO_LOW: conviction={conviction}, minimum={MIN_CONVICTION_TO_TRADE}"
        )

    # --- Rule 2: Open positions limit ---
    if open_positions_count >= MAX_OPEN_POSITIONS:
        violations.append(
            f"MAX_POSITIONS_REACHED: {open_positions_count}/{MAX_OPEN_POSITIONS} positions open"
        )

    # --- Rule 3: Sector concentration ---
    if sector_exposure_pct > MAX_SECTOR_CONCENTRATION_PCT:
        violations.append(
            f"SECTOR_CONCENTRATION: {ticker_sector} exposure={sector_exposure_pct:.1%} "
            f"max={MAX_SECTOR_CONCENTRATION_PCT:.1%}"
        )

    # --- Position sizing ---
    risk_per_share = abs(entry_price - stop_loss)
    if risk_per_share <= 0:
        violations.append("ZERO_RISK_PER_SHARE: entry and stop_loss are identical")
        risk_per_share = 0.0001  # Avoid division by zero

    # Kelly criterion (half-Kelly after 20 trades, flat 1% before)
    if trade_history_count >= MIN_TRADES_BEFORE_KELLY:
        # half-Kelly requires win_rate and avg_win/avg_loss from trade history
        # These are passed in via trade_history_stats dict; fall back to flat if missing
        win_rate       = trade_history_stats.get("win_rate", 0.0)
        avg_win_pct    = trade_history_stats.get("avg_win_pct", 0.0)
        avg_loss_pct   = trade_history_stats.get("avg_loss_pct", 0.0)

        kelly_fraction = 0.0
        if win_rate > 0 and avg_loss_pct > 0 and avg_win_pct > 0:
            kelly_fraction = win_rate - ((1.0 - win_rate) / (avg_win_pct / avg_loss_pct))

        if kelly_fraction <= 0:
            # Negative or zero Kelly means no statistical edge — use flat 1%
            risk_fraction = 0.01
            warnings.append(
                f"KELLY_NEGATIVE: win_rate={win_rate:.2f} avg_win={avg_win_pct:.4f} "
                f"avg_loss={avg_loss_pct:.4f} — no statistical edge detected, using 1%"
            )
        else:
            half_kelly    = kelly_fraction / 2.0
            risk_fraction = max(0.005, min(half_kelly, MAX_RISK_PER_TRADE_PCT))
            logger.info(
                "Half-Kelly sizing: win_rate=%.2f avg_win=%.4f avg_loss=%.4f "
                "kelly=%.4f half_kelly=%.4f risk_fraction=%.4f",
                win_rate, avg_win_pct, avg_loss_pct,
                kelly_fraction, half_kelly, risk_fraction
            )

        risk_capital = portfolio_value * risk_fraction
    else:
        # Flat 1% while building track record
        risk_capital = portfolio_value * 0.01
        warnings.append(
            f"KELLY_NOT_APPLIED: only {trade_history_count} trades logged, "
            f"using flat 1% risk until {MIN_TRADES_BEFORE_KELLY} trades completed"
        )

    shares = max(1, int(risk_capital / risk_per_share))
    position_cost = shares * entry_price
    position_size_pct = position_cost / portfolio_value

    # --- Rule 4: Position size limit ---
    if position_size_pct > MAX_RISK_PER_TRADE_PCT * 10:
        # Hard cap at 20% of portfolio regardless of sizing
        shares = max(1, int(portfolio_value * 0.20 / entry_price))
        position_cost = shares * entry_price
        position_size_pct = position_cost / portfolio_value
        warnings.append(
            f"POSITION_CAPPED: sized down to 20% of portfolio"
        )

    # --- Rule 5: Cash buffer ---
    required_cash = position_cost * (1 + CASH_BUFFER_PCT)
    if available_cash < required_cash:
        # Scale down to fit available cash with buffer
        max_affordable = int(available_cash / (entry_price * (1 + CASH_BUFFER_PCT)))
        if max_affordable < 1:
            violations.append(
                f"INSUFFICIENT_CASH: need ${required_cash:.2f}, have ${available_cash:.2f}"
            )
            shares = 0
        else:
            shares = max_affordable
            position_cost = shares * entry_price
            position_size_pct = position_cost / portfolio_value
            warnings.append(
                f"POSITION_REDUCED_FOR_CASH: scaled to {shares} shares "
                f"to maintain {CASH_BUFFER_PCT:.0%} cash buffer"
            )

    # --- Cost and P&L calculations ---
    est_cost = 0.0
    min_viable = 0.0
    net_profit_at_target = 0.0
    rr_ratio = 0.0

    if shares > 0 and cost_model is not None:
        try:
            entry_cost = cost_model.calculate_transaction_cost(entry_price, shares, "buy")
            exit_cost = cost_model.calculate_transaction_cost(take_profit, shares, "sell")
            est_cost = entry_cost + exit_cost
            min_viable = cost_model.minimum_viable_profit(entry_price, shares)

            # Calculate net profit at target (assume 30 days holding for risk eval)
            net_profit_at_target = cost_model.net_pnl(
                entry=entry_price,
                exit=take_profit,
                qty=shares,
                side=direction,
                holding_days=30
            )

            # Reward-to-risk after transaction costs, BEFORE capital-gains tax.
            # Tax is excluded on purpose: it is charged on the winning side only (a short-term
            # loss offsets short-term gains), so including it understated reward/risk and made
            # this gate contradict the orchestrator's minimum target. net_profit_at_target above
            # stays after-tax and still feeds Rule 7.
            stop_exit_cost = cost_model.calculate_transaction_cost(stop_loss, shares, "sell")
            reward = abs(take_profit - entry_price) * shares - entry_cost - exit_cost
            risk = abs(entry_price - stop_loss) * shares + entry_cost + stop_exit_cost
            rr_ratio = reward / risk if risk > 0 else 0.0

        except Exception as e:
            logger.error("Cost model calculation failed: %s", str(e))
            warnings.append(f"COST_MODEL_ERROR: {str(e)}")

    # --- Rule 6: Risk/reward ratio (after costs, before tax) ---
    if rr_ratio < MIN_RISK_REWARD_RATIO and shares > 0:
        violations.append(
            f"RR_TOO_LOW: net R:R={rr_ratio:.2f}, minimum={MIN_RISK_REWARD_RATIO}"
        )

    # --- Rule 7: Trade must clear minimum viable profit ---
    if net_profit_at_target <= min_viable and shares > 0 and min_viable > 0:
        violations.append(
            f"BELOW_MIN_VIABLE: net_profit=${net_profit_at_target:.2f} "
            f"< minimum_viable=${min_viable:.2f} after costs"
        )

    approved = len(violations) == 0 and shares > 0

    if approved:
        logger.info(
            "Risk APPROVED: ticker=N/A shares=%d cost=$%.2f R:R=%.2f net_target=$%.2f",
            shares, est_cost, rr_ratio, net_profit_at_target
        )
    else:
        logger.info(
            "Risk BLOCKED: violations=%d warnings=%d shares=%d",
            len(violations), len(warnings), shares
        )
        for v in violations:
            logger.info("  VIOLATION: %s", v)

    return RiskEvaluation(
        approved=approved,
        position_size_shares=shares,
        position_size_pct=round(position_size_pct, 4),
        risk_reward_ratio=round(rr_ratio, 3),
        net_profit_at_target=round(net_profit_at_target, 2),
        estimated_transaction_cost=round(est_cost, 2),
        minimum_viable_profit=round(min_viable, 2),
        violations=violations,
        warnings=warnings
    )