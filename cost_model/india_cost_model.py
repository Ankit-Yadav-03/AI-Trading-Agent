"""
cost_model/india_cost_model.py — IndiaCostModel for Indian delivery (CNC) equity trading.

Charges:
- Brokerage: broker-specific, flat per executed order (settings.DELIVERY_BROKERAGE_PER_ORDER;
  Zerodha delivery: 0)
- DP (depository participant) charge: broker-specific, flat per scrip per sell day,
  excluding GST (settings.DP_CHARGE_PER_SELL; Zerodha: 13.0). Charged on SELL only, regardless
  of quantity — so it weighs heavily on small positions.
- STT: 0.1% on sell side only
- Exchange transaction charge: 0.00325% of turnover
- SEBI charge: 0.0001% of turnover
- GST: 18% on (brokerage + DP charge + exchange charge + SEBI charge)
- Stamp duty: 0.015% on buy side only

The two broker-specific values come from config so that switching BROKER only needs a .env
change. Pass explicit values to the constructor to override (tests, comparing brokers).

Tax:
- STCG: 15% (holding < 365 days)
- LTCG: 10% above ₹1 lakh exempt per year (holding >= 365 days)
"""
import logging

from config import settings
from cost_model.base import CostModelInterface

logger = logging.getLogger(__name__)

_STT_RATE = 0.001              # 0.1% on sell side
_EXCHANGE_CHARGE_RATE = 0.0000325  # 0.00325% of turnover
_SEBI_CHARGE_RATE = 0.000001       # 0.0001% of turnover
_GST_RATE = 0.18               # 18% on (brokerage + DP + exchange + SEBI)
_STAMP_DUTY_RATE = 0.00015     # 0.015% on buy side
_STCG_RATE = 0.15              # 15% short-term capital gains tax
_LTCG_RATE = 0.10              # 10% long-term capital gains tax
_LTCG_EXEMPT = 100_000         # ₹1 lakh exempt per year (LTCG)
_LTCG_HOLDING_DAYS = 365       # Holding period for LTCG treatment


class IndiaCostModel(CostModelInterface):
    """
    India cost model for delivery equity trading.
    Statutory rates are module-level constants (update as regulations change); broker-specific
    brokerage and DP charge are read from settings unless passed explicitly.
    """

    def __init__(
        self,
        dp_charge_per_sell: float | None = None,
        brokerage_per_order: float | None = None,
    ):
        super().__init__()
        self._dp_charge = (settings.DP_CHARGE_PER_SELL
                           if dp_charge_per_sell is None else dp_charge_per_sell)
        self._brokerage = (settings.DELIVERY_BROKERAGE_PER_ORDER
                           if brokerage_per_order is None else brokerage_per_order)
        if self._dp_charge < 0 or self._brokerage < 0:
            raise ValueError("DP charge and brokerage must be >= 0")

    @property
    def dp_charge_incl_gst(self) -> float:
        """DP charge per sell as actually debited (INR, GST included)."""
        return self._dp_charge * (1 + _GST_RATE)

    def calculate_transaction_cost(self, price: float, qty: int, side: str) -> float:
        """
        Return total transaction cost in INR for one side of a trade.
        side: "buy" or "sell"
        """
        turnover = price * qty
        stt = turnover * _STT_RATE if side == "sell" else 0.0
        exchange_charge = turnover * _EXCHANGE_CHARGE_RATE
        sebi_charge = turnover * _SEBI_CHARGE_RATE
        stamp_duty = turnover * _STAMP_DUTY_RATE if side == "buy" else 0.0
        brokerage = self._brokerage
        dp_charge = self._dp_charge if side == "sell" else 0.0
        gst = (brokerage + dp_charge + exchange_charge + sebi_charge) * _GST_RATE
        total = stt + exchange_charge + sebi_charge + stamp_duty + brokerage + dp_charge + gst

        logger.debug(
            "India cost (%s): turnover=%.2f stt=%.2f exchange=%.2f sebi=%.2f "
            "stamp=%.2f brokerage=%.2f dp=%.2f gst=%.2f total=%.2f",
            side, turnover, stt, exchange_charge, sebi_charge, stamp_duty,
            brokerage, dp_charge, gst, total
        )
        return total

    def calculate_tax_on_profit(self, profit: float, holding_days: int) -> float:
        """
        Return Indian capital gains tax on realized profit.
        STCG (< 365 days): 15%
        LTCG (>= 365 days): 10% above ₹1 lakh annual exemption
        """
        if profit <= 0:
            return 0.0

        if holding_days < _LTCG_HOLDING_DAYS:
            tax = profit * _STCG_RATE
            logger.debug(
                "India STCG: profit=%.2f holding=%d days tax=%.2f",
                profit, holding_days, tax
            )
            return tax
        else:
            taxable = max(0.0, profit - _LTCG_EXEMPT)
            tax = taxable * _LTCG_RATE
            logger.debug(
                "India LTCG: profit=%.2f holding=%d days exempt=%.2f taxable=%.2f tax=%.2f",
                profit, holding_days, _LTCG_EXEMPT, taxable, tax
            )
            return tax

    def minimum_viable_profit(self, price: float, qty: int) -> float:
        """
        Return minimum profit required to break even after all costs.
        Set to 1.5x of total round-trip costs to ensure the trade is genuinely worthwhile.
        """
        buy_cost = self.calculate_transaction_cost(price, qty, "buy")
        sell_cost = self.calculate_transaction_cost(price, qty, "sell")
        return (buy_cost + sell_cost) * 1.5

    def net_pnl(
        self,
        entry: float,
        exit: float,
        qty: int,
        side: str,
        holding_days: int
    ) -> float:
        """
        Return actual net P&L in INR after all costs and applicable taxes.
        side: "long" or "short"
        """
        if side == "long":
            gross = (exit - entry) * qty
        else:
            gross = (entry - exit) * qty

        buy_cost = self.calculate_transaction_cost(entry, qty, "buy")
        sell_cost = self.calculate_transaction_cost(exit, qty, "sell")
        profit_before_tax = gross - buy_cost - sell_cost
        tax = self.calculate_tax_on_profit(max(0.0, profit_before_tax), holding_days)
        net = profit_before_tax - tax

        logger.debug(
            "India net_pnl: entry=%.4f exit=%.4f qty=%d side=%s holding=%d "
            "gross=%.2f buy_cost=%.2f sell_cost=%.2f tax=%.2f net=%.2f",
            entry, exit, qty, side, holding_days,
            gross, buy_cost, sell_cost, tax, net
        )
        return net