"""
cost_model/base.py — CostModelInterface abstract base class.
All transaction cost logic must go through this interface.
"""
from abc import ABC, abstractmethod


class CostModelInterface(ABC):
    """
    Abstract interface for transaction cost calculations.
    Market-agnostic: implementations handle US or Indian cost structures.
    """

    @abstractmethod
    def calculate_transaction_cost(self, price: float, qty: int, side: str) -> float:
        """
        Return total transaction cost in currency units.
        side: "buy" or "sell"
        """
        ...

    @abstractmethod
    def calculate_tax_on_profit(self, profit: float, holding_days: int) -> float:
        """
        Return tax liability on realized profit.
        holding_days determines STCG vs LTCG treatment where applicable.
        """
        ...

    @abstractmethod
    def minimum_viable_profit(self, price: float, qty: int) -> float:
        """
        Return minimum profit needed to break even after all costs.
        Trade must exceed this threshold to be worth entering.
        """
        ...

    @abstractmethod
    def net_pnl(
        self,
        entry: float,
        exit: float,
        qty: int,
        side: str,
        holding_days: int
    ) -> float:
        """
        Return actual net P&L after all costs and applicable taxes.
        side: "long" or "short"
        """
        ...
