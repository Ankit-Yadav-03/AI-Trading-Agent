"""
agents/base_agent.py — Abstract base class for all trading agents.
Defines the contract every agent must fulfill.
"""
import logging
from abc import ABC, abstractmethod
from datetime import datetime

from utils.time_utils import now_ist_naive


class BaseAgent(ABC):
    """
    Abstract base class for all agents in the trading system.
    Every agent has a name, logger, and run() method.
    No agent may import any broker SDK, yfinance, or kiteconnect directly.
    All external dependencies are injected through the constructor.
    """

    def __init__(self, name: str):
        self.name = name
        self.logger = logging.getLogger(f"agent.{name}")
        self._last_run: datetime | None = None
        self._run_count: int = 0
        self._error_count: int = 0

    @abstractmethod
    async def run(self, *args, **kwargs):
        """
        Main execution method. Every agent implements this.
        Must handle its own exceptions — never crash the scheduler.
        """
        ...

    def _log_run_start(self, context: str = ""):
        self.logger.info("Agent [%s] starting. context=%s run_count=%d", self.name, context, self._run_count)

    def _log_run_end(self, success: bool, summary: str = ""):
        self._run_count += 1
        self._last_run = now_ist_naive()
        if success:
            self.logger.info("Agent [%s] completed. summary=%s", self.name, summary)
        else:
            self._error_count += 1
            self.logger.error("Agent [%s] failed. summary=%s errors=%d", self.name, summary, self._error_count)

    def status(self) -> dict:
        return {
            "name": self.name,
            "last_run": self._last_run.isoformat() if self._last_run else None,
            "run_count": self._run_count,
            "error_count": self._error_count
        }
