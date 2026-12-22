"""Shared pytest configuration and fixtures.

Tests are offline: API credentials are blanked in the environment before any
application module imports config.settings (environment values take precedence
over the local .env file), and external calls are mocked at the boundary.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Never allow a developer's real credentials or broker settings to leak into a test.
os.environ.update({
    "BROKER": "paper",
    "DATA_SOURCE": "upstox",
    "MARKET": "india",
    "MARKET_TIMEZONE": "Asia/Kolkata",
    "UPSTOX_SANDBOX": "true",
    "UPSTOX_SANDBOX_TOKEN": "",
    "UPSTOX_USERNAME": "",
    "UPSTOX_PASSWORD": "",
    "UPSTOX_PIN": "",
    "UPSTOX_TOTP_SECRET": "",
    "UPSTOX_API_KEY": "",
    "UPSTOX_SECRET_KEY": "",
    "UPSTOX_ACCESS_TOKEN": "",
    "ZERODHA_API_KEY": "",
    "ZERODHA_ACCESS_TOKEN": "",
    "NVIDIA_API_KEY": "",
    "GEMINI_API_KEY": "",
    "AZURE_OPENAI_KEY": "",
    "AZURE_OPENAI_ENDPOINT": "",
    "NEWS_API_KEY": "",
    "OLLAMA_BASE_URL": "http://127.0.0.1:9",
    "LOG_LEVEL": "WARNING",
})


@pytest.fixture(autouse=True)
def isolate_input_archive(tmp_path, monkeypatch):
    """Keep ArchivingRouter writes inside pytest's temp directory."""
    import utils.input_archive as input_archive

    monkeypatch.setattr(input_archive, "ARCHIVE_DIR", tmp_path / "agent_inputs")


def _register_all_models():
    # Import every ORM module so Base.metadata contains all tables.
    import models.cycle_summary  # noqa: F401
    import models.execution_log  # noqa: F401
    import models.no_trade_log  # noqa: F401
    import models.paper_trading  # noqa: F401
    import models.signal  # noqa: F401
    import models.thesis  # noqa: F401
    import models.trade  # noqa: F401
    from models.database import Base

    return Base


@pytest_asyncio.fixture
async def db_engine_and_factory():
    """Fresh in-memory async SQLite database with all ORM tables created."""
    Base = _register_all_models()
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    try:
        yield engine, factory
    finally:
        await engine.dispose()
