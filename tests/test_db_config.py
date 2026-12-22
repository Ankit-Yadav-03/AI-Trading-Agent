"""Config loading, dependency wiring, and in-memory SQLite ORM tests."""
from __future__ import annotations

from datetime import date, datetime

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import create_async_engine

import dependencies
from config import Settings, settings
from models.cycle_summary import CycleSummary
from models.database import Base, get_db, init_db
from models.execution_log import ExecutionLog
from models.no_trade_log import NoTradeLog
from models.paper_trading import PaperAccount, PaperOrder, PaperPosition, PendingEntry
from models.signal import (
    QuotaUsage,
    Signal,
    SystemFlag,
    TickerSignalCache,
    WatchlistItem,
)
from models.thesis import TradeThesis
from models.trade import Trade


def test_settings_defaults_without_dotenv():
    cfg = Settings(_env_file=None)
    assert cfg.MARKET == "india"
    assert cfg.MARKET_TIMEZONE == "Asia/Kolkata"
    assert cfg.BROKER == "paper"
    assert cfg.PAPER_INITIAL_CAPITAL == pytest.approx(100_000.0)
    assert cfg.DELIVERY_BROKERAGE_PER_ORDER == 0.0
    assert cfg.DP_CHARGE_PER_SELL == 13.0
    assert cfg.MAX_PORTFOLIO_RISK_PCT == 0.02
    assert cfg.MAX_OPEN_POSITIONS == 10
    assert cfg.MAX_SECTOR_CONCENTRATION == 0.30
    assert cfg.MAX_DAILY_LOSS_PCT == 0.06
    assert cfg.GEMINI_DAILY_QUOTA == 19
    assert cfg.NVIDIA_DAILY_QUOTA == 50
    assert cfg.AZURE_DAILY_QUOTA == 20
    assert cfg.GEMINI_LITE_DAILY_QUOTA == 14400
    assert cfg.OLLAMA_MODEL_TECHNICAL == "qwen3:8b"
    assert cfg.OLLAMA_FALLBACK_MODEL == "qwen2.5:7b"
    assert cfg.UPSTOX_SANDBOX is True


def test_settings_env_overrides(monkeypatch):
    monkeypatch.setenv("BROKER", "upstox")
    monkeypatch.setenv("MAX_OPEN_POSITIONS", "7")
    monkeypatch.setenv("PAPER_INITIAL_CAPITAL", "250000")
    monkeypatch.setenv("DP_CHARGE_PER_SELL", "20")
    monkeypatch.setenv("UNKNOWN_SETTING", "ignored")
    cfg = Settings(_env_file=None)
    assert cfg.BROKER == "upstox"
    assert cfg.MAX_OPEN_POSITIONS == 7
    assert cfg.PAPER_INITIAL_CAPITAL == pytest.approx(250_000.0)
    assert cfg.DP_CHARGE_PER_SELL == pytest.approx(20.0)
    assert not hasattr(cfg, "UNKNOWN_SETTING")


def test_dependency_wiring_and_error_paths(monkeypatch):
    monkeypatch.setattr(settings, "MARKET", "india")
    cm = dependencies.get_cost_model()
    assert cm.__class__.__name__ == "IndiaCostModel"

    cal = dependencies.get_calendar()
    assert cal.__class__.__name__ == "INCalendar"

    monkeypatch.setattr(settings, "MARKET", "us")
    with pytest.raises(ValueError, match="Unknown market"):
        dependencies.get_cost_model()
    with pytest.raises(ValueError, match="Unknown market"):
        dependencies.get_calendar()

    monkeypatch.setattr(settings, "BROKER", "paper")
    monkeypatch.setattr(settings, "UPSTOX_SANDBOX_TOKEN", "")
    monkeypatch.setattr(settings, "UPSTOX_ACCESS_TOKEN", "")
    with pytest.raises(RuntimeError, match="UPSTOX_SANDBOX_TOKEN"):
        dependencies.get_broker(object())

    monkeypatch.setattr(settings, "UPSTOX_SANDBOX_TOKEN", "sandbox-token")
    with pytest.raises(RuntimeError, match="UPSTOX_ACCESS_TOKEN"):
        dependencies.get_broker(object())

    monkeypatch.setattr(settings, "BROKER", "upstox")
    with pytest.raises(RuntimeError, match="UPSTOX_ACCESS_TOKEN"):
        dependencies.get_broker(object())

    monkeypatch.setattr(settings, "BROKER", "unknown")
    with pytest.raises(ValueError, match="Unknown broker"):
        dependencies.get_broker(object())

    monkeypatch.setattr(settings, "DATA_SOURCE", "upstox")
    monkeypatch.setattr(settings, "UPSTOX_ACCESS_TOKEN", "")
    with pytest.raises(RuntimeError, match="UPSTOX_ACCESS_TOKEN"):
        dependencies.get_market_data()

    monkeypatch.setattr(settings, "DATA_SOURCE", "unknown")
    with pytest.raises(ValueError, match="Unknown data source"):
        dependencies.get_market_data()


async def test_base_metadata_has_expected_tables(db_engine_and_factory):
    engine, _ = db_engine_and_factory
    async with engine.connect() as conn:
        names = await conn.run_sync(lambda sync_conn: set(Base.metadata.tables))
    expected = {
        "paper_account", "paper_positions", "paper_orders", "pending_entries",
        "signals", "watchlist", "quota_usage", "system_flags", "ticker_signal_cache",
        "trade_theses", "trades", "cycle_summaries", "execution_logs", "no_trade_log",
    }
    assert expected <= {n for n in names}
    assert len(Base.metadata.tables) >= len(expected)


async def test_orm_roundtrip_paper_account_positions_orders(db_engine_and_factory):
    _, factory = db_engine_and_factory
    async with factory() as session:
        account = PaperAccount(cash=95_000.0, initial_capital=100_000.0)
        order = PaperOrder(
            ticker="TCS", instrument_key="NSE_EQ|X", order_type="limit",
            side="buy", quantity=10, limit_price=100.0, fill_price=None,
            status="pending", cash_before=100_000.0, cash_after=99_000.0,
        )
        position = PaperPosition(
            ticker="TCS", instrument_key="NSE_EQ|X", direction="long",
            quantity=10, avg_entry_price=100.0, last_known_price=105.0,
            unrealized_pnl=50.0, stop_loss=90.0, take_profit=120.0,
            high_watermark=105.0, trailing_stop_pct=3.0, trailing_stop_active=1,
        )
        session.add_all([account, order, position])
        await session.commit()
        assert account.id is not None
        assert account.total_trades == 0
        assert order.id is not None
        assert position.id is not None

    async with factory() as session:
        got_account = (await session.execute(select(PaperAccount))).scalar_one()
        assert got_account.cash == pytest.approx(95_000.0)
        got_order = (await session.execute(select(PaperOrder))).scalar_one()
        assert got_order.fill_price is None
        assert got_order.status == "pending"
        got_position = (await session.execute(select(PaperPosition))).scalar_one()
        assert got_position.ticker == "TCS"
        assert got_position.trailing_stop_active == 1


async def test_pending_entry_can_be_inserted_before_fill(db_engine_and_factory):
    _, factory = db_engine_and_factory
    async with factory() as session:
        entry = PendingEntry(
            order_id="ORD-PENDING-1",
            ticker="INFY",
            instrument_key="NSE_EQ|INFY",
            side="buy",
            quantity=5,
            limit_price=1500.0,
            thesis_id="THESIS-1",
            direction="long",
            stop_loss=1400.0,
            take_profit=1800.0,
        )
        session.add(entry)
        await session.commit()
        assert entry.fill_price is None
        assert entry.fill_status == "pending"

    async with factory() as session:
        entry = (await session.execute(select(PendingEntry))).scalar_one()
        entry.fill_status = "filled"
        entry.fill_price = 1499.5
        entry.filled_at = datetime(2026, 1, 2, 10, 0, 0)
        await session.commit()

    async with factory() as session:
        entry = (await session.execute(select(PendingEntry))).scalar_one()
        assert entry.fill_status == "filled"
        assert entry.fill_price == pytest.approx(1499.5)
        assert entry.filled_at == datetime(2026, 1, 2, 10, 0, 0)
        assert entry.trade_created == 0


async def test_orm_roundtrip_signal_watchlist_quota_flags_cache(db_engine_and_factory):
    _, factory = db_engine_and_factory
    async with factory() as session:
        session.add_all([
            Signal(
                ticker="TCS", agent_type="technical", market="india",
                direction_bias="bullish", confidence=0.75,
                key_factors_json='["a"]', risk_factors_json="[]",
                raw_data_summary="summary",
            ),
            WatchlistItem(ticker="TCS", sector="IT"),
            QuotaUsage(tier="gemini", tokens_used=10, call_count=1, date_str="2026-12-22"),
            SystemFlag(key="HALT_FLAG", value="false", reason="test"),
            TickerSignalCache(
                ticker="TCS", last_signal_price=100.0,
                last_signal_regime="bull_trend",
                last_updated_date=date(2026, 12, 22),
            ),
        ])
        await session.commit()

    async with factory() as session:
        sig = (await session.execute(select(Signal))).scalar_one()
        assert sig.id is not None
        assert sig.direction_bias == "bullish"
        item = (await session.execute(select(WatchlistItem))).scalar_one()
        assert item.active == 1 and item.sector == "IT"
        quota = (await session.execute(select(QuotaUsage))).scalar_one()
        assert quota.call_count == 1 and quota.tokens_used == 10
        flag = (await session.execute(select(SystemFlag))).scalar_one()
        assert flag.key == "HALT_FLAG"
        cache = (await session.execute(select(TickerSignalCache))).scalar_one()
        assert cache.last_signal_price == pytest.approx(100.0)
        assert cache.last_updated_date == date(2026, 12, 22)


async def test_orm_roundtrip_thesis_trade_execution_cycle_notrade(db_engine_and_factory):
    _, factory = db_engine_and_factory
    async with factory() as session:
        thesis = TradeThesis(
            id="TH-1", ticker="TCS", direction="long", conviction="high",
            thesis_text="test", entry_price_target=100.0, stop_loss=90.0,
            take_profit=130.0, position_size_shares=10, position_size_pct=0.1,
        )
        session.add(thesis)
        await session.flush()
        trade = Trade(
            id="TR-1", thesis_id="TH-1", ticker="TCS", direction="long",
            entry_price=100.0, shares=10, broker_order_id="ORD1",
        )
        session.add_all([
            trade,
            ExecutionLog(
                trade_id="TR-1", thesis_id="TH-1", ticker="TCS",
                order_type="entry_limit", order_id="ORD1", direction="long",
                side="buy", shares=10, intended_price=100.0, limit_price=100.0,
                order_status="filled", fill_price=100.0, fill_qty=10,
                slippage_pct=0.0, broker="paper", market="india",
            ),
            CycleSummary(
                started_at=datetime(2026, 12, 22, 9, 0),
                completed_at=datetime(2026, 12, 22, 9, 5),
                duration_seconds=300.0, tickers_total=1, tickers_processed=1,
            ),
            NoTradeLog(
                ticker="INFY", cycle_date=date(2026, 12, 22),
                no_trade_reason="weak volume", signal_agreement="weak",
            ),
        ])
        await session.commit()

    async with factory() as session:
        assert (await session.execute(select(func.count()).select_from(TradeThesis))).scalar_one() == 1
        thesis = (await session.execute(select(TradeThesis))).scalar_one()
        assert thesis.status == "pending"
        trade = (await session.execute(select(Trade))).scalar_one()
        assert trade.status == "open" and trade.market == "us"
        log = (await session.execute(select(ExecutionLog))).scalar_one()
        assert log.order_status == "filled"
        cycle = (await session.execute(select(CycleSummary))).scalar_one()
        assert cycle.tickers_total == 1
        no_trade = (await session.execute(select(NoTradeLog))).scalar_one()
        assert no_trade.no_trade_reason == "weak volume"


async def test_get_db_dependency_commits_closes_and_rolls_back(db_engine_and_factory, monkeypatch):
    _, factory = db_engine_and_factory
    import models.database as database

    monkeypatch.setattr(database, "AsyncSessionLocal", factory)

    gen = get_db()
    session = await gen.__anext__()
    session.add(PaperAccount(cash=1.0, initial_capital=1.0))
    await session.commit()
    with pytest.raises(StopAsyncIteration):
        await gen.__anext__()

    async with factory() as check:
        count = (await check.execute(select(func.count()).select_from(PaperAccount))).scalar_one()
    assert count == 1

    gen2 = get_db()
    session2 = await gen2.__anext__()
    with pytest.raises(RuntimeError, match="boom"):
        await gen2.athrow(RuntimeError("boom"))


async def test_init_db_creates_storage_dir_and_tables(tmp_path, monkeypatch):
    import models.database as database

    db_path = tmp_path / "nested" / "test.db"
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    monkeypatch.setattr(database, "_DB_PATH", str(db_path))
    monkeypatch.setattr(database, "engine", engine)
    try:
        await init_db()
        assert db_path.parent.exists()
        async with engine.connect() as conn:
            tables = await conn.run_sync(
                lambda sync_conn: set(Base.metadata.tables.keys())
            )
            existing = await conn.run_sync(
                lambda sync_conn: set(
                    sync_conn.exec_driver_sql(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).scalars()
                )
            )
        assert "paper_account" in existing
        assert "quota_usage" in existing
        assert tables <= existing
    finally:
        await engine.dispose()
