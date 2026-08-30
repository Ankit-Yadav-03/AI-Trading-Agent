"""
scripts/migrate_paper_trading.py — Add paper trading tables to SQLite.

Run this ONCE after copying paper_trading.py to models/.
Safe to run multiple times — uses CREATE TABLE IF NOT EXISTS via SQLAlchemy.

What this does:
  - Creates paper_account table
  - Creates paper_positions table
  - Creates paper_orders table
  - Does NOT touch existing tables (trade, thesis, signals, watchlist etc.)
  - Seeds paper_account with PAPER_INITIAL_CAPITAL if no account exists yet

Usage:
  python scripts/migrate_paper_trading.py

After running:
  Restart the server. PaperBroker will find the account in SQLite
  and load the correct cash/capital on every startup.
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from dotenv import load_dotenv
load_dotenv()


async def main():
    from models.database import engine, init_db, AsyncSessionLocal
    from models.paper_trading import PaperAccount, PaperPosition, PaperOrder, PendingEntry, Base
    from sqlalchemy import inspect, text
    import uuid
    from datetime import datetime, UTC

    print()
    print("=" * 55)
    print("  Paper Trading — Database Migration")
    print("=" * 55)

    # Create all tables (including new paper trading ones)
    # SQLAlchemy only creates tables that don't exist yet
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    print("  Tables created/verified:")
    async with engine.connect() as conn:
        result = await conn.execute(
            text("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        )
        tables = [row[0] for row in result.fetchall()]
        for t in tables:
            print(f"    ✓ {t}")

    # Check if paper_account needs seeding
    from sqlalchemy import select
    async with AsyncSessionLocal() as session:
        result = await session.execute(select(PaperAccount).limit(1))
        account = result.scalar_one_or_none()

        if account is None:
            from config import settings
            initial = settings.PAPER_INITIAL_CAPITAL

            account = PaperAccount(
                id=str(uuid.uuid4()),
                cash=initial,
                initial_capital=initial,
                total_realized_pnl=0.0,
                total_trades=0,
                winning_trades=0,
                losing_trades=0,
                created_at=datetime.now(UTC),
                updated_at=datetime.now(UTC)
            )
            session.add(account)
            await session.commit()

            print()
            print(f"  Paper account seeded:")
            print(f"    Initial capital: ₹{initial:,.2f}")
            print(f"    Cash:            ₹{initial:,.2f}")
            print(f"    Account ID:      {account.id}")
        else:
            print()
            print(f"  Existing paper account found (not modified):")
            print(f"    Cash:              ₹{account.cash:,.2f}")
            print(f"    Initial capital:   ₹{account.initial_capital:,.2f}")
            print(f"    Realized P&L:      ₹{account.total_realized_pnl:,.2f}")
            print(f"    Total trades:      {account.total_trades}")
            print(f"    Created:           {account.created_at.strftime('%Y-%m-%d')}")

    print()
    print("  Migration complete. Restart the server.")
    print()


if __name__ == "__main__":
    asyncio.run(main())