"""
scripts/migrate_add_no_trade_log.py
Adds the no_trade_log table to trading_agent.db.

Run once:
    python scripts/migrate_add_no_trade_log.py

Safe to run multiple times — skips if table already exists.
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


async def migrate():
    from models.database import engine, Base
    # Import model so Base.metadata knows about it
    from models.no_trade_log import NoTradeLog  # noqa: F401

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    print("Migration complete — no_trade_log table created (or already existed).")


if __name__ == "__main__":
    asyncio.run(migrate())