"""
models/database.py — SQLAlchemy async engine and session factory.
Uses aiosqlite for async SQLite access.
"""
import os
import logging
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import DeclarativeBase

logger = logging.getLogger(__name__)

_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "storage", "trading_agent.db"
)
_DB_URL = f"sqlite+aiosqlite:///{_DB_PATH}"


class Base(DeclarativeBase):
    pass


engine = create_async_engine(
    _DB_URL,
    echo=False,
    connect_args={"check_same_thread": False}
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False
)


async def get_db():
    """Dependency injection: yield an async database session."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception as e:
            await session.rollback()
            logger.error("Database session error: %s", str(e))
            raise
        finally:
            await session.close()


async def init_db():
    """Create all tables. Called once on startup."""
    os.makedirs(os.path.dirname(_DB_PATH), exist_ok=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database initialized at %s", _DB_PATH)
