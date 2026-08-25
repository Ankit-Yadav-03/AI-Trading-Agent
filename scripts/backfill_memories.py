"""
scripts/backfill_memories.py — Backfill ChromaDB with reviews of existing closed trades.
Run after initial setup if you already have closed trades that haven't been reviewed.
Usage: python scripts/backfill_memories.py
"""
import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from dotenv import load_dotenv
load_dotenv()

from models.database import init_db, AsyncSessionLocal
from models.trade import Trade
from sqlalchemy import select


async def main():
    await init_db()

    from config import settings
    from cost_model.india_cost_model import IndiaCostModel
    from llm.ollama_client import OllamaClient
    from llm.nvidia_client import NvidiaClient
    from llm.gemini_client import GeminiClient
    from llm.azure_client import AzureClient
    from llm.quota_manager import QuotaManager
    from llm.router import LLMRouter
    from memory.vector_store import VectorStore
    from agents.review_agent import ReviewAgent

    lock = asyncio.Lock()
    ollama = OllamaClient(settings.OLLAMA_BASE_URL, settings.OLLAMA_FALLBACK_MODEL, lock)
    nvidia = NvidiaClient(settings.NVIDIA_API_KEY, settings.NVIDIA_BASE_URL)
    gemini = GeminiClient(settings.GEMINI_API_KEY)
    azure = AzureClient(settings.AZURE_OPENAI_KEY, settings.AZURE_OPENAI_ENDPOINT, settings.AZURE_OPENAI_DEPLOYMENT)
    quota = QuotaManager(AsyncSessionLocal)
    router = LLMRouter(ollama, nvidia, gemini, azure, quota)
    vector_store = VectorStore()
    cost_model = IndiaCostModel()
    review_agent = ReviewAgent(router, vector_store, cost_model)

    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(Trade).where(
                Trade.status.in_(["closed", "stopped_out"]),
                Trade.review_completed == 0
            )
        )
        trades = result.scalars().all()

    print(f"Found {len(trades)} unreviewed closed trades")
    for trade in trades:
        print(f"  Reviewing: {trade.id} {trade.ticker} {trade.direction} {trade.status}")
        async with AsyncSessionLocal() as session:
            success = await review_agent.run(trade.id, session)
        print(f"    {'OK' if success else 'FAILED'}")

    stats = vector_store.get_collection_stats()
    print(f"\nDone. Total memories in ChromaDB: {stats['total_memories']}")


if __name__ == "__main__":
    asyncio.run(main())
