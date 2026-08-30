"""
memory/vector_store.py — ChromaDB wrapper for all RAG operations.
Market-filtered retrieval ensures US memories don't contaminate Indian trading.
Embedded, no separate server process.
"""
import logging
import os
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from memory.schemas import TradeMemory

logger = logging.getLogger(__name__)

_CHROMA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "storage", "chroma"
)
_COLLECTION_NAME = "trade_memories"
_N_RESULTS_DEFAULT = 5


class VectorStore:
    """
    ChromaDB wrapper for trade memory storage and retrieval.
    All write operations include market metadata for filtered retrieval.
    All read operations filter by current market to prevent cross-market pollution.
    """

    def __init__(self):
        os.makedirs(_CHROMA_PATH, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=_CHROMA_PATH,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        self._collection = self._client.get_or_create_collection(
            name=_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
        logger.info(
            "VectorStore initialized at %s. Collection '%s' has %d documents.",
            _CHROMA_PATH, _COLLECTION_NAME, self._collection.count()
        )

    def store_memory(self, memory: TradeMemory) -> bool:
        """
        Store a trade memory in ChromaDB.
        Returns True if stored successfully.
        """
        try:
            # Use trade_id as the document ID — idempotent
            self._collection.upsert(
                ids=[memory.trade_id],
                documents=[memory.embedded_text],
                metadatas=[memory.metadata]
            )
            logger.info(
                "Trade memory stored: trade_id=%s ticker=%s market=%s outcome=%s",
                memory.trade_id, memory.ticker, memory.market, memory.outcome
            )
            return True
        except Exception as e:
            logger.error("Failed to store trade memory %s: %s", memory.trade_id, str(e))
            return False

    def retrieve_similar(
        self,
        query: str,
        market: str,
        n_results: int = _N_RESULTS_DEFAULT,
        outcome_filter: Optional[str] = None,
        market_regime: Optional[str] = None,
        min_similarity: float = 0.35
    ) -> list:
        """
        Retrieve semantically similar trade memories, filtered by market.
        market filter is MANDATORY — always pass the current market config.
        Returns list of dicts with memory text and metadata.

        Parameters:
          market_regime: if provided, filters memories to only this regime
            (e.g. "bull_trend", "bear_trend", "sideways"). Bull market memories retrieved
            in a bear regime are actively harmful context — the setup worked
            in a completely different market environment.
            When None, retrieves across all regimes (acceptable when regime
            is unknown or when you want cross-regime context explicitly).

          min_similarity: minimum cosine similarity score to include in results.
            ChromaDB with MiniLM returns top-N regardless of relevance — without
            a floor, semantically unrelated memories (similarity < 0.3) are
            injected into the orchestrator prompt as noise.
            Default 0.35 — empirically safe for MiniLM cosine space:
              < 0.2  → unrelated
              0.2-0.35 → tangentially related (exclude)
              0.35-0.6 → topically similar (include)
              > 0.6  → highly similar setup (include)
            Set to 0.0 to disable filtering (e.g. for debugging or when
            collection is small and any context is better than none).
        """
        if self._collection.count() == 0:
            logger.debug("VectorStore is empty — no memories to retrieve")
            return []

        # ── Build where clause ────────────────────────────────────────────────
        # market filter is always applied — cross-market contamination is a
        # hard correctness issue, not an optional preference.
        # market_regime filter is applied when provided — missing regime metadata
        # (stored as "unknown") will not match a real regime filter, which is
        # correct: don't use memories with unknown regime as regime-specific context.
        filters = [{"market": {"$eq": market}}]

        if market_regime:
            filters.append({"market_regime": {"$eq": market_regime}})

        if outcome_filter:
            filters.append({"outcome": {"$eq": outcome_filter}})

        if len(filters) == 1:
            where_clause = filters[0]
        else:
            where_clause = {"$and": filters}

        try:
            # Clamp n_results to available documents
            available = self._collection.count()
            # Fetch extra results to account for similarity filtering —
            # if min_similarity > 0 we may discard some, so fetch more upfront
            fetch_n = min(n_results * 3, available) if min_similarity > 0 else min(n_results, available)
            if fetch_n == 0:
                return []

            results = self._collection.query(
                query_texts=[query],
                n_results=fetch_n,
                where=where_clause,
                include=["documents", "metadatas", "distances"]
            )

            memories = []
            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]

            filtered_out = 0
            for doc, meta, dist in zip(documents, metadatas, distances):
                similarity = round(1 - dist, 4)

                # Apply minimum similarity threshold
                if similarity < min_similarity:
                    filtered_out += 1
                    logger.debug(
                        "Memory filtered below threshold: similarity=%.4f "
                        "min=%.2f ticker=%s regime=%s",
                        similarity, min_similarity,
                        meta.get("ticker", "?"), meta.get("market_regime", "?")
                    )
                    continue

                memories.append({
                    "text": doc,
                    "metadata": meta,
                    "similarity_score": similarity
                })

                # Stop once we have enough results after filtering
                if len(memories) >= n_results:
                    break

            if filtered_out > 0:
                logger.info(
                    "Similarity filter removed %d low-relevance memories "
                    "(threshold=%.2f) for market=%s regime=%s",
                    filtered_out, min_similarity, market,
                    market_regime or "any"
                )

            logger.info(
                "Retrieved %d memories for market=%s regime=%s query='%s...'",
                len(memories), market, market_regime or "any", query[:50]
            )
            return memories

        except Exception as e:
            logger.error("VectorStore retrieval failed: %s", str(e))
            return []

    def retrieve_by_ticker(self, ticker: str, market: str, n_results: int = 10) -> list:
        """Retrieve all past memories for a specific ticker and market."""
        if self._collection.count() == 0:
            return []

        try:
            available = self._collection.count()
            actual_n = min(n_results, available)
            if actual_n == 0:
                return []

            results = self._collection.query(
                query_texts=[f"{ticker} trade history"],
                n_results=actual_n,
                where={
                    "$and": [
                        {"ticker": {"$eq": ticker}},
                        {"market": {"$eq": market}}
                    ]
                },
                include=["documents", "metadatas", "distances"]
            )

            memories = []
            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]

            for doc, meta in zip(documents, metadatas):
                memories.append({"text": doc, "metadata": meta})

            logger.info(
                "Retrieved %d ticker memories: ticker=%s market=%s",
                len(memories), ticker, market
            )
            return memories
        except Exception as e:
            logger.error("Ticker memory retrieval failed: %s", str(e))
            return []

    def get_collection_stats(self) -> dict:
        """Return basic statistics about the memory collection."""
        try:
            count = self._collection.count()
            return {
                "total_memories": count,
                "collection_name": _COLLECTION_NAME,
                "storage_path": _CHROMA_PATH
            }
        except Exception as e:
            logger.error("Error getting collection stats: %s", str(e))
            return {"total_memories": 0, "error": str(e)}

    def delete_memory(self, trade_id: str) -> bool:
        """Delete a specific memory by trade ID."""
        try:
            self._collection.delete(ids=[trade_id])
            logger.info("Deleted memory: trade_id=%s", trade_id)
            return True
        except Exception as e:
            logger.error("Failed to delete memory %s: %s", trade_id, str(e))
            return False