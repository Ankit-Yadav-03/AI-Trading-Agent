"""
utils/input_archive.py — Append-only archive of every LLM call the analysis agents make.

Why: the models' outputs cannot be replayed honestly from history, because the news,
fundamentals and macro context the agents saw are not reconstructable after the fact. Recording
the exact prompt and response of every call, as it happens, makes a proper later replay possible:
the same recorded inputs can be re-sent to a different model or prompt version, and since the
inputs post-date anything that model was trained on there is no look-ahead leakage.

Purely observational: nothing here changes a decision. Any write failure is logged and swallowed.

Layout:
    storage/agent_inputs/YYYY-MM-DD.jsonl        one JSON object per LLM call
    storage/agent_inputs/system_prompts/<sha>.txt  each distinct system prompt, stored once

Do not commit storage/agent_inputs/ (prompts contain scraped news text).
"""
import contextvars
import hashlib
import json
import logging
import time
from pathlib import Path

from utils.time_utils import now_ist_naive

logger = logging.getLogger(__name__)

ARCHIVE_DIR = Path("storage/agent_inputs")

# Set once per ticker in the analysis loop. asyncio.gather() copies the context when it creates
# its tasks, so the three parallel analysis agents all see the right ticker.
current_ticker: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "archive_current_ticker", default=None
)


def _store_system_prompt(system: str | None) -> str | None:
    if not system:
        return None
    sha = hashlib.sha256(system.encode("utf-8")).hexdigest()[:16]
    path = ARCHIVE_DIR / "system_prompts" / f"{sha}.txt"
    try:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(system, encoding="utf-8")
    except Exception as e:
        logger.warning("Input archive: could not store system prompt: %s", e)
    return sha


def _append(record: dict) -> None:
    try:
        ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
        with open(ARCHIVE_DIR / f"{record['ts'][:10]}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except Exception as e:
        logger.warning("Input archive write failed (decisions unaffected): %s", e)


class ArchivingRouter:
    """Transparent wrapper around LLMRouter: same interface, records each complete() call."""

    def __init__(self, router, agent_name: str):
        self._router = router
        self._agent = agent_name

    def __getattr__(self, name):
        return getattr(self._router, name)

    async def complete(self, *args, **kwargs):
        prompt = kwargs.get("prompt", args[0] if args else None)
        system = kwargs.get("system")
        record = {
            "ts": now_ist_naive().isoformat(timespec="seconds"),
            "agent": self._agent,
            "ticker": current_ticker.get(),
            "task": kwargs.get("task"),
            "extra": {k: v for k, v in kwargs.items() if k not in ("prompt", "system", "task")},
            "system_sha": _store_system_prompt(system),
            "prompt": prompt,
        }
        started = time.monotonic()
        try:
            text, tokens, tier = await self._router.complete(*args, **kwargs)
        except Exception as e:
            record.update(error=repr(e), latency_ms=int((time.monotonic() - started) * 1000))
            _append(record)
            raise
        record.update(response=text, tokens=tokens, tier=tier,
                      latency_ms=int((time.monotonic() - started) * 1000))
        _append(record)
        return text, tokens, tier