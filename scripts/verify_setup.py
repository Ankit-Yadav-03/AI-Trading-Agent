"""
scripts/verify_setup.py — Pre-flight setup verification.
Run before first startup to check Ollama, .env, and dependencies.
Usage: python scripts/verify_setup.py
"""
import sys
import os
import asyncio

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


def check(label, ok, detail=""):
    icon = "✓" if ok else "✗"
    status = "OK" if ok else "FAIL"
    line = f"  [{icon}] {label}: {status}"
    if detail:
        line += f" — {detail}"
    print(line)
    return ok


def check_env():
    print("\n── .env ──")
    env_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
    if not os.path.exists(env_file):
        check(".env file", False, "Copy .env.example to .env and fill in your values")
        return False
    check(".env file", True)

    from dotenv import load_dotenv
    load_dotenv(env_file)

    from config import settings
    all_ok = True
    all_ok &= check("UPSTOX_API_KEY", bool(settings.UPSTOX_API_KEY))
    all_ok &= check("NVIDIA_API_KEY", bool(settings.NVIDIA_API_KEY), "Required for Tier 2a LLM")
    all_ok &= check("GEMINI_API_KEY", bool(settings.GEMINI_API_KEY), "Required for Tier 2b LLM")
    check("NEWS_API_KEY", bool(settings.NEWS_API_KEY), "Optional — news analysis degraded without it")
    check("AZURE_OPENAI_KEY", bool(settings.AZURE_OPENAI_KEY), "Optional — Tier 3 escalation only")
    return all_ok


def check_imports():
    print("\n── Python dependencies ──")
    deps = [
        ("fastapi", "fastapi"),
        ("uvicorn", "uvicorn"),
        ("apscheduler", "apscheduler"),
        ("sqlalchemy", "sqlalchemy"),
        ("aiosqlite", "aiosqlite"),
        ("chromadb", "chromadb"),
        ("pandas", "pandas"),
        ("pandas_ta", "pandas_ta"),
        ("yfinance", "yfinance"),
        ("alpaca_trade_api", "alpaca_trade_api"),
        ("pandas_market_calendars", "pandas_market_calendars"),
        ("httpx", "httpx"),
        ("pydantic_settings", "pydantic_settings"),
    ]
    all_ok = True
    for label, module in deps:
        try:
            __import__(module)
            check(label, True)
        except ImportError as e:
            check(label, False, str(e))
            all_ok = False
    return all_ok


async def check_ollama():
    print("\n── Ollama ──")
    try:
        import httpx
        from config import settings
        async with httpx.AsyncClient(timeout=5) as client:
            res = await client.get(f"{settings.OLLAMA_BASE_URL}/api/tags")
            if res.status_code != 200:
                check("Ollama server", False, f"HTTP {res.status_code}")
                return False
            check("Ollama server", True, settings.OLLAMA_BASE_URL)

            data = res.json()
            models = [m["name"] for m in data.get("models", [])]
            fallback_ok = any(settings.OLLAMA_FALLBACK_MODEL.split(":")[0] in m for m in models)

            check(f"Fallback model ({settings.OLLAMA_FALLBACK_MODEL})", fallback_ok,
                  "Run: ollama pull " + settings.OLLAMA_FALLBACK_MODEL if not fallback_ok else "")
            return True
    except Exception as e:
        check("Ollama server", False, f"Cannot connect: {str(e)} — Is Ollama running?")
        return False



async def main():
    print("=" * 55)
    print("  AI Trading Agent — Setup Verification")
    print("=" * 55)

    env_ok = check_env()
    deps_ok = check_imports()
    ollama_ok = await check_ollama()

    print("\n── Summary ──")
    all_clear = env_ok and deps_ok and ollama_ok 
    if all_clear:
        print("  ✓ All checks passed. Run: uvicorn main:app --reload")
    else:
        print("  ✗ Fix the issues above before starting the server.")
        if not ollama_ok:
            print("\n  Ollama quickstart:")
            from config import settings
            print(f"    1. Install Ollama: https://ollama.com")
            print(f"    3. ollama pull {settings.OLLAMA_FALLBACK_MODEL}")
            print(f"    4. ollama serve")
    print()


if __name__ == "__main__":
    asyncio.run(main())
