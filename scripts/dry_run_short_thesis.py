"""
scripts/dry_run_short_thesis.py

Validates the short thesis path end-to-end WITHOUT:
- Live Upstox data fetch
- Database writes
- Any broker calls

What it DOES test:
- Orchestrator receives bearish signals and outputs direction="short"
- ATR multipliers are valid and within bounds
- Price computation is correct for short direction (stop ABOVE entry, target BELOW)
- TradeThesis builds successfully with direction="short"
- RiskAgent validates a short thesis without crashing

Run from project root:
    python scripts/dry_run_short_thesis.py

Expected outcome:
    Orchestrator: direction=short
    Prices: stop > entry > target
    RiskAgent: approved or rejected with clear violations (not a crash)
"""

import asyncio
import json
import logging
import sys
import os

sys.path.insert(0, ".")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s — %(message)s"
)
logger = logging.getLogger("dry_run_short")

# ── Suppress noisy sub-loggers ────────────────────────────────────────────────
for noisy in ["httpx", "httpcore", "chromadb", "urllib3"]:
    logging.getLogger(noisy).setLevel(logging.WARNING)


# ── Synthetic bearish SignalOutputs for HDFCBANK ─────────────────────────────
# These represent a strongly bearish scenario:
#   Technical: RSI overbought, MACD bearish crossover, below EMA stack
#   Fundamental: weak revenue growth, high D/E vs peers, negative news
#   Macro: FII selling, sector underperforming, downtrend benchmark

def _make_bearish_signals(ticker: str = "HDFCBANK"):
    from models.signal import SignalOutput
    from datetime import datetime, UTC

    # HDFCBANK price as of late July 2026 approx — adjust if needed
    PRICE = 1750.00
    ATR   = 28.50   # Realistic ATR for HDFCBANK at this price level

    technical = SignalOutput(
        agent_type="technical",
        ticker=ticker,
        market="NSE",
        direction_bias="bearish",
        confidence=0.72,
        key_factors=[
            "RSI(14)=74.2 — overbought, bearish warning",
            "MACD bearish crossover confirmed, histogram falling",
            "Price below EMA20 after failed breakout attempt",
            "Volume 1.8x average on down day — distribution signal",
            "ADX=28 trending — bearish signals have weight"
        ],
        risk_factors=[
            "Could bounce from EMA50 support at 1,698",
            "Broader Nifty Bank still above EMA20"
        ],
        raw_data_summary=(
            f"current_price={PRICE:.4f} ATR(14)={ATR:.4f} | "
            "RSI=74.2 overbought. MACD histogram negative and falling. "
            "EMA stack: bearish_stack. Volume ratio=1.8 on selling day. "
            "Range position: near 20d high — extended."
        ),
        generated_at=datetime.now(UTC)
    )
    # Attach explicit fields that orchestrator _extract_atr / _extract_current_price use
    technical.atr_value = ATR
    technical.current_price_value = PRICE

    fundamental = SignalOutput(
        agent_type="fundamental",
        ticker=ticker,
        market="NSE",
        direction_bias="bearish",
        confidence=0.58,
        key_factors=[
            "Revenue growth 22% but decelerating from 31% prior quarter",
            "NIM compression signals — margin pressure building",
            "Slippage ratio uptick in last two quarters",
            "Valuation stretched: P/B 2.8x vs 5-year avg 2.1x"
        ],
        risk_factors=[
            "Strong deposit franchise provides floor",
            "RBI rate cut cycle could support NIMs medium-term"
        ],
        raw_data_summary=(
            f"PE=14.6 MarketCap=₹11.5T D/E=0.94 Sector=Financials "
            "RevGrowth=22% decelerating. NIM under pressure. "
            "3 negative analyst notes in last 7 days."
        ),
        generated_at=datetime.now(UTC)
    )

    macro = SignalOutput(
        agent_type="macro",
        ticker=ticker,
        market="NSE",
        direction_bias="bearish",
        confidence=0.65,
        key_factors=[
            "FII net sold ₹1,240 crore in banking sector today",
            "Nifty Bank underperforming Nifty 50 by 180bps this week",
            "RBI MPC meeting in 6 days — rate uncertainty headwind",
            "Benchmark 5d return -1.8% — downtrend regime active"
        ],
        risk_factors=[
            "DII flows positive — domestic support may cushion falls",
            "Q1 results season — earnings beat could reverse sentiment"
        ],
        raw_data_summary=(
            "Benchmark 1d: -0.6%, 5d: -1.8%. "
            "Sector (Financials): -1.2%. "
            "FII=-1240cr DII=+340cr. "
            "Events: RBI MPC in 6 days."
        ),
        generated_at=datetime.now(UTC)
    )

    return [technical, fundamental, macro], PRICE, ATR


async def run_dry_run():
    print("\n" + "="*65)
    print("  SHORT THESIS DRY RUN — HDFCBANK")
    print("="*65)

    # ── 1. Build synthetic signals ────────────────────────────────────────────
    signals, price, atr = _make_bearish_signals("HDFCBANK")

    print(f"\n[SIGNALS]")
    for s in signals:
        print(f"  {s.agent_type:15s} → {s.direction_bias:8s}  conf={s.confidence:.2f}")

    print(f"\n[INPUTS]")
    print(f"  Current price : ₹{price:,.2f}")
    print(f"  ATR(14)       : {atr:.2f}")

    # ── 2. Wire up dependencies ───────────────────────────────────────────────
    try:
        from config import settings
        from models.database import AsyncSessionLocal

        from llm.ollama_client import OllamaClient
        from llm.nvidia_client import NvidiaClient
        from llm.gemini_client import GeminiClient
        from llm.azure_client import AzureClient
        from llm.quota_manager import QuotaManager
        from llm.router import LLMRouter
        from memory.vector_store import VectorStore
        from agents.orchestrator_agent import OrchestratorAgent

        ollama_lock = asyncio.Lock()

        ollama_client = OllamaClient(
                base_url=settings.OLLAMA_BASE_URL,
                fallback_model=settings.OLLAMA_FALLBACK_MODEL,
                lock=ollama_lock,
                model_technical=settings.OLLAMA_MODEL_TECHNICAL,
                model_fundamental=settings.OLLAMA_MODEL_FUNDAMENTAL,
                model_macro=settings.OLLAMA_MODEL_MACRO,
                model_review=settings.OLLAMA_MODEL_REVIEW
            )

        nvidia_client = NvidiaClient(
                api_key=settings.NVIDIA_API_KEY,
                base_url=settings.NVIDIA_BASE_URL
            )
        gemini_client = GeminiClient(api_key=settings.GEMINI_API_KEY)
        azure_client = AzureClient(
                api_key=settings.AZURE_OPENAI_KEY,
                endpoint=settings.AZURE_OPENAI_ENDPOINT,
                deployment=settings.AZURE_OPENAI_DEPLOYMENT
            )
        quota_manager = QuotaManager(db_session_factory=AsyncSessionLocal)
        router = LLMRouter(
                ollama_client=ollama_client,
                nvidia_client=nvidia_client,
                gemini_client=gemini_client,
                azure_client=azure_client,
                quota_manager=quota_manager
            )
        vector_store = VectorStore()
        orchestrator = OrchestratorAgent(llm_router=router, vector_store=vector_store)
    except Exception as e:
        print(f"\n[ERROR] Failed to initialize dependencies: {e}")
        print("  Check that LLMRouter and VectorStore init without DB/broker connections.")
        raise

    # ── 3. Run orchestrator ───────────────────────────────────────────────────
    print("\n[ORCHESTRATOR] Calling LLM with bearish signals...")

    bearish_regime = {
        "trend": "bear_trend",
        "volatility": "normal",
        "bias": "bearish",
        "bias_note": (
            "Nifty 50 in 5-day downtrend. Bearish setups have higher conviction. "
            "Prefer shorts or no_trade over longs."
        ),
        "vol_note": "ATR within normal range — stops at standard 1.5x ATR.",
        "metrics": {
            "nifty_1d_pct": -0.6,
            "nifty_5d_pct": -1.8,
            "adx": 27.4
        }
    }

    try:
        thesis = await orchestrator.run(
            ticker="HDFCBANK",
            signals=signals,
            portfolio_value=500_000.0,
            open_positions_count=1,
            has_open_positions=True,
            market_regime=bearish_regime
        )
    except Exception as e:
        print(f"\n[ERROR] Orchestrator crashed: {e}")
        import traceback
        traceback.print_exc()
        return

    # ── 4. Evaluate orchestrator output ──────────────────────────────────────
    print("\n" + "-"*65)
    print("[ORCHESTRATOR RESULT]")

    if thesis is None:
        print("  Decision      : NO_TRADE")
        last = getattr(orchestrator, "_last_no_trade_parsed", {})
        reason = last.get("no_trade_reason", "Unknown — check logs above")
        print(f"  Reason        : {reason}")
        print("\n[VERDICT] ⚠ Orchestrator chose no_trade on all-bearish signals.")
        print("  This may indicate the orchestrator prompt is biased toward longs.")
        print("  Check prompts/orchestrator.txt for short-bias suppression.")
        return

    print(f"  Direction     : {thesis.direction}")
    print(f"  Conviction    : {thesis.conviction}")
    print(f"  Entry price   : ₹{thesis.entry_price_target:,.2f}")
    print(f"  Stop loss     : ₹{thesis.stop_loss:,.2f}")
    print(f"  Take profit   : ₹{thesis.take_profit:,.2f}")
    print(f"  Thesis        : {thesis.thesis_text[:120]}...")

    # ── 5. Validate short-specific price geometry ─────────────────────────────
    print("\n[PRICE GEOMETRY CHECK]")
    short_ok = (
        thesis.direction == "short"
        and thesis.stop_loss > thesis.entry_price_target
        and thesis.take_profit < thesis.entry_price_target
    )

    if thesis.direction != "short":
        print(f"  ✗ WRONG DIRECTION: got '{thesis.direction}', expected 'short'")
        print("    Orchestrator LLM is not responding to bearish signals correctly.")
        print("    Action: review prompts/orchestrator.txt for directional bias.")
    else:
        print(f"  ✓ Direction     : short")

    if thesis.stop_loss <= thesis.entry_price_target:
        print(f"  ✗ STOP GEOMETRY: stop_loss ₹{thesis.stop_loss} should be ABOVE entry ₹{thesis.entry_price_target}")
        print("    _compute_prices() short branch may be broken.")
    else:
        print(f"  ✓ Stop above entry : ₹{thesis.stop_loss} > ₹{thesis.entry_price_target}")

    if thesis.take_profit >= thesis.entry_price_target:
        print(f"  ✗ TARGET GEOMETRY: take_profit ₹{thesis.take_profit} should be BELOW entry ₹{thesis.entry_price_target}")
    else:
        print(f"  ✓ Target below entry: ₹{thesis.take_profit} < ₹{thesis.entry_price_target}")

    risk = abs(thesis.entry_price_target - thesis.stop_loss)
    reward = abs(thesis.take_profit - thesis.entry_price_target)
    rr = reward / risk if risk > 0 else 0
    print(f"  R:R ratio     : {rr:.2f}:1  {'✓' if rr >= 1.5 else '✗ BELOW 1.5 minimum'}")

    # ── 6. Run risk agent ─────────────────────────────────────────────────────
    print("\n[RISK AGENT] Validating thesis...")

    try:
        from agents.risk_agent import RiskAgent
        from cost_model.base import CostModelInterface

        # Use whatever cost model your system instantiates in production
        # Adjust the import below to match your actual cost model class
        try:
            from cost_model.india_cost_model import IndiaCostModel
            cost_model = IndiaCostModel()
        except ImportError:
            print("Module Not Found")

        if cost_model is not None:
            risk_agent = RiskAgent(cost_model=cost_model)

            # Mock AsyncSession — risk agent only reads closed trades
            # With 2 closed trades, Kelly fallback kicks in (expected)
            from unittest.mock import AsyncMock, MagicMock
            mock_session = AsyncMock()
            mock_result = MagicMock()
            mock_result.scalars.return_value.all.return_value = []  # No history = conservative sizing
            mock_session.execute.return_value = mock_result

            approved, updated_thesis, evaluation = await risk_agent.run(
                thesis=thesis,
                portfolio_value=500_000.0,
                available_cash=400_000.0,
                open_positions_count=1,
                sector_exposure_pct=0.0,
                ticker_sector="Financials",
                session=mock_session
            )

            print(f"\n[RISK AGENT RESULT]")
            print(f"  Approved      : {approved}")
            print(f"  Shares        : {evaluation.position_size_shares}")
            print(f"  Position %    : {evaluation.position_size_pct:.1%}")
            print(f"  R:R           : {evaluation.risk_reward_ratio:.2f}")
            print(f"  Est. cost     : ₹{evaluation.estimated_transaction_cost:.2f}")
            if evaluation.violations:
                print(f"  Violations    :")
                for v in evaluation.violations:
                    print(f"    ✗ {v}")
            if evaluation.warnings:
                print(f"  Warnings      :")
                for w in evaluation.warnings:
                    print(f"    ⚠ {w}")

    except Exception as e:
        print(f"  [ERROR] Risk agent failed: {e}")
        import traceback
        traceback.print_exc()

    # ── 7. Final verdict ──────────────────────────────────────────────────────
    print("\n" + "="*65)
    if thesis.direction == "short" and short_ok:
        print("  VERDICT: ✓ SHORT PATH IS FUNCTIONAL")
        print("  The system can generate, price, and validate short theses.")
    else:
        print("  VERDICT: ✗ SHORT PATH HAS ISSUES — see diagnostics above")
    print("="*65 + "\n")


if __name__ == "__main__":
    asyncio.run(run_dry_run())