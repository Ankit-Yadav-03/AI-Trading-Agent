"""
config.py — Pydantic-settings based configuration loader.
All secrets and settings come from .env exclusively.
"""
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # Market configuration
    UPSTOX_SANDBOX: bool = True
    UPSTOX_SANDBOX_TOKEN: str = ""
    UPSTOX_USERNAME: str = ""
    UPSTOX_PASSWORD: str = ""
    UPSTOX_PIN: str = ""
    UPSTOX_TOTP_SECRET: str = ""
    UPSTOX_API_KEY: str = ""
    UPSTOX_SECRET_KEY: str = ""
    UPSTOX_REDIRECT_URI: str = "http://localhost:8080/callback"
    UPSTOX_ACCESS_TOKEN: str = ""

    BROKER: str = "paper"
    PAPER_INITIAL_CAPITAL: float = 100000.0
    DATA_SOURCE: str = "upstox"
    MARKET: str = "india"
    MARKET_TIMEZONE: str = "Asia/Kolkata"

    # Delivery-equity fee schedule of the broker you are paper trading AS (or going live with).
    # Costs feed the risk agent (net R:R, minimum viable profit), paper P&L and the backtests.
    # Change these two values in .env when you switch BROKER (zerodha / upstox / ...);
    # take them from that broker's published charges page.
    DELIVERY_BROKERAGE_PER_ORDER: float = 0.0   # flat INR per executed order (Zerodha delivery: 0)
    DP_CHARGE_PER_SELL: float = 13.0            # INR per scrip per sell day, EXCLUDING 18% GST (Zerodha: 13.0 = 15.34 incl.)


    AUTO_APPROVE_HIGH_CONVICTION: bool = True

    # Zerodha
    ZERODHA_API_KEY: str = ""
    ZERODHA_ACCESS_TOKEN: str = ""

    # NVIDIA NIM (Tier 2a)
    NVIDIA_API_KEY: str = ""
    NVIDIA_BASE_URL: str = "https://integrate.api.nvidia.com/v1"

    # Gemini Flash (Tier 2b)
    GEMINI_API_KEY: str = ""

    # Azure OpenAI (Tier 3)
    AZURE_OPENAI_KEY: str = ""
    AZURE_OPENAI_ENDPOINT: str = ""
    AZURE_OPENAI_DEPLOYMENT: str = "gpt-4o"

    # NewsAPI
    NEWS_API_KEY: str = ""

    # Ollama
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL_TECHNICAL: str = "qwen3:8b"
    OLLAMA_MODEL_FUNDAMENTAL: str = "qwen3:8b"
    OLLAMA_MODEL_MACRO: str = "qwen3:8b"
    OLLAMA_MODEL_REVIEW: str = "qwen3:8b"
    OLLAMA_FALLBACK_MODEL: str = "qwen2.5:7b"

    # Risk parameters
    MAX_PORTFOLIO_RISK_PCT: float = 0.02
    MAX_OPEN_POSITIONS: int = 10
    MAX_SECTOR_CONCENTRATION: float = 0.30
    ANALYSIS_CYCLE_MINUTES: int = 60
    MAX_DAILY_LOSS_PCT: float = 0.06

    # Quota limits
    NVIDIA_DAILY_QUOTA: int = 50
    GEMINI_DAILY_QUOTA: int = 19
    AZURE_DAILY_QUOTA: int = 20
    GEMINI_LITE_DAILY_QUOTA: int = 14400
    GEMINI_LITE_THINKING_LEVEL: str = "minimal"
    GEMINI_LITE_MAX_OUTPUT_TOKENS: int = 4096
    GEMINI_THINKING_LEVEL: str = "low"
    GEMINI_MAX_OUTPUT_TOKENS: int = 8192

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "logs/agent.log"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()