"""
llm/genai_response.py — Parse a google-genai response into the fields the clients log.

Why this exists: max_output_tokens INCLUDES hidden thinking tokens, so a long internal reasoning
phase can leave too little budget for the visible JSON and silently truncate it. The finish reason
and thinking-token count make that failure visible instead of surfacing later as a JSON parse error.
"""


def parse_response(response) -> tuple[str, int, int, str]:
    """Return (text, total_tokens, thinking_tokens, finish_reason)."""
    text = response.text or ""
    usage = response.usage_metadata
    total = (usage.total_token_count or 0) if usage else 0
    thoughts = (getattr(usage, "thoughts_token_count", 0) or 0) if usage else 0

    finish = "UNKNOWN"
    candidates = getattr(response, "candidates", None) or []
    if candidates and candidates[0].finish_reason is not None:
        reason = candidates[0].finish_reason
        finish = getattr(reason, "name", str(reason))
    return text, total, thoughts, finish
