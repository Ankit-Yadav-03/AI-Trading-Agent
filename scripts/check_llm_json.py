"""
scripts/check_llm_json.py — Diagnose malformed LLM JSON from the input archive.

Reads storage/agent_inputs/*.jsonl (written by utils/input_archive.py), tries to parse every
response as JSON, and reports failures per agent/model tier with the evidence that separates the
usual causes:
  - TRUNCATED: the text stops mid-structure (no closing brace) and failing calls cluster at the
    same token count -> an output-token cap, often eaten by the model's hidden "thinking" tokens.
    Fix: raise the cap / lower the thinking budget / use the provider's JSON-schema mode.
  - WRAPPED: valid JSON inside prose or ``` fences the parser does not strip.
  - INVALID: complete-looking text that still is not JSON (stray quotes, trailing commas).

Usage (repo root):
    python scripts/check_llm_json.py                 # all archived days
    python scripts/check_llm_json.py 2026-10-21      # one day
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ARCHIVE_DIR = Path("storage/agent_inputs")
FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def classify(text: str) -> str | None:
    """None if the response parses; otherwise TRUNCATED / WRAPPED / INVALID."""
    stripped = FENCE.sub("", text.strip())
    try:
        json.loads(stripped)
        return None
    except json.JSONDecodeError:
        pass
    start, end = stripped.find("{"), stripped.rfind("}")
    if start != -1 and end > start:
        try:
            json.loads(stripped[start:end + 1])
            return "WRAPPED"
        except json.JSONDecodeError:
            pass
    return "TRUNCATED" if not stripped.rstrip().endswith(("}", "]")) else "INVALID"


def main():
    day = sys.argv[1] if len(sys.argv) > 1 else "*"
    files = sorted(ARCHIVE_DIR.glob(f"{day}.jsonl"))
    if not files:
        print(f"No archive files found in {ARCHIVE_DIR} for '{day}'. Is utils/input_archive.py deployed?")
        return
    calls = defaultdict(int)
    failures = defaultdict(list)
    ok_tokens = defaultdict(list)
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            key = (rec.get("agent"), rec.get("tier"))
            calls[key] += 1
            if "error" in rec:
                failures[key].append(("PROVIDER_ERROR", rec))
                continue
            kind = classify(rec.get("response") or "")
            if kind is None:
                ok_tokens[key].append(rec.get("tokens") or 0)
            else:
                failures[key].append((kind, rec))

    print(f"{'agent':<32}{'tier':<14}{'calls':>6}{'fail':>6}{'fail%':>7}  causes")
    for key in sorted(calls, key=lambda k: -len(failures[k])):
        fails = failures[key]
        causes = Counter(k for k, _ in fails)
        print(f"{str(key[0]):<32}{str(key[1]):<14}{calls[key]:>6}{len(fails):>6}"
              f"{len(fails) / calls[key] * 100:>6.0f}%  {dict(causes)}")

    shown = 0
    for key, fails in failures.items():
        toks = [r.get("tokens") or 0 for _, r in fails]
        if toks and len(set(toks)) <= max(1, len(toks) // 3):
            print(f"\nNOTE {key}: failing calls share a near-identical token count {sorted(set(toks))[:5]} "
                  f"(successes max {max(ok_tokens[key], default=0)}) -> likely an output-token cap.")
        for kind, rec in fails:
            if shown >= 6:
                break
            text = (rec.get("response") or rec.get("error") or "")
            print(f"\n[{kind}] {rec.get('agent')} {rec.get('ticker')} tier={rec.get('tier')} tokens={rec.get('tokens')} "
                  f"len={len(text)}\n  ...{text[-140:]!r}")
            shown += 1


if __name__ == "__main__":
    main()
