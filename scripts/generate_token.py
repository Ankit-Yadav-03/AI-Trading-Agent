"""
scripts/generate_token.py — Daily Upstox access token generator.

Token validity: expires at 3:30 AM IST next day (per Upstox docs).
Run this every day before market open (e.g. 9:00 PM IST).

TWO MODES:

Mode 1 — TOTP automated (recommended, fully headless):
  Requires TOTP enabled on your Upstox account and UPSTOX_TOTP_SECRET in .env.
  Uses upstox-totp package (pip install upstox-totp).
  Zero manual steps — runs unattended.

  Required .env keys:
    UPSTOX_USERNAME      (your 10-digit mobile number)
    UPSTOX_PASSWORD      (your Upstox login password)
    UPSTOX_PIN           (your Upstox 6-digit PIN)
    UPSTOX_TOTP_SECRET   (32-char secret shown when enabling TOTP)
    UPSTOX_API_KEY       (from developer.upstox.com app)
    UPSTOX_SECRET_KEY    (from developer.upstox.com app)
    UPSTOX_REDIRECT_URI  (must match app registration exactly)

Mode 2 — Manual browser (fallback, no TOTP needed):
  Opens login URL in your browser. You complete login manually.
  Script catches the redirect code via local HTTP server.
  Exchanges code for token automatically.

  Required .env keys:
    UPSTOX_API_KEY
    UPSTOX_SECRET_KEY
    UPSTOX_REDIRECT_URI  (must be http://127.0.0.1:8080/callback)

After token generation (both modes):
  - Prints the token
  - Writes UPSTOX_ACCESS_TOKEN=<token> into .env automatically
  - The trading agent reads it from .env on next startup

Usage:
  python scripts/generate_token.py           # auto-detects mode
  python scripts/generate_token.py --manual  # force manual browser mode
  python scripts/generate_token.py --totp    # force TOTP mode
"""
import argparse
import os
import re
import sys
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# Load .env before importing settings
from dotenv import load_dotenv, set_key
load_dotenv()

_ENV_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
_TOKEN_ENDPOINT = "https://api.upstox.com/v2/login/authorization/token"
_AUTH_DIALOG = "https://api.upstox.com/v2/login/authorization/dialog"

# ─────────────────────────────────────────────────────────────────────────────
# Shared: exchange auth code for access token
# ─────────────────────────────────────────────────────────────────────────────

def exchange_code_for_token(code: str, api_key: str, secret_key: str, redirect_uri: str) -> str:
    """
    Exchange OAuth auth code for access token.
    POST https://api.upstox.com/v2/login/authorization/token
    Returns access_token string.
    Raises on failure.
    """
    payload = {
        "code": code,
        "client_id": api_key,
        "client_secret": secret_key,
        "redirect_uri": redirect_uri,
        "grant_type": "authorization_code"
    }
    headers = {
        "accept": "application/json",
        "Content-Type": "application/x-www-form-urlencoded"
    }
    response = httpx.post(_TOKEN_ENDPOINT, data=payload, headers=headers, timeout=15)

    if response.status_code != 200:
        raise RuntimeError(
            f"Token exchange failed: HTTP {response.status_code}\n{response.text}"
        )

    data = response.json()
    token = data.get("access_token")
    if not token:
        raise RuntimeError(f"No access_token in response: {data}")
    return token


def save_token_to_env(token: str):
    """Write UPSTOX_ACCESS_TOKEN into .env file."""
    if not os.path.exists(_ENV_FILE):
        print(f"WARNING: .env not found at {_ENV_FILE}. Creating it.")
        open(_ENV_FILE, "w").close()

    set_key(_ENV_FILE, "UPSTOX_ACCESS_TOKEN", token)
    print(f"  Saved to .env: UPSTOX_ACCESS_TOKEN={token[:20]}...")


def print_token_info(token: str):
    import pytz
    from datetime import datetime, timedelta
    ist = pytz.timezone("Asia/Kolkata")
    now = datetime.now(ist)
    # Token expires at 3:30 AM IST next day
    if now.hour < 3 or (now.hour == 3 and now.minute < 30):
        expires = now.replace(hour=3, minute=30, second=0, microsecond=0)
    else:
        tomorrow = now + timedelta(days=1)
        expires = tomorrow.replace(hour=3, minute=30, second=0, microsecond=0)

    print()
    print("=" * 55)
    print("  Upstox Access Token Generated")
    print("=" * 55)
    print(f"  Token:   {token[:30]}...")
    print(f"  Expires: {expires.strftime('%Y-%m-%d %H:%M IST')} (3:30 AM next day)")
    print(f"  Length:  {len(token)} chars")
    print("=" * 55)
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Mode 1: TOTP automated
# ─────────────────────────────────────────────────────────────────────────────

def generate_totp_mode():
    """
    Fully automated token generation using upstox-totp package.
    Requires: pip install upstox-totp
    Reads credentials from .env via upstox-totp's built-in env loader.

    upstox-totp expects these env vars (matching its own naming convention):
      UPSTOX_USERNAME, UPSTOX_PASSWORD, UPSTOX_PIN_CODE, UPSTOX_TOTP_SECRET,
      UPSTOX_CLIENT_ID (= UPSTOX_API_KEY), UPSTOX_CLIENT_SECRET (= UPSTOX_SECRET_KEY),
      UPSTOX_REDIRECT_URI
    """
    try:
        from upstox_totp import UpstoxTOTP
    except ImportError:
        print("ERROR: upstox-totp not installed.")
        print("  Run: pip install upstox-totp")
        sys.exit(1)

    # upstox-totp uses UPSTOX_CLIENT_ID and UPSTOX_CLIENT_SECRET internally.
    # If your .env uses UPSTOX_API_KEY / UPSTOX_SECRET_KEY, map them here.
    api_key = os.getenv("UPSTOX_API_KEY", "")
    secret_key = os.getenv("UPSTOX_SECRET_KEY", "")

    if api_key and not os.getenv("UPSTOX_CLIENT_ID"):
        os.environ["UPSTOX_CLIENT_ID"] = api_key
    if secret_key and not os.getenv("UPSTOX_CLIENT_SECRET"):
        os.environ["UPSTOX_CLIENT_SECRET"] = secret_key

    # Map PIN if needed
    pin = os.getenv("UPSTOX_PIN", os.getenv("UPSTOX_PIN_CODE", ""))
    if pin and not os.getenv("UPSTOX_PIN_CODE"):
        os.environ["UPSTOX_PIN_CODE"] = pin

    # Validate required keys
    required = {
        "UPSTOX_USERNAME": os.getenv("UPSTOX_USERNAME"),
        "UPSTOX_PASSWORD": os.getenv("UPSTOX_PASSWORD"),
        "UPSTOX_PIN_CODE": os.getenv("UPSTOX_PIN_CODE"),
        "UPSTOX_TOTP_SECRET": os.getenv("UPSTOX_TOTP_SECRET"),
        "UPSTOX_CLIENT_ID": os.getenv("UPSTOX_CLIENT_ID"),
        "UPSTOX_CLIENT_SECRET": os.getenv("UPSTOX_CLIENT_SECRET"),
        "UPSTOX_REDIRECT_URI": os.getenv("UPSTOX_REDIRECT_URI"),
    }
    missing = [k for k, v in required.items() if not v]
    if missing:
        print("ERROR: Missing required .env keys for TOTP mode:")
        for k in missing:
            print(f"  {k}")
        print()
        print("Either add them to .env or use --manual mode instead.")
        sys.exit(1)

    print("Generating token via TOTP (automated)...")
    try:
        upx = UpstoxTOTP()
        response = upx.app_token.get_access_token()
        if not response.success or not response.data:
            err = response.error if hasattr(response, "error") else "Unknown error"
            raise RuntimeError(f"TOTP token generation failed: {err}")

        token = response.data.access_token
        print(f"  User: {response.data.user_name} ({response.data.user_id})")
        print(f"  Broker: {response.data.broker}")
        save_token_to_env(token)
        print_token_info(token)
        return token

    except Exception as e:
        print(f"ERROR: TOTP mode failed: {e}")
        print("Try --manual mode as fallback.")
        sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# Mode 2: Manual browser
# ─────────────────────────────────────────────────────────────────────────────

_captured_code = None


class _CallbackHandler(BaseHTTPRequestHandler):
    """Local HTTP server to catch Upstox OAuth redirect."""

    def do_GET(self):
        global _captured_code
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)

        if "code" in params:
            _captured_code = params["code"][0]
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"""
                <html><body style="font-family:sans-serif;text-align:center;padding:60px">
                <h2 style="color:green">Login successful!</h2>
                <p>Access token is being generated. You can close this tab.</p>
                </body></html>
            """)
        else:
            error = params.get("error", ["unknown"])[0]
            self.send_response(400)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(
                f"<html><body><h2 style='color:red'>Error: {error}</h2></body></html>".encode()
            )

    def log_message(self, format, *args):
        pass  # Suppress server logs


def generate_manual_mode():
    """
    Manual browser OAuth flow.
    - Opens login URL in browser
    - Waits for redirect to localhost:8080/callback
    - Exchanges code for token
    Redirect URI in Upstox app MUST be: http://127.0.0.1:8080/callback
    """
    api_key = os.getenv("UPSTOX_API_KEY", "")
    secret_key = os.getenv("UPSTOX_SECRET_KEY", "")
    redirect_uri = os.getenv("UPSTOX_REDIRECT_URI", "http://127.0.0.1:8080/callback")

    if not api_key or not secret_key:
        print("ERROR: UPSTOX_API_KEY and UPSTOX_SECRET_KEY must be set in .env")
        sys.exit(1)

    # Validate redirect URI is localhost for manual mode
    parsed_redirect = urlparse(redirect_uri)
    if parsed_redirect.hostname not in ("127.0.0.1", "localhost"):
        print(
            f"ERROR: For manual mode, UPSTOX_REDIRECT_URI must be http://127.0.0.1:<port>/callback\n"
            f"  Current value: {redirect_uri}\n"
            f"  Update it in your Upstox app settings and in .env"
        )
        sys.exit(1)

    port = parsed_redirect.port or 8080
    callback_path = parsed_redirect.path or "/callback"

    # Build auth URL
    params = {
        "response_type": "code",
        "client_id": api_key,
        "redirect_uri": redirect_uri
    }
    auth_url = f"{_AUTH_DIALOG}?{urlencode(params)}"

    print(f"Opening Upstox login in browser...")
    print(f"  URL: {auth_url[:80]}...")
    print(f"  Waiting for callback on port {port}...")
    print()
    print("  If browser doesn't open, paste this URL manually:")
    print(f"  {auth_url}")
    print()

    webbrowser.open(auth_url)

    # Start local server to catch redirect
    server = HTTPServer(("127.0.0.1", port), _CallbackHandler)
    server.timeout = 120  # 2 min timeout
    print("Waiting for you to complete login (120s timeout)...")

    global _captured_code
    _captured_code = None
    start = datetime.now()

    while _captured_code is None:
        server.handle_request()
        elapsed = (datetime.now() - start).total_seconds()
        if elapsed > 120:
            print("ERROR: Login timed out after 120 seconds.")
            sys.exit(1)

    server.server_close()
    code = _captured_code
    print(f"  Auth code received.")

    print("Exchanging auth code for access token...")
    try:
        token = exchange_code_for_token(code, api_key, secret_key, redirect_uri)
        save_token_to_env(token)
        print_token_info(token)
        return token
    except Exception as e:
        print(f"ERROR: Token exchange failed: {e}")
        sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# Sandbox token — no OAuth needed
# ─────────────────────────────────────────────────────────────────────────────

def generate_sandbox_token():
    """
    For sandbox mode: token is generated once from Upstox developer portal.
    Valid for 30 days. No OAuth flow needed.
    Just reads UPSTOX_SANDBOX_TOKEN from .env and sets UPSTOX_ACCESS_TOKEN.
    """
    sandbox_token = os.getenv("UPSTOX_SANDBOX_TOKEN", "")
    if not sandbox_token:
        print("ERROR: UPSTOX_SANDBOX_TOKEN not set in .env")
        print(
            "  Get it from: account.upstox.com/developer/apps → your app → Sandbox tab → Generate Token"
        )
        sys.exit(1)

    save_token_to_env(sandbox_token)
    print("Sandbox token set as UPSTOX_ACCESS_TOKEN in .env")
    print(f"  Token: {sandbox_token[:20]}... (30-day validity)")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate Upstox access token and save to .env"
    )
    parser.add_argument(
        "--manual", action="store_true",
        help="Force manual browser OAuth mode (no TOTP required)"
    )
    parser.add_argument(
        "--totp", action="store_true",
        help="Force TOTP automated mode (requires upstox-totp + TOTP credentials)"
    )
    parser.add_argument(
        "--sandbox", action="store_true",
        help="Set sandbox token from UPSTOX_SANDBOX_TOKEN in .env (30-day validity)"
    )
    args = parser.parse_args()

    print()
    print("Upstox Token Generator")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    if args.sandbox:
        generate_sandbox_token()
        return

    if args.totp:
        generate_totp_mode()
        return

    if args.manual:
        generate_manual_mode()
        return

    # Auto-detect: if TOTP credentials present, use TOTP, else manual
    has_totp = bool(
        os.getenv("UPSTOX_TOTP_SECRET") and
        os.getenv("UPSTOX_USERNAME") and
        os.getenv("UPSTOX_PASSWORD")
    )
    is_sandbox = os.getenv("UPSTOX_SANDBOX", "true").lower() == "true"

    if is_sandbox:
        print("Detected UPSTOX_SANDBOX=true. Using sandbox token mode.")
        generate_sandbox_token()
    elif has_totp:
        print("Detected TOTP credentials. Using automated TOTP mode.")
        generate_totp_mode()
    else:
        print("No TOTP credentials found. Using manual browser mode.")
        generate_manual_mode()


if __name__ == "__main__":
    main()