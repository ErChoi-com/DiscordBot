#!/usr/bin/env python3
"""Automate DeepSeek token harvesting and verification using Playwright.

Usage (from rebuilt_app/):
    python scripts/harvest_deepseek_token.py           # Extract if session exists, or open login window
    python scripts/harvest_deepseek_token.py --login   # Explicitly open browser window to log in
    python scripts/harvest_deepseek_token.py --test    # Test current token in .env with a live query
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from services.resumes import deepseek_web  # noqa: E402
from services.resumes.deepseek_web import normalize_token  # noqa: E402

ENV_PATH = REPO_ROOT / ".env"
DEFAULT_PROFILE = REPO_ROOT / "chrome_profile"


def update_env_token(token: str) -> None:
    """Safely update or add DEEPSEEK_WEB_TOKEN in .env preserving formatting."""
    content = ""
    if ENV_PATH.exists():
        content = ENV_PATH.read_text(encoding="utf-8")

    lines = content.splitlines()
    found = False
    new_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("DEEPSEEK_WEB_TOKEN=") or stripped.startswith("DEEPSEEK_WEB_TOKEN ="):
            new_lines.append(f"DEEPSEEK_WEB_TOKEN={token}")
            found = True
        else:
            new_lines.append(line)

    if not found:
        if new_lines and new_lines[-1] != "":
            new_lines.append("")
        new_lines.append(f"DEEPSEEK_WEB_TOKEN={token}")

    ENV_PATH.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    print(f"Updated DEEPSEEK_WEB_TOKEN in {ENV_PATH}")


def probe_local_storage(page) -> str | None:
    try:
        raw = page.evaluate("() => window.localStorage.getItem('userToken')")
        if raw:
            norm = normalize_token(raw)
            if norm:
                return norm
    except Exception:
        pass
    return None


def harvest_token(profile_path: Path, force_login: bool = False, timeout_seconds: int = 180) -> str | None:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Playwright is not installed in current environment.")
        return None

    profile_path.mkdir(parents=True, exist_ok=True)
    captured_token: str | None = None

    with sync_playwright() as p:
        # First, try headless if not forcing interactive login
        if not force_login:
            print(f"Checking existing session in {profile_path} (headless)...")
            try:
                ctx = p.chromium.launch_persistent_context(
                    user_data_dir=str(profile_path),
                    headless=True,
                )
                page = ctx.new_page()
                page.goto("https://chat.deepseek.com", wait_until="domcontentloaded", timeout=20000)
                time.sleep(2)
                captured_token = probe_local_storage(page)
                ctx.close()
                if captured_token:
                    print("Found active session token in profile!")
                    return captured_token
                print("No active login session found in profile.")
            except Exception as exc:
                print(f"Headless probe failed: {exc}")

        # Open headed browser for user to log in
        print("\n" + "=" * 60)
        print("Opening browser window for DeepSeek login...")
        print("Please log into https://chat.deepseek.com in the browser window.")
        print(f"Waiting up to {timeout_seconds} seconds for login completion...")
        print("=" * 60 + "\n")

        try:
            ctx = p.chromium.launch_persistent_context(
                user_data_dir=str(profile_path),
                headless=False,
                channel="chrome",
            )
        except Exception:
            ctx = p.chromium.launch_persistent_context(
                user_data_dir=str(profile_path),
                headless=False,
            )
        page = ctx.new_page()

        # Listen for any authorization headers in the background too
        def on_request(request):
            nonlocal captured_token
            if captured_token:
                return
            auth = request.headers.get("authorization") or ""
            if "chat.deepseek.com" in request.url and auth.lower().startswith("bearer "):
                tok = auth[7:].strip()
                if tok and len(tok) > 20:
                    captured_token = tok

        page.on("request", on_request)
        page.goto("https://chat.deepseek.com", wait_until="domcontentloaded")

        start_time = time.monotonic()
        while time.monotonic() - start_time < timeout_seconds:
            if captured_token:
                break
            tok = probe_local_storage(page)
            if tok:
                captured_token = tok
                break
            time.sleep(1.5)

        ctx.close()

    return captured_token


def test_live_query(token: str) -> bool:
    print(f"\nTesting live query against DeepSeek web API...")
    try:
        reply = deepseek_web.generate(token, "Say 'DeepSeek connected!' in 3 words.", timeout_seconds=45.0)
        print("\nLive Response Received:")
        print("-" * 40)
        print(reply.strip())
        print("-" * 40)
        print("DeepSeek web chat endpoint is WORKING perfectly!")
        return True
    except Exception as exc:
        print(f"\nLive query failed: {type(exc).__name__}: {exc}")
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Harvest and verify DeepSeek web token")
    parser.add_argument("--login", action="store_true", help="Force opening headed browser for login")
    parser.add_argument("--test", action="store_true", help="Test token currently saved in .env")
    parser.add_argument("--token", type=str, default="", help="Manually test or save a provided token")
    args = parser.parse_args()

    if args.token:
        token = normalize_token(args.token)
        update_env_token(token)
        return 0 if test_live_query(token) else 1

    if args.test:
        from services.resumes.listing import _deepseek_web_token
        token = _deepseek_web_token()
        if not token:
            print("No DEEPSEEK_WEB_TOKEN found in .env or environment.")
            return 1
        return 0 if test_live_query(token) else 1

    token = harvest_token(DEFAULT_PROFILE, force_login=args.login)
    if not token:
        print("\nCould not capture DeepSeek token. Please try again with --login or paste into .env.")
        return 1

    print(f"\nSuccessfully harvested token! (length={len(token)})")
    update_env_token(token)
    ok = test_live_query(token)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
