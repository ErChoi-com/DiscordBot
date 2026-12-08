"""
One-time setup: log into Reddit using the bot's Chrome profile.
Optionally copies an existing Chrome profile's session first (if you're already logged in there).
Run once — the bot uses the saved session automatically on every start.

Do NOT run this while the bot is running: validation launches the same runtime
Chrome profile the bot uses, and two owners of that profile will conflict.

Usage:
    python scripts/setup_reddit_browser.py
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services import platform_support

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    print("playwright not installed. Run:  pip install playwright && playwright install chrome")
    sys.exit(1)

_SESSION_FILES = ["Cookies", "Preferences", "Login Data"]
_SESSION_DIRS  = ["Network", "Local Storage", "Session Storage", "IndexedDB"]

BOT_PROFILE = Path(__file__).resolve().parents[1] / "chrome_profile"


def _find_profiles() -> list[tuple[str, str, Path]]:
    """Every browser profile on this machine, across all user-data dirs the
    platform shim knows about (Chrome and Chromium)."""
    profiles = []
    for user_data in platform_support.chrome_user_data_dirs():
        try:
            entries = sorted(user_data.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.name != "Default" and not entry.name.startswith("Profile "):
                continue
            if not (entry / "Preferences").exists():
                continue
            try:
                prefs = json.loads((entry / "Preferences").read_text(encoding="utf-8", errors="ignore"))
                name = (prefs.get("profile") or {}).get("name") or entry.name
                accounts = prefs.get("account_info") or []
                email = accounts[0].get("email") if accounts else None
                where = f"{user_data.name}/{entry.name}"
                label = f"{name} — {email}  ({where})" if email else f"{name}  ({where})"
            except Exception:
                label = f"{user_data.name}/{entry.name}"
            profiles.append((label, entry.name, entry))
    return profiles


def _copy_profile(src_profile: Path) -> None:
    """Copy session files from an existing Chrome profile into the bot profile."""
    dst = BOT_PROFILE / "Default"
    dst.mkdir(parents=True, exist_ok=True)
    for name in _SESSION_FILES:
        f = src_profile / name
        if f.exists():
            try:
                shutil.copy2(f, dst / name)
                print(f"  copied {name}")
            except Exception as exc:
                print(f"  skipped {name}: {exc}")
    for name in _SESSION_DIRS:
        d = src_profile / name
        if d.exists():
            dd = dst / name
            try:
                if dd.exists():
                    shutil.rmtree(dd)
                shutil.copytree(d, dd)
                print(f"  copied {name}/")
            except Exception as exc:
                print(f"  skipped {name}/: {exc}")
    # Local State sits one level above the profile dir, in the user-data root.
    # Deriving it from the chosen profile keeps this correct no matter which of
    # the several candidate user-data dirs that profile came from.
    ls = src_profile.parent / "Local State"
    if ls.exists():
        try:
            shutil.copy2(ls, BOT_PROFILE / "Local State")
            print("  copied Local State")
        except Exception as exc:
            print(f"  skipped Local State: {exc}")


def _has_reddit_session() -> bool:
    """Check if the bot profile already has a Reddit session cookie."""
    cookies_db = BOT_PROFILE / "Default" / "Network" / "Cookies"
    if not cookies_db.exists():
        cookies_db = BOT_PROFILE / "Default" / "Cookies"
    if not cookies_db.exists():
        return False
    try:
        import sqlite3
        conn = sqlite3.connect(str(cookies_db))
        rows = conn.execute(
            "SELECT name FROM cookies WHERE host_key LIKE '%reddit%' AND name IN ('reddit_session','token_v2','session_tracker')"
        ).fetchall()
        conn.close()
        return len(rows) > 0
    except Exception:
        return False


def _validate_with_browser_service() -> bool:
    """Authoritative check: start browser_service exactly as the bot does
    (harvest/sync into the runtime profile, launch it, probe an authenticated
    Reddit endpoint). Success here means the bot's own session check passes."""
    from services import browser_service

    try:
        if not browser_service.start(profile_path=str(BOT_PROFILE)):
            print("[setup] browser_service failed to start for validation.")
            return False
        # start() already ran the authenticated probe; session_valid() holds its verdict.
        return browser_service.session_valid()
    finally:
        try:
            browser_service.stop()
        except Exception:
            pass


def _launch_chrome_profile() -> subprocess.Popen | None:
    """Launch Chrome with the bot user-data-dir. Returns process on success."""
    chrome_exe = platform_support.find_chrome()
    if chrome_exe is None:
        print("[setup] Chrome not found. Install Google Chrome (or set CHROME_EXECUTABLE) and try again.")
        return None

    args = [
        chrome_exe,
        f"--user-data-dir={BOT_PROFILE}",
        "--no-first-run",
        "--no-default-browser-check",
    ]
    try:
        return subprocess.Popen(args)
    except Exception as exc:
        print(f"[setup] Failed to launch Chrome: {exc}")
        return None


def _open_for_login() -> bool:
    """Open the bot profile at Reddit login. Returns True if session found after."""
    print("\nOpening Chrome — log into Reddit, then come back here and press Enter.")

    if not platform_support.is_windows() and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        print("[setup] No DISPLAY/WAYLAND_DISPLAY: this step needs a graphical session.")
        print("[setup] Run it on a desktop machine (or over X forwarding) and copy")
        print("[setup] the resulting chrome_profile/ directory to this host.")
        return False

    try:
        with sync_playwright() as p:
            ctx = p.chromium.launch_persistent_context(
                user_data_dir=str(BOT_PROFILE),
                executable_path=platform_support.find_chrome(),
                headless=False,
                args=["--no-first-run", "--no-default-browser-check"],
            )
            page = ctx.pages[0] if ctx.pages else ctx.new_page()
            page.goto("https://www.reddit.com/login", timeout=20_000, wait_until="domcontentloaded")
            input("\nPress Enter once you're logged into Reddit... ")
            cookies = ctx.cookies("https://www.reddit.com")
            session = next(
                (c for c in cookies if c["name"] in ("reddit_session", "token_v2", "session_tracker", "loid")),
                None,
            )
            # Persistent context writes updated cookies/state to the profile on close.
            return session is not None
    except Exception as exc:
        print(f"\nFailed to open Chrome profile via Playwright: {exc}")
        print("Tip: Close all existing Chrome windows and run this setup again.")
        # Fallback path: open Chrome directly so user can still log in manually.
        proc = _launch_chrome_profile()
        if proc is None:
            return False
        try:
            time.sleep(1.0)
            input("\nPress Enter once you're logged into Reddit in Chrome... ")
            return _has_reddit_session()
        finally:
            try:
                proc.terminate()
            except Exception:
                pass


def main() -> None:
    profiles = _find_profiles()

    print()
    if profiles:
        print("Existing Chrome profiles:\n")
        for i, (label, _, _) in enumerate(profiles, 1):
            print(f"  [{i}] {label}")
        print(f"  [{len(profiles) + 1}] Skip — just open the bot profile and log in manually")
        print()

        while True:
            raw = input(f"Pick a profile to copy session from (or {len(profiles) + 1} to skip): ").strip()
            try:
                choice = int(raw)
            except ValueError:
                continue
            if 1 <= choice <= len(profiles):
                label, dir_name, src = profiles[choice - 1]
                print(f"\nCopying session from {label}")
                print("Close Chrome completely first, then press Enter.")
                input()
                _copy_profile(src)
                break
            if choice == len(profiles) + 1:
                break

    # Fast local pre-check decides whether the interactive login step is needed;
    # the authoritative verdict is always the authenticated probe below, which
    # runs the exact same code path the bot uses at startup.
    if _has_reddit_session():
        print("\nReddit session cookie detected in bot profile — validating with authenticated probe...")
        if _validate_with_browser_service():
            print("Setup complete: Reddit session verified via authenticated probe. Bot is ready.")
            return
        print("Cookie present but Reddit rejected the session (revoked/rotated). Opening login...")

    if not _open_for_login():
        print("\nNo session detected. Make sure you're fully logged in before pressing Enter.")
        sys.exit(1)

    print("\nValidating session with authenticated probe (launches the bot's runtime profile)...")
    if _validate_with_browser_service():
        print("Reddit session confirmed via authenticated probe. Bot is ready.")
    else:
        print("Session validation FAILED: Reddit did not recognize the saved session.")
        print("Re-run setup and make sure you complete the login before pressing Enter.")
        sys.exit(1)


if __name__ == "__main__":
    main()
