"""
kite_morning_auth.py
--------------------
Daily Morning Zerodha Kite Connect v3 OAuth & Pre-Market Health Helper.
SEBI requires a fresh 2FA login every trading morning before 09:15 IST.

Usage:
  1. Print today's Kite OAuth login URL:
       .venv/bin/python kite_morning_auth.py --login-url
  2. Complete Zerodha 2FA in browser, copy `request_token` from redirect URL, and exchange:
       .venv/bin/python kite_morning_auth.py --request-token <TOKEN>
  3. Same as (2) AND securely sync ONLY KITE_ACCESS_TOKEN + KITE_TOKEN_DATE to GCP `algo-bot`:
       .venv/bin/python kite_morning_auth.py --request-token <TOKEN> --push-gcp
  4. Non-interactive pre-market verification (exits 0 if ready for live F&O, 1 otherwise):
       .venv/bin/python kite_morning_auth.py --verify
"""

import os
import sys
import hashlib
import argparse
import subprocess
from datetime import datetime, timezone, timedelta
import requests

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from kite_live_executor import KiteLiveClient

ENV_PATH = os.path.join(ROOT_DIR, ".env")
KITE_BASE = "https://api.kite.trade"
IST = timezone(timedelta(hours=5, minutes=30))
GCLOUD_BIN = os.environ.get("GCLOUD_BIN", "/Users/eliz.kotadia/google-cloud-sdk/bin/gcloud")
GCP_PROJECT = "project-e440cb0f-1919-4500-930"
GCP_ZONE = "us-central1-a"
GCP_VM = "algo-bot"


def today_ist() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d")


def load_env(path: str = ENV_PATH) -> dict:
    env = dict(os.environ)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if "=" in line and not line.startswith("#"):
                    k, v = line.split("=", 1)
                    env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def upsert_env_keys(updates: dict, path: str = ENV_PATH):
    """Atomically updates one or more keys in .env with strict 0o600 permissions."""
    lines = []
    remaining = dict(updates)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                replaced = False
                for k, v in list(remaining.items()):
                    if line.strip().startswith(f"{k}="):
                        lines.append(f"{k}={v}\n")
                        remaining.pop(k)
                        replaced = True
                        break
                if not replaced:
                    lines.append(line)
    if remaining:
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        for k, v in remaining.items():
            lines.append(f"{k}={v}\n")
    tmp = f"{path}.tmp.{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, "".join(lines).encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def exchange_request_token(api_key: str, api_secret: str, request_token: str, env_path: str = ENV_PATH) -> tuple:
    checksum = hashlib.sha256(f"{api_key}{request_token}{api_secret}".encode("utf-8")).hexdigest()
    r = requests.post(
        f"{KITE_BASE}/session/token",
        headers={"X-Kite-Version": "3"},
        data={"api_key": api_key, "request_token": request_token, "checksum": checksum},
        timeout=12,
    )
    if r.status_code != 200:
        raise RuntimeError(f"Kite session exchange failed (HTTP {r.status_code}): {r.text[:200]}")
    data = (r.json() or {}).get("data") or {}
    access_token = data.get("access_token", "")
    if not access_token:
        raise RuntimeError("Kite response missing access_token")
    tday = today_ist()
    upsert_env_keys({"KITE_ACCESS_TOKEN": access_token, "KITE_TOKEN_DATE": tday}, path=env_path)
    print(f"Morning OAuth OK | User: {data.get('user_name')} ({data.get('user_id')}) | Token date: {tday} (saved to .env chmod 600).")
    return access_token, tday


def build_gcp_sync_command() -> str:
    """
    Returns a base64-wrapped single-line remote python3 command that reads two lines from stdin
    (access_token, token_date) and atomically updates ~/quant-bot/.env with 0o600 permissions.
    Using base64 avoids all shell/SSH newline quoting issues.
    """
    import base64
    remote_script = (
        "import os, sys\n"
        "lines_in = sys.stdin.read().splitlines()\n"
        "if len(lines_in) < 2:\n"
        "    raise SystemExit('missing token/date on stdin')\n"
        "tok, dt = lines_in[0].strip(), lines_in[1].strip()\n"
        "p = os.path.expanduser('~/quant-bot/.env')\n"
        "os.makedirs(os.path.dirname(p), exist_ok=True)\n"
        "existing = open(p, encoding='utf-8').readlines() if os.path.exists(p) else []\n"
        "upd = {'KITE_ACCESS_TOKEN': tok, 'KITE_TOKEN_DATE': dt}\n"
        "out = []\n"
        "for ln in existing:\n"
        "    k = ln.split('=', 1)[0].strip() if '=' in ln else ''\n"
        "    if k in upd:\n"
        "        out.append(f'{k}={upd.pop(k)}\\n')\n"
        "    else:\n"
        "        out.append(ln)\n"
        "if out and not out[-1].endswith('\\n'):\n"
        "    out[-1] += '\\n'\n"
        "for k, v in upd.items():\n"
        "    out.append(f'{k}={v}\\n')\n"
        "tmp = f'{p}.tmp.{os.getpid()}'\n"
        "fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)\n"
        "try:\n"
        "    os.write(fd, ''.join(out).encode('utf-8'))\n"
        "    os.fsync(fd)\n"
        "finally:\n"
        "    os.close(fd)\n"
        "os.replace(tmp, p)\n"
        "print('GCP_TOKEN_SYNC_OK')\n"
    )
    b64 = base64.b64encode(remote_script.encode("utf-8")).decode("ascii")
    return f"python3 -c \"import base64; exec(base64.b64decode('{b64}').decode('utf-8'))\""


def push_token_to_gcp(access_token: str, token_date: str) -> bool:
    """
    Securely updates ONLY KITE_ACCESS_TOKEN and KITE_TOKEN_DATE in `algo-bot:~/quant-bot/.env`
    by streaming values over stdin (never visible in shell history, CLI args, or `ps`!).
    """
    cmd = [
        GCLOUD_BIN, "compute", "ssh", GCP_VM,
        "--tunnel-through-iap",
        f"--project={GCP_PROJECT}", f"--zone={GCP_ZONE}",
        "--command", build_gcp_sync_command(),
    ]
    res = subprocess.run(cmd, input=f"{access_token}\n{token_date}\n", text=True, capture_output=True, timeout=45)
    if res.returncode == 0 and "GCP_TOKEN_SYNC_OK" in res.stdout:
        print(f"Synced daily Kite token ({token_date}) securely to GCP VM `{GCP_VM}` (chmod 600).")
        return True
    print(f"GCP token sync failed: {res.stderr[:250]}", file=sys.stderr)
    return False


def verify_account(api_key: str, access_token: str, token_date: str) -> bool:
    tday = today_ist()
    kite = KiteLiveClient(api_key, access_token)
    chk = kite.verify_live_ready(token_date=token_date, today_str=tday)
    print(f"\n=== KITE MORNING PRE-FLIGHT ({tday}) ===")
    print(f"  Profile & Segments : {'PASS' if chk['ok'] else 'FAIL'} — {chk['reason']}")

    m = kite.get_equity_margins()
    if m["ok"]:
        print(f"  Available Cash     : ₹{m['available_cash']:,.2f}")
        print(f"  Pledged Collateral : ₹{m['collateral']:,.2f}")
        print(f"  Broker Net Margin  : ₹{m['net']:,.2f} (Utilised: ₹{m['utilised']:,.2f})")
        print(f"  SEBI 50:50 F&O Cap : ₹{m['effective_fo_margin']:,.2f} (85% trade cap: ₹{m['effective_fo_margin']*0.85:,.2f})")
    else:
        print("  Margins            : FAILED to read /user/margins/equity")

    pos = kite.get_positions()
    print(f"  Open F&O Positions : {pos['open_count']} ({pos['note']})")
    return bool(chk["ok"] and m["ok"] and pos["available"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--login-url", action="store_true", help="Print Kite OAuth login URL")
    ap.add_argument("--request-token", default=None, help="Exchange one-time request_token for daily access_token")
    ap.add_argument("--push-gcp", action="store_true", help="Securely push refreshed token to GCP algo-bot")
    ap.add_argument("--verify", action="store_true", help="Verify live readiness (exit 0 if ready, 1 otherwise)")
    args = ap.parse_args()

    env = load_env()
    api_key = env.get("KITE_API_KEY", "")
    api_secret = env.get("KITE_API_SECRET", "")
    if not api_key or not api_secret:
        print("Missing KITE_API_KEY or KITE_API_SECRET in .env", file=sys.stderr)
        sys.exit(1)

    if args.login_url:
        print(f"https://kite.zerodha.com/connect/login?v=3&api_key={api_key}")
        return

    access_token = env.get("KITE_ACCESS_TOKEN", "")
    token_date = env.get("KITE_TOKEN_DATE", "")
    if args.request_token:
        access_token, token_date = exchange_request_token(api_key, api_secret, args.request_token.strip())
        if args.push_gcp:
            if not push_token_to_gcp(access_token, token_date):
                sys.exit(1)

    if not access_token:
        print("No KITE_ACCESS_TOKEN found. Run --login-url first, then --request-token <TOKEN>.", file=sys.stderr)
        sys.exit(1)

    ok = verify_account(api_key, access_token, token_date)
    if args.verify and not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
