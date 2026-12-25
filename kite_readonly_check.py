"""
kite_readonly_check.py
----------------------
100% READ-ONLY Zerodha Kite Connect Personal API verification helper.
NEVER places, modifies, or cancels any order.

Usage:
  1. Generate login URL:
       .venv/bin/python kite_readonly_check.py --login-url
  2. Complete Zerodha 2FA in your browser, copy `request_token` from the redirect URL, then run:
       .venv/bin/python kite_readonly_check.py --request-token <TOKEN>
     (Saves daily KITE_ACCESS_TOKEN to local gitignored .env with chmod 600 and prints read-only margins/holdings/positions.)
  3. Re-check anytime today using saved KITE_ACCESS_TOKEN:
       .venv/bin/python kite_readonly_check.py
"""

import os
import sys
import hashlib
import argparse
import requests

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(ROOT_DIR, ".env")
KITE_BASE = "https://api.kite.trade"


def load_env() -> dict:
    env = dict(os.environ)
    if os.path.exists(ENV_PATH):
        with open(ENV_PATH, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if "=" in line and not line.startswith("#"):
                    k, v = line.split("=", 1)
                    env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def upsert_env(key: str, value: str):
    lines = []
    found = False
    if os.path.exists(ENV_PATH):
        with open(ENV_PATH, encoding="utf-8") as f:
            for line in f:
                if line.strip().startswith(f"{key}="):
                    lines.append(f"{key}={value}\n")
                    found = True
                else:
                    lines.append(line)
    if not found:
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        lines.append(f"{key}={value}\n")
    tmp = f"{ENV_PATH}.tmp.{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, "".join(lines).encode("utf-8"))
    finally:
        os.close(fd)
    os.replace(tmp, ENV_PATH)


def exchange_request_token(api_key: str, api_secret: str, request_token: str) -> str:
    checksum = hashlib.sha256(f"{api_key}{request_token}{api_secret}".encode("utf-8")).hexdigest()
    r = requests.post(
        f"{KITE_BASE}/session/token",
        headers={"X-Kite-Version": "3"},
        data={"api_key": api_key, "request_token": request_token, "checksum": checksum},
        timeout=12,
    )
    if r.status_code != 200:
        raise RuntimeError(f"Kite session exchange failed ({r.status_code}): {r.text[:200]}")
    data = r.json().get("data") or {}
    access_token = data.get("access_token", "")
    if not access_token:
        raise RuntimeError("Kite response missing access_token")
    upsert_env("KITE_ACCESS_TOKEN", access_token)
    print(f"Login OK | User: {data.get('user_name')} ({data.get('user_id')}) | Saved daily KITE_ACCESS_TOKEN to .env (chmod 600).")
    return access_token


def run_readonly_check(api_key: str, access_token: str):
    hdrs = {"X-Kite-Version": "3", "Authorization": f"token {api_key}:{access_token}"}

    # 1. Profile
    r_p = requests.get(f"{KITE_BASE}/user/profile", headers=hdrs, timeout=10)
    if r_p.status_code != 200:
        raise RuntimeError(f"Profile check failed ({r_p.status_code}): {r_p.text[:200]}")
    prof = r_p.json().get("data") or {}
    print(f"\n=== ZERODHA KITE READ-ONLY CHECK ({prof.get('user_id')} · {prof.get('user_name')}) ===")
    print(f"  Exchanges enabled : {', '.join(prof.get('exchanges') or [])}")
    print(f"  Products enabled  : {', '.join(prof.get('products') or [])}")

    # 2. Margins & 50:50 Collateral Breakdown
    r_m = requests.get(f"{KITE_BASE}/user/margins/equity", headers=hdrs, timeout=10)
    if r_m.status_code == 200:
        eq = r_m.json().get("data") or {}
        av = eq.get("available") or {}
        ut = eq.get("utilised") or {}
        cash = float(av.get("cash", 0.0) or 0.0)
        col = float(av.get("collateral", 0.0) or 0.0)
        net = float(eq.get("net", 0.0) or 0.0)
        used = float(ut.get("debits", 0.0) or 0.0)
        print(f"  Available Cash    : ₹{cash:,.2f}")
        print(f"  Pledged Collateral: ₹{col:,.2f}")
        print(f"  Net F&O Margin    : ₹{net:,.2f} (Utilised: ₹{used:,.2f})")

    # 3. Holdings (including pledged collateral_quantity)
    r_h = requests.get(f"{KITE_BASE}/portfolio/holdings", headers=hdrs, timeout=10)
    if r_h.status_code == 200:
        holds = r_h.json().get("data") or []
        pledged = [h for h in holds if int(h.get("collateral_quantity", 0) or 0) > 0]
        print(f"  Demat Holdings    : {len(holds)} scrip(s) ({len(pledged)} currently pledged)")

    # 4. Open Positions
    r_pos = requests.get(f"{KITE_BASE}/portfolio/positions", headers=hdrs, timeout=10)
    if r_pos.status_code == 200:
        net_pos = [p for p in (r_pos.json().get("data", {}).get("net") or []) if int(p.get("quantity", 0) or 0) != 0]
        print(f"  Open Positions    : {len(net_pos)} active position(s)")

    print("  Status            : 100% READ-ONLY VERIFIED (0 orders placed).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--login-url", action="store_true", help="Print Kite OAuth login URL")
    ap.add_argument("--request-token", default=None, help="Exchange one-time request_token for daily access_token")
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
    if args.request_token:
        access_token = exchange_request_token(api_key, api_secret, args.request_token.strip())

    if not access_token:
        print("No KITE_ACCESS_TOKEN found yet. First open this login URL in your browser:")
        print(f"  https://kite.zerodha.com/connect/login?v=3&api_key={api_key}")
        print("Then copy `request_token` from the redirected URL and run:")
        print("  .venv/bin/python kite_readonly_check.py --request-token <YOUR_REQUEST_TOKEN>")
        return

    run_readonly_check(api_key, access_token)


if __name__ == "__main__":
    main()
