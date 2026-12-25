"""
ops_alerts.py
-------------
Lightweight, zero-dependency operational alerting for FORTRESS-SEBI.
Supports Telegram Bot API and/or WhatsApp via CallMeBot (100% free).
Silently no-ops when unconfigured; NEVER raises exceptions into the trading loop
and NEVER includes credentials/tokens in outbound payloads.

Optional .env keys:
  TELEGRAM_BOT_TOKEN=...
  TELEGRAM_CHAT_ID=...
  CALLMEBOT_PHONE=+91XXXXXXXXXX
  CALLMEBOT_APIKEY=...
"""

import re
import urllib.parse
import requests

SECRET_PATTERNS = [
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]+", re.IGNORECASE),
    re.compile(r"token\s+[A-Za-z0-9:._\-]+", re.IGNORECASE),
    re.compile(r"gh[pousr]_[A-Za-z0-9_]+"),
    re.compile(r"eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+"),
]


def sanitize_alert_text(text: str, max_len: int = 900) -> str:
    s = str(text or "").strip()
    for pat in SECRET_PATTERNS:
        s = pat.sub("[REDACTED]", s)
    if len(s) > max_len:
        s = s[: max_len - 3] + "..."
    return s


class OpsNotifier:
    def __init__(self, env: dict = None, *, timeout: int = 6):
        env = env or {}
        self.tg_token = (env.get("TELEGRAM_BOT_TOKEN") or "").strip()
        self.tg_chat = (env.get("TELEGRAM_CHAT_ID") or "").strip()
        self.wa_phone = (env.get("CALLMEBOT_PHONE") or "").strip()
        self.wa_key = (env.get("CALLMEBOT_APIKEY") or "").strip()
        self.timeout = int(timeout)
        self.sent_count = 0

    @property
    def enabled(self) -> bool:
        return bool((self.tg_token and self.tg_chat) or (self.wa_phone and self.wa_key))

    def send(self, level: str, title: str, body: str = "") -> bool:
        """
        Sends an operational alert (`INFO`, `TRADE`, `WARN`, `CRITICAL`).
        Never raises; returns True if at least one configured channel succeeded.
        """
        if not self.enabled:
            return False
        lvl = str(level or "INFO").upper()
        msg = sanitize_alert_text(f"[FORTRESS {lvl}] {title}" + (f"\n{body}" if body else ""))
        ok = False

        if self.tg_token and self.tg_chat:
            try:
                r = requests.post(
                    f"https://api.telegram.org/bot{self.tg_token}/sendMessage",
                    json={"chat_id": self.tg_chat, "text": msg, "disable_web_page_preview": True},
                    timeout=self.timeout,
                )
                if r.status_code == 200:
                    ok = True
            except Exception:
                pass

        if self.wa_phone and self.wa_key:
            try:
                qs = urllib.parse.urlencode({"phone": self.wa_phone, "text": msg, "apikey": self.wa_key})
                r = requests.get(f"https://api.callmebot.com/whatsapp.php?{qs}", timeout=self.timeout)
                if r.status_code == 200:
                    ok = True
            except Exception:
                pass

        if ok:
            self.sent_count += 1
        return ok
