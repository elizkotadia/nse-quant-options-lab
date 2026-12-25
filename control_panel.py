"""
control_panel.py
----------------
Stage B.5 private web control panel for FORTRESS-SEBI (Python stdlib + requests only).

Binds to loopback ONLY (127.0.0.1:8080). Private HTTPS access from phone / Mac:
    tailscale serve --bg 8080

This process NEVER places broker orders and NEVER writes live_daemon_state.json.
Trading actions are queued into control_command.json and executed by the daemon
(single writer). Kite login writes only KITE_ACCESS_TOKEN / KITE_TOKEN_DATE to .env.

Optional .env / environment keys:
  CONTROL_PANEL_PIN=...              required for flatten / start / stop / restart when set
  CONTROL_PANEL_ALLOWED_HOSTS=a,b    extra allowed Host names (loopback and *.ts.net built in)
  FORTRESS_SYSTEMD_SCOPE=user|system (default: user)
"""

import argparse
import contextlib
import glob
import hmac
import io
import ipaddress
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlencode, urlsplit

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

import kite_morning_auth
from kite_live_executor import KiteLiveClient
from ops_alerts import sanitize_alert_text

ENV_PATH = os.path.join(ROOT_DIR, ".env")
STATE_FILE = os.path.join(ROOT_DIR, "live_daemon_state.json")
PF_BACKUP_FILE = os.path.join(ROOT_DIR, "local_pf_backup.json")
PAPER_STATE_FILE = os.path.join(ROOT_DIR, "docs", "paper_state.json")
LOCK_FILE = os.path.join(ROOT_DIR, "live_daemon.lock")
DAEMON_LOG_FILE = os.path.join(ROOT_DIR, "live_daemon.log")
COMMAND_FILE = os.path.join(ROOT_DIR, "control_command.json")
AUDIT_DIR = os.path.join(ROOT_DIR, "audits")
AUDIT_SCRIPT = os.path.join(ROOT_DIR, "daily_live_readiness_audit.py")

LIVE_UNIT = "fortress-live.service"
SERVICE_ACTIONS = ("start", "stop", "restart")
COMMAND_ACTIONS = ("pause", "resume", "emergency_flatten", "sync_now")
COMMAND_TTL_SECS = 300  # must match the daemon: older queued commands are discarded, never executed
MAX_BODY_BYTES = 8192
KITE_CACHE_SECS = 30
LOG_LINES = 60

_command_lock = threading.Lock()
_auth_lock = threading.Lock()
_audit_lock = threading.Lock()
_kite_lock = threading.Lock()
_kite_cache = {"key": None, "ts": 0.0, "data": None}
_log_cache = {"ts": 0.0, "data": None}
_last_audit_run = {"state": "idle", "exit_code": None, "finished_at": None}


# ------------------------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------------------------
def load_env() -> dict:
    return kite_morning_auth.load_env(ENV_PATH)


def today_ist() -> str:
    return kite_morning_auth.today_ist()


def now_ist_str() -> str:
    return datetime.now(kite_morning_auth.IST).strftime("%Y-%m-%d %H:%M:%S IST")


def atomic_write_json(path: str, data: dict):
    """Same contract as the daemon's atomic_write_json (kept local so the panel never loads pandas/numpy)."""
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dir_fd = os.open(os.path.dirname(os.path.abspath(path)) or ".", os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def read_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def secret_values(env: dict) -> list:
    """Values that must never leave the process (the Kite api_key is public inside the login URL)."""
    marks = ("SECRET", "TOKEN", "PIN", "APIKEY", "API_KEY", "PASSWORD", "PRIVATE", "PHONE", "CHAT_ID")
    vals = [
        str(v) for k, v in env.items()
        if any(m in k.upper() for m in marks)
        and k != "KITE_TOKEN_DATE" and len(str(v)) >= (4 if k == "CONTROL_PANEL_PIN" else 8)
    ]
    return sorted(vals, key=len, reverse=True)


def redact(text, env: dict, max_len: int = 500) -> str:
    s = str(text or "")
    for v in secret_values(env):
        s = s.replace(v, "[REDACTED]")
    s = re.sub(r"((?:request|access|refresh)_token|api_secret|checksum|apikey)([=:]\s*)[^\s&\"',]+", r"\1\2[REDACTED]", s, flags=re.I)
    s = re.sub(r"(api\.telegram\.org/bot)[^/\s]+", r"\1[REDACTED]", s)
    s = re.sub(r"(LIVE KITE VERIFIED \()[A-Z0-9]+", r"\1[USER]", s)
    s = re.sub(r"(User: ).*?(\s\|)", r"\1[USER]\2", s)
    s = re.sub(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*", "[REDACTED]", s)
    return sanitize_alert_text(s, max_len=max_len)


def login_url(env: dict) -> str:
    api_key = (env.get("KITE_API_KEY") or "").strip()
    return "https://kite.zerodha.com/connect/login?" + urlencode({"v": 3, "api_key": api_key}) if api_key else ""


def extract_request_token(text: str) -> str:
    """Accepts a raw request_token or the full Zerodha redirect URL. Returns '' if neither."""
    s = str(text or "").strip()
    if "request_token=" in s:
        query = urlsplit(s).query or s.split("?", 1)[-1]
        s = (parse_qs(query).get("request_token") or [""])[0].strip()
    return s if re.fullmatch(r"[A-Za-z0-9]{8,128}", s) else ""


# ------------------------------------------------------------------------------
# Status collectors (all read-only)
# ------------------------------------------------------------------------------
def systemd_scope(env: dict) -> list:
    return [] if (env.get("FORTRESS_SYSTEMD_SCOPE") or "user").strip().lower() == "system" else ["--user"]


def daemon_status(env: dict) -> dict:
    """
    Never flock()s live_daemon.lock: a probe lock could make a starting daemon think
    another instance is running and exit. Uses systemctl, then the PID in the lock file.
    """
    if shutil.which("systemctl"):
        try:
            r = subprocess.run(["systemctl", *systemd_scope(env), "is-active", LIVE_UNIT],
                               capture_output=True, text=True, timeout=5)
            if r.stdout.strip() in ("active", "activating", "reloading"):
                return {"running": True, "status": "running", "via": "systemctl"}
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        with open(LOCK_FILE, encoding="utf-8") as f:
            pid = int(f.read().strip())
        os.kill(pid, 0)
        cmdline_path = f"/proc/{pid}/cmdline"
        if os.path.exists(cmdline_path):
            with open(cmdline_path, "rb") as f:
                if b"gcp_fortress_live_daemon" not in f.read():
                    raise ValueError("stale pid")
        return {"running": True, "status": "running", "via": "live_daemon.lock"}
    except (OSError, ValueError):
        return {"running": False, "status": "stopped", "via": "live_daemon.lock"}


def kite_health(env: dict) -> dict:
    api_key = (env.get("KITE_API_KEY") or "").strip()
    token = (env.get("KITE_ACCESS_TOKEN") or "").strip()
    token_date = (env.get("KITE_TOKEN_DATE") or "").strip()
    out = {
        "configured": bool(api_key and (env.get("KITE_API_SECRET") or "").strip()),
        "token_date": token_date,
        "token_today": bool(token) and token_date == today_ist(),
        "verified": False, "detail": "", "margins": None,
    }
    if not out["token_today"]:
        out["detail"] = "Morning login required (no Kite token for today)."
        return out
    with _kite_lock:
        key = (api_key, token, token_date)
        if _kite_cache["key"] == key and time.time() - _kite_cache["ts"] < KITE_CACHE_SECS:
            return _kite_cache["data"]
        try:
            kite = KiteLiveClient(api_key, token, log_fn=lambda msg: None)
            chk = kite.verify_live_ready(token_date=token_date, today_str=today_ist())
            out["verified"] = bool(chk["ok"])
            out["detail"] = "Profile verified: NFO, BFO, NRML enabled." if chk["ok"] else redact(chk["reason"], env)
            m = kite.get_equity_margins()
            if m["ok"]:
                out["margins"] = {k: m[k] for k in ("available_cash", "collateral", "net", "utilised", "effective_fo_margin")}
        except Exception as e:
            out["detail"] = f"Kite check failed ({type(e).__name__})."
        _kite_cache.update(key=key, ts=time.time(), data=out)
        return out


def state_summary() -> dict:
    d = read_json(STATE_FILE)
    if not d:
        return {"available": False}
    leg_keys = ("ticker", "side", "qty", "entry_px", "last_px", "sl_px", "tp_px", "exit_hhmm", "sleeve", "force_exit_now")
    recon = d.get("broker_reconcile") or {}
    return {
        "available": True,
        "date": d.get("date"),
        "stale": d.get("date") != today_ist(),
        "execution_mode": d.get("execution_mode", "PAPER"),
        "halted": bool(d.get("halted")),
        "finalized": bool(d.get("finalized")),
        "holiday_check": d.get("holiday_check"),
        "event_guard": d.get("event_guard"),
        "margin_used": d.get("margin_used", 0.0),
        "peak_margin_used": d.get("peak_margin_used", 0.0),
        "open_legs": [{k: leg.get(k) for k in leg_keys} for leg in d.get("open_legs") or []],
        "otr_stats": d.get("otr_stats"),
        "broker_reconcile": {k: recon.get(k) for k in ("ok", "available", "note", "open_count", "broker_open_count")},
        "last_control_result": d.get("last_control_result"),
    }


def portfolio_summaries() -> dict:
    local = read_json(PF_BACKUP_FILE)
    published = read_json(PAPER_STATE_FILE).get("portfolios") or {}
    out = {}
    for plan in ("plan_opt4_1m", "plan_swing"):
        pf = local.get(plan) or published.get(plan) or {}
        if not pf:
            out[plan] = None
            continue
        history = pf.get("equity_history") or [{}]
        out[plan] = {
            "equity": history[-1].get("equity", pf.get("cash")),
            "equity_date": history[-1].get("date"),
            "cash": pf.get("cash"),
            "realized_pnl": pf.get("realized_pnl"),
            "total_charges": pf.get("total_charges"),
        }
        if plan == "plan_swing":
            out[plan]["open_swings"] = [
                {
                    "tag": sw.get("tag"), "symbol": sw.get("symbol"), "expiry": sw.get("expiry"),
                    "margin_used": sw.get("margin_used"),
                    "legs": [{k: leg.get(k) for k in ("ticker", "side", "qty", "entry_px", "last_px")} for leg in sw.get("legs") or []],
                }
                for sw in pf.get("open_swings") or []
            ]
    return out


def latest_audit() -> dict:
    files = sorted(glob.glob(os.path.join(AUDIT_DIR, "audit_*.json")))
    if files:
        return read_json(files[-1]) or None
    pf = (read_json(PAPER_STATE_FILE).get("portfolios") or {}).get("plan_opt4_1m") or {}
    return pf.get("daily_audit")


def daemon_logs(env: dict) -> list:
    if _log_cache["data"] is not None and time.time() - _log_cache["ts"] < 5:
        return _log_cache["data"]
    lines = []
    if os.path.exists(DAEMON_LOG_FILE):
        try:
            with open(DAEMON_LOG_FILE, encoding="utf-8", errors="replace") as f:
                lines = [redact(x, env) for x in f.read().splitlines()[-LOG_LINES:]]
        except OSError:
            lines = []
    if not lines and shutil.which("journalctl"):
        try:
            r = subprocess.run(["journalctl", *systemd_scope(env), "-u", LIVE_UNIT, "-n", str(LOG_LINES), "--no-pager", "-o", "cat"],
                               capture_output=True, text=True, errors="replace", timeout=8)
            lines = [redact(x, env) for x in r.stdout.splitlines()[-LOG_LINES:]]
        except (OSError, subprocess.SubprocessError) as e:
            lines = [f"Could not read logs ({type(e).__name__})."]
    if not lines:
        lines = ["No daemon log lines found yet."]
    _log_cache.update(ts=time.time(), data=lines)
    return lines


def pending_command() -> dict:
    cmd = read_json(COMMAND_FILE)
    if not cmd or time.time() - float(cmd.get("requested_ts", 0) or 0) > COMMAND_TTL_SECS:
        return None
    return cmd


def build_status() -> dict:
    env = load_env()
    state = state_summary()
    return {
        "server_time": now_ist_str(),
        "execution_mode": state.get("execution_mode", "PAPER"),
        "daemon": daemon_status(env),
        "kite": kite_health(env),
        "state": state,
        "portfolios": portfolio_summaries(),
        "audit": latest_audit(),
        "audit_run": dict(_last_audit_run),
        "pending_command": pending_command(),
        "logs": daemon_logs(env),
        "login_url": login_url(env),
        "pin_required": bool(env.get("CONTROL_PANEL_PIN")),
    }


# ------------------------------------------------------------------------------
# Actions
# ------------------------------------------------------------------------------
def queue_command(action: str) -> tuple:
    with _command_lock:
        pending = pending_command()
        # Never let a later click silently overwrite a queued command; flatten overrides everything.
        if pending and action != "emergency_flatten":
            return 409, {"ok": False, "error": f"'{pending.get('action')}' is still waiting for the daemon."}
        cmd = {"id": uuid.uuid4().hex, "action": action, "requested_at": now_ist_str(), "requested_ts": time.time()}
        atomic_write_json(COMMAND_FILE, cmd)
    running = daemon_status(load_env())["running"]
    msg = f"Queued {action}." if running else (
        f"Queued {action}, but the daemon looks STOPPED. It expires in {COMMAND_TTL_SECS // 60} minutes. "
        "Manage any open positions directly in Zerodha.")
    return 202, {"ok": True, "id": cmd["id"], "daemon_running": running, "message": msg}


def kite_authenticate(raw: str) -> tuple:
    env = load_env()
    api_key = (env.get("KITE_API_KEY") or "").strip()
    api_secret = (env.get("KITE_API_SECRET") or "").strip()
    token = extract_request_token(raw)
    if not api_key or not api_secret:
        return 400, {"ok": False, "error": "Kite API credentials are not configured on this machine."}
    if not token:
        return 400, {"ok": False, "error": "No valid request_token found. Paste the token or the full redirect URL."}
    with _auth_lock:
        try:
            # The helper prints the account name/id: keep that out of the panel's journal.
            with contextlib.redirect_stdout(io.StringIO()):
                access_token, token_date = kite_morning_auth.exchange_request_token(api_key, api_secret, token, env_path=ENV_PATH)
            _kite_cache.update(key=None, data=None)
            health = kite_health(load_env())
        except Exception as e:
            safe_env = dict(env, REQUEST_TOKEN=token)
            return 502, {"ok": False, "error": redact(e, safe_env, max_len=250)}
    ready = bool(health["verified"] and health["margins"])
    note = "Restart the daemon if it is already running so it picks up the new token."
    return 200, {
        "ok": ready, "token_saved": True, "token_date": token_date,
        "verified": health["verified"], "detail": health["detail"], "margins": health["margins"],
        "note": note,
        "error": None if ready else f"Token saved, but verification failed: {health['detail'] or 'margins unavailable'}",
    }


def service_action(action: str) -> tuple:
    if action not in SERVICE_ACTIONS:
        return 404, {"ok": False, "error": "Unknown service action."}
    env = load_env()
    if not shutil.which("systemctl"):
        return 200, {"ok": False, "error": "systemctl is not available on this machine (macOS / non-systemd). Nothing was changed."}
    scope = systemd_scope(env)
    cmd = ["systemctl", *scope, action, LIVE_UNIT]
    if not scope and (env.get("FORTRESS_SYSTEMD_SUDO") or "").strip().lower() == "true" and shutil.which("sudo"):
        cmd = ["sudo", "-n", *cmd]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    except (OSError, subprocess.SubprocessError) as e:
        return 502, {"ok": False, "error": f"systemctl {action} failed ({type(e).__name__})."}
    if r.returncode != 0:
        return 502, {"ok": False, "error": redact(r.stderr, env, max_len=250) or f"systemctl exit {r.returncode}"}
    return 200, {"ok": True, "message": f"{action} sent to {LIVE_UNIT}."}


def run_audit() -> tuple:
    if not _audit_lock.acquire(blocking=False):
        return 409, {"ok": False, "error": "An audit is already running."}
    try:
        proc = subprocess.Popen([sys.executable, AUDIT_SCRIPT], cwd=ROOT_DIR, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as e:
        _audit_lock.release()
        return 500, {"ok": False, "error": f"Could not start audit ({type(e).__name__})."}
    _last_audit_run.update(state="running", exit_code=None, finished_at=None)

    def reap():
        try:
            try:
                code = proc.wait(timeout=300)
            except subprocess.TimeoutExpired:
                proc.kill()
                code = proc.wait()
            _last_audit_run.update(state="done", exit_code=code, finished_at=now_ist_str())
        finally:
            _audit_lock.release()

    threading.Thread(target=reap, daemon=True).start()
    return 202, {"ok": True, "message": "Audit started."}


# ------------------------------------------------------------------------------
# UI
# ------------------------------------------------------------------------------
PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="csrf-token" content="__CSRF__">
<title>FORTRESS Control</title>
<style>
:root{--bg:#FBFBFA;--surface:#FFF;--subtle:#F5F4F1;--border:#EAEAE6;--strong:#D6D5D0;--text:#191918;--secondary:#5C5B57;--muted:#8A8984;
--pos-bg:#EDF3EC;--pos:#2E6132;--neg-bg:#FDEBEC;--neg:#9F2F2D;--warn-bg:#FBF3DB;--warn:#8A5A00;
--serif:"Newsreader",Georgia,"Times New Roman",serif;--sans:-apple-system,BlinkMacSystemFont,"Helvetica Neue",Roboto,sans-serif;--mono:"SF Mono",ui-monospace,Menlo,Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 var(--sans);-webkit-text-size-adjust:100%}
main{max-width:980px;margin:0 auto;padding:16px 14px 48px;display:grid;gap:12px;grid-template-columns:minmax(0,1fr)}
@media(min-width:760px){main{grid-template-columns:repeat(2,minmax(0,1fr))}.wide{grid-column:1/-1}}
h1{font:600 24px var(--serif);margin:0}h2{font:600 17px var(--serif);margin:0 0 8px}
header{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
section{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:14px;min-width:0}
.pill{display:inline-block;padding:2px 9px;border-radius:99px;font-size:12px;background:var(--subtle);margin-left:4px}
.ok{background:var(--pos-bg);color:var(--pos)}.bad{background:var(--neg-bg);color:var(--neg)}.warn{background:var(--warn-bg);color:var(--warn)}
.row{display:flex;justify-content:space-between;gap:12px;padding:5px 0;border-bottom:1px solid var(--border)}
.row:last-child{border-bottom:0}.row span:first-child{color:var(--secondary)}.row span:last-child{text-align:right;overflow-wrap:anywhere}
.btns{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}
button,.button{font:inherit;min-height:42px;padding:8px 14px;border:1px solid var(--strong);border-radius:6px;background:var(--surface);color:var(--text);cursor:pointer;text-decoration:none;display:inline-block}
button.danger{border-color:var(--neg);color:var(--neg)}
input{font:16px var(--sans);width:100%;min-height:42px;padding:8px 10px;border:1px solid var(--strong);border-radius:6px;background:var(--surface)}
pre{margin:0;max-height:340px;overflow:auto;background:var(--subtle);border-radius:6px;padding:10px;font:11.5px/1.5 var(--mono);white-space:pre-wrap;overflow-wrap:anywhere}
.muted{color:var(--muted);font-size:12px}
#msg{display:none;padding:10px 14px;border-radius:8px}
</style>
</head>
<body>
<main>
<header class="wide"><h1>FORTRESS Control</h1><div><span id="mode" class="pill">...</span><span id="run" class="pill">...</span><span id="halt" class="pill">...</span></div></header>
<div id="msg" class="wide" role="status"></div>
<section class="wide" id="pinbox" hidden><h2>Control PIN</h2><input id="pin" type="password" autocomplete="off" placeholder="Required for flatten, start, stop, restart"></section>
<section><h2>Kite morning login</h2><div id="kite"></div>
<div class="btns"><a id="login" class="button" rel="noreferrer">Log in to Zerodha</a></div>
<p class="muted">If the redirect does not return here, paste the redirect URL or request_token.</p>
<input id="token" autocomplete="off" autocapitalize="off" spellcheck="false" placeholder="Redirect URL or request_token">
<div class="btns"><button id="auth">Submit token</button></div></section>
<section><h2>Controls</h2>
<div class="btns"><button data-cmd="pause">Pause entries</button><button data-cmd="resume">Resume</button><button data-cmd="sync_now">Sync dashboard</button><button id="audit">Run audit</button></div>
<div class="btns"><button data-svc="start">Start daemon</button><button data-svc="restart">Restart daemon</button><button data-svc="stop">Stop daemon</button></div>
<div class="btns"><button class="danger" id="flatten">Emergency flatten</button></div>
<p class="muted" id="pending"></p></section>
<section><h2>Daemon state</h2><div id="state"></div></section>
<section><h2>Sleeves</h2><div id="sleeves"></div></section>
<section class="wide"><h2>Open positions</h2><div id="legs"></div></section>
<section class="wide"><h2>Daily audit</h2><div id="auditbox"></div></section>
<section class="wide"><h2>Daemon log</h2><pre id="logs"></pre></section>
<div class="muted wide" id="stamp"></div>
</main>
<script>
"use strict";
const $=id=>document.getElementById(id);
const csrf=document.querySelector('meta[name="csrf-token"]').content;
const money=v=>v==null?"-":"Rs "+Number(v).toLocaleString("en-IN",{maximumFractionDigits:0});
function el(tag,text,cls){const n=document.createElement(tag);if(text!=null)n.textContent=text;if(cls)n.className=cls;return n}
function rows(box,list){box.replaceChildren(...list.map(([k,v,cls])=>{const r=el("div",null,"row");const s=el("span");s.append(el("span",v==null?"-":v,cls?"pill "+cls:""));r.append(el("span",k),s);return r}))}
function pill(id,text,cls){$(id).textContent=text;$(id).className="pill "+(cls||"")}
function say(text,cls){const m=$("msg");m.textContent=text;m.className="wide "+cls;m.style.display="block"}
async function post(url,body){
  try{
    const r=await fetch(url,{method:"POST",credentials:"same-origin",headers:{"Content-Type":"application/json","X-CSRF-Token":csrf},body:JSON.stringify(Object.assign({pin:$("pin").value},body||{}))});
    const j=await r.json();
    say(j.ok?(j.message||[j.detail,j.note].filter(Boolean).join(" ")||"Done."):(j.error||"Request failed ("+r.status+")"),j.ok?"ok":"bad");
  }catch(e){say("Request failed. Reload the page if the panel restarted.","bad")}
  refresh();
}
function render(d){
  const s=d.state,k=d.kite;
  pill("mode",d.execution_mode,d.execution_mode==="LIVE"?"bad":"");
  pill("run",d.daemon.status,d.daemon.running?"ok":"warn");
  pill("halt",!s.available?"no state":s.halted?"halted":"entries allowed",s.halted?"bad":s.available&&!s.stale?"ok":"warn");
  $("pinbox").hidden=!d.pin_required;
  if(d.login_url)$("login").href=d.login_url;
  const m=k.margins||{};
  rows($("kite"),[["Token today",k.token_today?"yes":"no",k.token_today?"ok":"warn"],["Verified",k.verified?"yes":"no",k.verified?"ok":"warn"],["Detail",k.detail],["Cash",money(m.available_cash)],["Collateral",money(m.collateral)],["50:50 F&O cap",money(m.effective_fo_margin)]]);
  const g=s.event_guard||{},h=s.holiday_check||{},o=s.otr_stats||{},b=s.broker_reconcile||{},c=s.last_control_result||{};
  rows($("state"),s.available?[["State date",s.date+(s.stale?" (stale)":"")],["Holiday check",h.reason],["Event guard",g.mode],["Margin used",money(s.margin_used)],["Peak margin",money(s.peak_margin_used)],["Orders sent / rejected",(o.orders_sent||0)+" / "+(o.order_rejections||0)],["Auth errors",o.auth_errors||0],["Broker reconcile",b.note],["Last command",c.action?c.action+": "+c.detail:null]]:[["State","No daemon state file yet"]]);
  const p=d.portfolios,list=[];
  for(const [key,name] of [["plan_opt4_1m","Intraday"],["plan_swing","Swing"]]){const x=p[key];if(!x){list.push([name,"no data"]);continue}
    list.push([name+" equity",money(x.equity)],[name+" cash",money(x.cash)],[name+" realized P&L",money(x.realized_pnl)],[name+" charges",money(x.total_charges)])}
  rows($("sleeves"),list);
  const legs=(s.open_legs||[]).map(l=>["Intraday",l]);
  for(const w of (p.plan_swing&&p.plan_swing.open_swings)||[])for(const l of w.legs)legs.push([w.tag,l]);
  rows($("legs"),legs.length?legs.map(([t,l])=>[t+" | "+l.side+" "+l.qty+" "+l.ticker,"entry "+l.entry_px+" / last "+(l.last_px==null?"-":l.last_px)]):[["Positions","none"]]);
  const a=d.audit,run=d.audit_run;
  const al=a?[["Result",a.overall+" ("+a.passed+"/"+a.total+") at "+a.ran_at_ist,a.overall==="PASS"?"ok":a.overall==="FAIL"?"bad":"warn"],...a.checks.map(x=>[x.name,x.status+": "+x.detail])]:[["Result","No audit yet"]];
  if(run.state==="running")al.unshift(["Run","in progress","warn"]);
  rows($("auditbox"),al);
  const pre=$("logs"),end=pre.scrollTop+pre.clientHeight>=pre.scrollHeight-20;
  pre.textContent=d.logs.join("\\n");if(end)pre.scrollTop=pre.scrollHeight;
  $("pending").textContent=d.pending_command?"Waiting for daemon: "+d.pending_command.action:"";
  $("stamp").textContent="Updated "+d.server_time;
}
let busy=false;
async function refresh(){
  if(busy)return;busy=true;
  try{const r=await fetch("/api/status",{credentials:"same-origin",cache:"no-store"});if(!r.ok)throw 0;render(await r.json())}
  catch(e){$("stamp").textContent="Panel unreachable. Values above may be out of date.";pill("run","unknown","bad")}
  finally{busy=false}
}
document.querySelectorAll("[data-cmd]").forEach(b=>b.onclick=()=>{if(b.dataset.cmd==="resume"&&!confirm("Resume new entries?"))return;post("/api/command",{action:b.dataset.cmd})});
document.querySelectorAll("[data-svc]").forEach(b=>b.onclick=()=>{const a=b.dataset.svc;if(confirm(a+" the trading daemon? While it is stopped, open positions are not being monitored."))post("/api/service/"+a)});
$("flatten").onclick=()=>{const t=prompt("Exit ALL open intraday and swing positions and halt entries. Type FLATTEN to confirm.");if(t!==null)post("/api/command",{action:"emergency_flatten",confirm:t})};
$("audit").onclick=()=>post("/api/audit/run");
$("auth").onclick=()=>{const v=$("token").value;$("token").value="";post("/api/kite/auth",{request_token:v})};
const q=new URLSearchParams(location.search);
if(q.get("auth")){say(q.get("auth")==="ok"?"Kite login verified. Restart the daemon if it is already running.":"Kite login failed: "+(q.get("msg")||"unknown error"),q.get("auth")==="ok"?"ok":"bad");history.replaceState(null,"","/")}
refresh();setInterval(refresh,5000);
</script>
</body>
</html>
"""


# ------------------------------------------------------------------------------
# HTTP layer
# ------------------------------------------------------------------------------
class PanelHandler(BaseHTTPRequestHandler):
    server_version = "FortressPanel"
    sys_version = ""
    timeout = 30

    def log_message(self, fmt, *args):
        line = re.sub(r"\?\S*", "?[query]", fmt % args)  # never log request_token query strings
        sys.stderr.write(f"[PANEL] {self.address_string()} {line}\n")

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        super().end_headers()

    def _send(self, code: int, body: bytes, ctype: str, extra: dict = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, data: dict):
        self._send(code, json.dumps(data, default=str).encode("utf-8"), "application/json; charset=utf-8")

    @staticmethod
    def _host_allowed(netloc: str) -> bool:
        try:
            host = (urlsplit(f"//{netloc}").hostname or "").lower().rstrip(".")
        except ValueError:
            return False
        extra = {h.strip().lower() for h in (load_env().get("CONTROL_PANEL_ALLOWED_HOSTS") or "").split(",") if h.strip()}
        return host in ({"127.0.0.1", "localhost", "::1"} | extra) or host.endswith(".ts.net")

    def _origin_ok(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return False
        netloc = urlsplit(origin).netloc.lower()
        same = {(self.headers.get(h) or "").lower() for h in ("Host", "X-Forwarded-Host")}
        return bool(netloc) and netloc in same and self._host_allowed(netloc)

    def _csrf_ok(self) -> bool:
        expected = self.server.csrf_token.encode()
        header = (self.headers.get("X-CSRF-Token") or "").encode("utf-8", "replace")
        try:
            jar = SimpleCookie(self.headers.get("Cookie") or "")
            cookie = jar["csrf"].value.encode("utf-8", "replace") if "csrf" in jar else b""
        except Exception:
            cookie = b""
        return hmac.compare_digest(header, expected) and hmac.compare_digest(cookie, expected)

    def _pin_ok(self, body: dict) -> bool:
        pin = (load_env().get("CONTROL_PANEL_PIN") or "").strip()
        if not pin:
            return True
        return hmac.compare_digest(str(body.get("pin") or "").encode(), pin.encode())

    def do_GET(self):
        if not self._host_allowed(self.headers.get("Host") or ""):
            return self._json(403, {"ok": False, "error": "Host not allowed."})
        url = urlsplit(self.path)
        try:
            if url.path == "/":
                secure = "; Secure" if self.headers.get("X-Forwarded-Proto") == "https" else ""
                cookie = f"csrf={self.server.csrf_token}; Path=/; HttpOnly; SameSite=Strict{secure}"
                page = PAGE.replace("__CSRF__", self.server.csrf_token)
                return self._send(200, page.encode("utf-8"), "text/html; charset=utf-8", {"Set-Cookie": cookie})
            if url.path == "/api/status":
                return self._json(200, build_status())
            if url.path == "/kite/callback":
                token = (parse_qs(url.query).get("request_token") or [""])[0]
                _, res = kite_authenticate(token)
                target = "/?auth=ok" if res["ok"] else "/?" + urlencode({"auth": "error", "msg": res["error"]})
                return self._send(303, b"", "text/plain", {"Location": target})
            return self._json(404, {"ok": False, "error": "Not found."})
        except Exception as e:
            sys.stderr.write(f"[PANEL] GET {url.path} failed: {type(e).__name__}\n")
            return self._json(500, {"ok": False, "error": "Internal error."})

    def do_POST(self):
        path = urlsplit(self.path).path
        if not (self._host_allowed(self.headers.get("Host") or "") and self._origin_ok()):
            return self._json(403, {"ok": False, "error": "Origin or Host not allowed."})
        if not self._csrf_ok():
            return self._json(403, {"ok": False, "error": "CSRF check failed. Reload the page."})
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 <= length <= MAX_BODY_BYTES:
                return self._json(413, {"ok": False, "error": "Request too large."})
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return self._json(400, {"ok": False, "error": "Invalid JSON body."})
        try:
            if path == "/api/kite/auth":
                return self._json(*kite_authenticate(body.get("request_token") or body.get("redirect_url") or ""))
            if path == "/api/command":
                action = body.get("action")
                if action not in COMMAND_ACTIONS:
                    return self._json(400, {"ok": False, "error": "Unknown command."})
                if action == "emergency_flatten":
                    if body.get("confirm") != "FLATTEN":
                        return self._json(400, {"ok": False, "error": "Type FLATTEN to confirm."})
                    if not self._pin_ok(body):
                        return self._json(403, {"ok": False, "error": "Wrong or missing PIN."})
                return self._json(*queue_command(action))
            if path.startswith("/api/service/"):
                action = path[len("/api/service/"):]
                if action not in SERVICE_ACTIONS:
                    return self._json(404, {"ok": False, "error": "Unknown service action."})
                if not self._pin_ok(body):
                    return self._json(403, {"ok": False, "error": "Wrong or missing PIN."})
                return self._json(*service_action(action))
            if path == "/api/audit/run":
                return self._json(*run_audit())
            return self._json(404, {"ok": False, "error": "Not found."})
        except Exception as e:
            sys.stderr.write(f"[PANEL] POST {path} failed: {type(e).__name__}\n")
            return self._json(500, {"ok": False, "error": "Internal error."})


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def make_server(host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    if not is_loopback(host):
        raise ValueError("control_panel binds to loopback only; use `tailscale serve` for remote access.")
    server = ThreadingHTTPServer((host, port), PanelHandler)
    server.daemon_threads = True
    server.csrf_token = secrets.token_urlsafe(32)
    return server


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="FORTRESS-SEBI private control panel")
    ap.add_argument("--host", default="127.0.0.1", help="Loopback address only")
    ap.add_argument("--port", type=int, default=8080)
    return ap.parse_args(argv)


def main():
    args = parse_args()
    server = make_server(args.host, args.port)
    print(f"[PANEL] Listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
