"""
Offline tests for Stage B.5 control_panel.py and the daemon's control-command queue.
No external network calls; the HTTP server is exercised on an ephemeral loopback port.
"""

import http.client
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "tests"))

import control_panel as cp
import gcp_fortress_live_daemon as d
from test_algo_bot_scenarios import StubUpstox, make_daemon

FAKE_ENV = {
    "KITE_API_KEY": "fakeapikey123456",
    "KITE_API_SECRET": "FAKESECRETvalue0001",
    "KITE_ACCESS_TOKEN": "FAKEACCESStoken0002",
    "KITE_TOKEN_DATE": "2000-01-01",
    "GH_TOKEN": "FAKEGHtoken000000003",
    "UPSTOX_ANALYTICS_TOKEN": "FAKEUPSTOXtoken0004",
    "TELEGRAM_BOT_TOKEN": "123456:FAKEtelegram0005",
}
REQUEST_TOKEN = "abcDEF123456ghiJKL789012"
HEALTHY = {"verified": True, "detail": "ok", "margins": {"net": 1.0}}


class PanelCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.env = dict(FAKE_ENV)
        paths = {
            "ENV_PATH": ".env", "STATE_FILE": "state.json", "PF_BACKUP_FILE": "pf.json",
            "PAPER_STATE_FILE": "paper.json", "LOCK_FILE": "daemon.lock",
            "COMMAND_FILE": "control_command.json", "AUDIT_DIR": "audits",
        }
        for name, fn in paths.items():
            self._patch(cp, name, os.path.join(self.tmp, fn))
        self._patch(cp, "load_env", lambda: dict(self.env))
        self._patch(cp.shutil, "which", lambda name: None)  # never touch real systemctl / journalctl
        cp._kite_cache.update(key=None, data=None)
        cp._log_cache.update(data=None)

        self.server = cp.make_server("127.0.0.1", 0)
        self.port = self.server.server_address[1]
        self._patch(cp.PanelHandler, "log_message", lambda *a: None)
        thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def _patch(self, obj, name, value):
        p = patch.object(obj, name, value)
        p.start()
        self.addCleanup(p.stop)

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers or {})
            r = conn.getresponse()
            return r.status, dict(r.getheaders()), r.read().decode("utf-8")
        finally:
            conn.close()

    def auth_headers(self, **override):
        tok = self.server.csrf_token
        h = {"Origin": f"http://127.0.0.1:{self.port}", "X-CSRF-Token": tok, "Cookie": f"csrf={tok}"}
        h.update(override)
        return {k: v for k, v in h.items() if v is not None}

    def post(self, path, body=None, headers=None):
        code, _, text = self.request("POST", path, body or {}, headers or self.auth_headers())
        return code, json.loads(text)

    def queued(self):
        return cp.read_json(cp.COMMAND_FILE)


class TestBindHeadersAndCsrf(PanelCase):
    def test_default_bind_is_loopback_and_public_bind_refused(self):
        args = cp.parse_args([])
        self.assertEqual((args.host, args.port), ("127.0.0.1", 8080))
        for host in ("0.0.0.0", "::", "192.168.1.10", ""):
            with self.assertRaises(ValueError):
                cp.make_server(host, 0)

    def test_security_headers_on_all_responses(self):
        for method, path in (("GET", "/"), ("GET", "/api/status"), ("GET", "/nope"), ("POST", "/api/command"), ("PUT", "/")):
            _, headers, _ = self.request(method, path)
            self.assertEqual(headers["Cache-Control"], "no-store", path)
            self.assertEqual(headers["X-Frame-Options"], "DENY", path)
            self.assertEqual(headers["X-Content-Type-Options"], "nosniff", path)
            self.assertEqual(headers["Referrer-Policy"], "no-referrer", path)
        _, headers, _ = self.request("GET", "/")
        self.assertIn("SameSite=Strict", headers["Set-Cookie"])

    def test_csrf_origin_and_host_rejection(self):
        bad = [
            self.auth_headers(**{"X-CSRF-Token": None}),
            self.auth_headers(**{"X-CSRF-Token": "wrong"}),
            self.auth_headers(Cookie=None),
            self.auth_headers(Origin=None),
            self.auth_headers(Origin="https://evil.example"),
            self.auth_headers(Host="evil.example", Origin="http://evil.example"),
        ]
        for path in ("/api/command", "/api/kite/auth", "/api/service/stop", "/api/audit/run"):
            for headers in bad:
                code, _ = self.post(path, {"action": "pause"}, headers)
                self.assertEqual(code, 403, (path, headers))
        self.assertEqual(self.queued(), {})
        code, _, _ = self.request("GET", "/api/status", headers={"Host": "evil.example"})
        self.assertEqual(code, 403)

    def test_tailscale_host_accepted(self):
        headers = self.auth_headers(Host="algo-bot.tail1234.ts.net", Origin="https://algo-bot.tail1234.ts.net")
        code, _ = self.post("/api/command", {"action": "pause"}, headers)
        self.assertEqual(code, 202)


class TestPinCommandsAndServices(PanelCase):
    def test_pin_enforced_on_destructive_actions(self):
        self.env["CONTROL_PANEL_PIN"] = "4821"
        for pin in (None, "0000"):
            code, _ = self.post("/api/command", {"action": "emergency_flatten", "confirm": "FLATTEN", "pin": pin})
            self.assertEqual(code, 403)
            for action in cp.SERVICE_ACTIONS:
                self.assertEqual(self.post(f"/api/service/{action}", {"pin": pin})[0], 403)
        self.assertEqual(self.queued(), {})
        self.assertEqual(self.post("/api/command", {"action": "emergency_flatten", "confirm": "FLATTEN", "pin": "4821"})[0], 202)
        code, res = self.post("/api/service/stop", {"pin": "4821"})
        self.assertEqual(code, 200)
        self.assertIn("systemctl is not available", res["error"])

    def test_queue_is_atomic_unique_and_not_silently_overwritten(self):
        self.assertEqual(self.post("/api/command", {"action": "emergency_flatten", "confirm": "flatten"})[0], 400)
        self.assertEqual(self.post("/api/command", {"action": "rm -rf"})[0], 400)
        self.assertEqual(self.post("/api/command", {"action": "pause"})[0], 202)
        first = self.queued()
        self.assertEqual(set(first), {"id", "action", "requested_at", "requested_ts"})
        self.assertEqual(os.stat(cp.COMMAND_FILE).st_mode & 0o777, 0o600)
        self.assertEqual(self.post("/api/command", {"action": "resume"})[0], 409)
        self.assertEqual(self.post("/api/command", {"action": "emergency_flatten", "confirm": "FLATTEN"})[0], 202)
        self.assertNotEqual(self.queued()["id"], first["id"])
        self.assertEqual([f for f in os.listdir(self.tmp) if ".tmp." in f], [])
        self.assertFalse(os.path.exists(cp.STATE_FILE))

    def test_service_allowlist_and_scope(self):
        self.assertEqual(self.post("/api/service/enable")[0], 404)
        self._patch(cp.shutil, "which", lambda name: "/usr/bin/" + name)
        for scope, flag in (("", ["--user"]), ("system", [])):
            self.env["FORTRESS_SYSTEMD_SCOPE"] = scope
            with patch.object(cp.subprocess, "run") as run:
                run.return_value.returncode = 0
                self.assertEqual(self.post("/api/service/restart")[0], 200)
            self.assertEqual(run.call_args[0][0], ["systemctl", *flag, "restart", "fortress-live.service"])

    def test_duplicate_audit_run_blocked(self):
        release = threading.Event()
        with patch.object(cp.subprocess, "Popen") as popen:
            popen.return_value.wait.side_effect = lambda timeout=None: (release.wait(5), 0)[1]
            self.assertEqual(self.post("/api/audit/run")[0], 202)
            self.assertEqual(self.post("/api/audit/run")[0], 409)
            release.set()
            self.assertTrue(cp._audit_lock.acquire(timeout=5))
            cp._audit_lock.release()
        self.assertEqual(popen.call_count, 1)


class TestStatusAndRedaction(PanelCase):
    def test_status_and_page_never_leak_secrets(self):
        leak = " ".join(v for k, v in FAKE_ENV.items() if k not in ("KITE_API_KEY", "KITE_TOKEN_DATE"))
        self._patch(cp.shutil, "which", lambda name: "/usr/bin/journalctl" if name == "journalctl" else None)
        cp.atomic_write_json(cp.STATE_FILE, {
            "date": cp.today_ist(), "execution_mode": "PAPER", "halted": False,
            "open_legs": [{"ticker": "X", "side": "SELL", "qty": 1, "sl_order_ids": ["SECRET-ORDER-ID"], "kite_contract": {}}],
        })
        with patch.object(cp.subprocess, "run") as run:
            run.return_value.stdout = f"boot {leak}\nLIVE KITE VERIFIED (AB1234 . NFO)\nGET /?request_token={REQUEST_TOKEN}"
            code, _, body = self.request("GET", "/api/status")
        self.assertEqual(code, 200)
        _, _, page = self.request("GET", "/")
        for k, v in FAKE_ENV.items():
            if k not in ("KITE_API_KEY", "KITE_TOKEN_DATE"):
                self.assertNotIn(v, body, k)
                self.assertNotIn(v, page, k)
        for bad in ("AB1234", REQUEST_TOKEN, "SECRET-ORDER-ID"):
            self.assertNotIn(bad, body)
        data = json.loads(body)
        self.assertEqual(data["login_url"], "https://kite.zerodha.com/connect/login?v=3&api_key=fakeapikey123456")
        self.assertEqual(data["daemon"]["status"], "stopped")
        self.assertFalse(data["kite"]["token_today"])

    def test_kite_health_is_cached_and_omits_user_identity(self):
        self.env["KITE_TOKEN_DATE"] = cp.today_ist()
        margins = {"ok": True, "available_cash": 1.0, "collateral": 2.0, "net": 3.0, "utilised": 0.0, "effective_fo_margin": 2.0}
        with patch.object(cp.KiteLiveClient, "verify_live_ready", return_value={"ok": True, "user_id": "AB1234", "reason": "LIVE KITE VERIFIED (AB1234)"}) as ver, \
             patch.object(cp.KiteLiveClient, "get_equity_margins", return_value=margins):
            first = cp.kite_health(dict(self.env))
            cp.kite_health(dict(self.env))
        self.assertEqual(ver.call_count, 1)
        self.assertTrue(first["verified"])
        self.assertNotIn("AB1234", json.dumps(first))

    def test_daemon_status_reads_lock_pid_without_locking(self):
        with open(cp.LOCK_FILE, "w") as f:
            f.write(str(os.getpid()))
        with patch.object(cp.os.path, "exists", return_value=False):  # skip Linux /proc cmdline check
            self.assertTrue(cp.daemon_status({})["running"])


class TestKiteAuth(PanelCase):
    def test_request_token_extraction(self):
        url = f"https://algo-bot.tail1.ts.net/kite/callback?action=login&type=login&status=success&request_token={REQUEST_TOKEN}"
        self.assertEqual(cp.extract_request_token(REQUEST_TOKEN), REQUEST_TOKEN)
        self.assertEqual(cp.extract_request_token(f"  {url}  "), REQUEST_TOKEN)
        for bad in ("", "https://example.com/?foo=1", "short", "has spaces in it here"):
            self.assertEqual(cp.extract_request_token(bad), "")

    def test_post_auth_and_callback_flow(self):
        with patch.object(cp.kite_morning_auth, "exchange_request_token", return_value=("NEWaccessTOKEN999", cp.today_ist())) as ex, \
             patch.object(cp, "kite_health", return_value=HEALTHY):
            code, res = self.post("/api/kite/auth", {"request_token": f"https://x/cb?request_token={REQUEST_TOKEN}&status=success"})
            self.assertEqual((code, res["ok"]), (200, True))
            self.assertNotIn("NEWaccessTOKEN999", json.dumps(res))
            code, headers, _ = self.request("GET", f"/kite/callback?request_token={REQUEST_TOKEN}&status=success")
        self.assertEqual((code, headers["Location"]), (303, "/?auth=ok"))
        self.assertEqual(ex.call_args[0][2], REQUEST_TOKEN)
        self.assertEqual(ex.call_args[1]["env_path"], cp.ENV_PATH)

    def test_callback_errors_are_redacted(self):
        err = RuntimeError(f"HTTP 403 {REQUEST_TOKEN} {FAKE_ENV['KITE_API_SECRET']}")
        with patch.object(cp.kite_morning_auth, "exchange_request_token", side_effect=err):
            code, headers, _ = self.request("GET", f"/kite/callback?request_token={REQUEST_TOKEN}")
        self.assertEqual(code, 303)
        self.assertTrue(headers["Location"].startswith("/?auth=error&msg="))
        self.assertNotIn(REQUEST_TOKEN, headers["Location"])
        self.assertNotIn(FAKE_ENV["KITE_API_SECRET"], headers["Location"])


class FakeExec:
    def __init__(self, ok):
        self.ok = ok
        self.calls = []

    def reconcile_positions(self, legs, swings, *, today_str=""):
        self.calls.append(today_str)
        return {"ok": self.ok, "note": "matched" if self.ok else "POSITION MISMATCH"}


class TestDaemonControlCommands(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.path = os.path.join(self.tmp, "control_command.json")
        for name, value in (("CONTROL_COMMAND_FILE", self.path), ("log", lambda msg: None)):
            p = patch.object(d, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.bot = make_daemon(StubUpstox())

    def send(self, action, cmd_id="c1", age=0.0, hhmm="10:00"):
        d.atomic_write_json(self.path, {"id": cmd_id, "action": action, "requested_at": "t", "requested_ts": time.time() - age})
        self.bot._process_control_commands(hhmm, 25500.0, 82500.0, 13.5)
        self.assertEqual(os.listdir(self.tmp), [])

    def test_pause_latches_dedupes_and_expires(self):
        self.send("pause")
        self.assertTrue(self.bot.dstate["halted"])
        self.bot.dstate["halted"] = False
        self.send("pause")  # same id: not replayed
        self.assertFalse(self.bot.dstate["halted"])
        self.send("pause", cmd_id="old", age=3600)
        self.assertFalse(self.bot.dstate["halted"])

    def test_resume_paper(self):
        self.bot.dstate["halted"] = True
        self.send("resume")
        self.assertFalse(self.bot.dstate["halted"])

    def test_resume_live_blocked_by_recon_failure_then_allowed(self):
        self.bot.live_mode = True
        self.bot.kite_exec = FakeExec(ok=False)
        self.bot.kite_exec.kite = type("K", (), {"stats": {}, "get_positions": lambda self: {"available": False}})()
        self.bot.dstate["halted"] = True
        self.send("resume")
        self.assertTrue(self.bot.dstate["halted"])
        self.assertEqual(self.bot.kite_exec.calls, [self.bot.today])
        self.bot.kite_exec.ok = True
        self.send("resume", cmd_id="c2")
        self.assertFalse(self.bot.dstate["halted"])

    def test_resume_relatches_when_daily_loss_still_breached(self):
        self.bot.dstate["halted"] = True
        self.bot.pf["cash"] = 180_000.0
        self.send("resume")
        self.assertTrue(self.bot.dstate["halted"])

    def test_kill_switch_still_flags_swings_after_operator_pause(self):
        self.bot.live_mode = True
        self.bot.kite_exec = None
        self.bot.pf_swing["open_swings"] = [{"tag": "T", "legs": []}]
        self.send("pause")
        self.bot.pf["cash"] = 180_000.0
        self.bot._check_unified_kill_switch("10:00", [])
        self.assertTrue(self.bot.pf_swing["open_swings"][0]["force_exit_now"])

    def test_emergency_flatten_closes_intraday_and_swing(self):
        u = self.bot.upstox
        u.quotes_map = {k: {"ltp": 40.0, "bid": 39.5, "ask": 40.5} for k in ("S", "B", "SS", "SB")}
        for leg_id, key, side in (("W", "B", "BUY"), ("H", "S", "SELL")):
            self.bot._open_leg(leg_id, "SENSEX", f"SENSEX 2026-12-31 {leg_id}", key, side, 20, 40.0, None, None, "15:15", "s", "G", "r")
        self.bot.pf_swing["open_swings"] = [{
            "tag": "T", "symbol": "NIFTY", "expiry": "2027-01-07", "sleeve": "sw", "init_credit": 100.0, "margin_used": 1.0,
            "legs": [{"ticker": f"NIFTY 2027-01-07 {k}", "key": k, "side": s, "qty": 65, "entry_px": 40.0, "last_px": 40.0, "entry_charges": 0.0}
                     for k, s in (("SS", "SELL"), ("SB", "BUY"))],
        }]
        self.send("emergency_flatten")
        self.assertTrue(self.bot.dstate["halted"])
        self.assertEqual(self.bot.dstate["open_legs"], [])
        self.assertEqual(self.bot.pf_swing["open_swings"], [])
        self.assertEqual(self.bot.pf["journal"][0]["action"].split()[-1], "(SELL)")  # wing closed after short
        self.assertIn("Operator Emergency Flatten", self.bot.pf["journal"][0]["reason"])

    def test_emergency_flatten_outside_market_hours_latches_only(self):
        self.bot.pf_swing["open_swings"] = [{"tag": "T", "legs": []}]
        with patch.object(self.bot, "_manage_open_legs") as legs, patch.object(self.bot, "_manage_swing_overlays") as swings:
            self.send("emergency_flatten", hhmm="08:00")
        legs.assert_not_called()
        swings.assert_not_called()
        self.assertTrue(self.bot.dstate["halted"])
        self.assertTrue(self.bot.pf_swing["open_swings"][0]["force_exit_now"])

    def test_sync_now(self):
        with patch.object(self.bot, "_sync_to_github", return_value=True) as sync:
            self.send("sync_now")
        sync.assert_called_once_with(25500.0, 82500.0, 13.5, force=True)

    def test_run_loop_processes_commands_before_market_open(self):
        self.bot.running = True
        stop = lambda secs: setattr(self.bot, "running", False)
        with patch.object(self.bot, "_sync_to_github"), patch.object(self.bot, "_process_control_commands") as proc, \
             patch.object(d, "now_ist", return_value=d.datetime(2026, 12, 28, 8, 0, tzinfo=d.IST)), \
             patch.object(d.time, "sleep", stop):
            self.bot.run_loop()
        proc.assert_called_once_with("08:00", 0.0, 0.0, 0.0)


if __name__ == "__main__":
    unittest.main()
