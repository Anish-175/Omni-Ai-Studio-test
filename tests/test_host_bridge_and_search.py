"""Tests for Host Bridge telemetry CU/$ interpolation, Idle Watchdog, Split-Host Local Search, and Manual PDF."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from docs.build_manual import OUTPUT_PDF, build_manual
from host.bridge_server import (
    IdleWatchdog,
    OmniBridgeContext,
    SplitHostSearchRelay,
    TelemetryTracker,
    create_bridge_server,
    parse_colab_usage_output,
)
from host.local_search import (
    parse_ddg_html_results,
    sanitize_html_to_text,
    strip_tracking_params,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestHostBridgeSearchAndManual(unittest.TestCase):
    def test_cu_dollar_interpolation_math(self) -> None:
        clock = {"t": 1000.0}
        tracker = TelemetryTracker(
            gpu_tier="L4",
            cu_rate_usd=0.0999,
            now_fn=lambda: clock["t"],
        )
        parsed = parse_colab_usage_output(
            "Balance: 100.00 compute units\nConsumption rate: 2.33/hr\nActive assignments: 1\n"
        )
        self.assertEqual(parsed["balance_cu"], 100.0)
        self.assertEqual(parsed["burn_rate_cu_hr"], 2.33)
        self.assertEqual(parsed["active_assignments"], 1)

        tracker.record_poll(balance_cu=100.0, burn_rate_cu_hr=2.33, active_assignments=1, now=1000.0)
        # Advance 30 minutes (1800s) -> 1.165 CU used, ~$0.1164 USD
        clock["t"] = 2800.0
        snap = tracker.snapshot()
        self.assertAlmostEqual(snap["session_cu_used"], 1.165, places=3)
        self.assertAlmostEqual(snap["session_usd_used"], 1.165 * 0.0999, places=4)
        self.assertAlmostEqual(snap["balance_cu"], 98.835, places=3)
        self.assertAlmostEqual(snap["balance_usd"], round(98.835 * 0.0999, 2), places=2)

    def test_idle_watchdog_warning_and_auto_shutdown(self) -> None:
        clock = {"t": 0.0}
        fired = {"count": 0}
        wd = IdleWatchdog(
            idle_minutes=30,
            warning_minutes=5,
            on_shutdown=lambda: fired.__setitem__("count", fired["count"] + 1),
            now_fn=lambda: clock["t"],
        )

        # At 20m idle -> no warning yet
        clock["t"] = 20 * 60
        st = wd.status()
        self.assertFalse(st["warning_active"])
        self.assertFalse(st["expired"])

        # At 26m idle (4m remaining) -> 5-min warning active!
        clock["t"] = 26 * 60
        st = wd.status()
        self.assertTrue(st["warning_active"])
        self.assertEqual(st["seconds_remaining"], 240)

        # Touch keepalive resets timer
        wd.touch()
        st = wd.status()
        self.assertFalse(st["warning_active"])

        # Advance past 30m -> triggers shutdown exactly once
        clock["t"] += 31 * 60
        self.assertTrue(wd.check_and_trigger())
        self.assertFalse(wd.check_and_trigger())
        self.assertEqual(fired["count"], 1)

    def test_local_search_sanitization_and_toggle_gate(self) -> None:
        # 1. URL tracking strip
        dirty_url = "https://example.com/article?id=42&utm_source=twitter&fbclid=xyz123&gclid=abc"
        self.assertEqual(strip_tracking_params(dirty_url), "https://example.com/article?id=42")

        # 2. HTML sanitizer strips script/style/iframe/nav/tracking noise
        raw_html = (
            "<html><head><title>Safe Page</title><style>body{color:red}</style>"
            "<script>alert('xss'); track();</script></head>"
            "<body><nav>Home Menu</nav><iframe src='https://ad.evil'></iframe>"
            "<article><h1>Omni AI</h1><p>Clean plain text content.</p></article>"
            "<footer>Cookie Banner</footer></body></html>"
        )
        sanitized = sanitize_html_to_text(raw_html, max_chars=500)
        self.assertEqual(sanitized["title"], "Safe Page")
        self.assertIn("Clean plain text content.", sanitized["text"])
        self.assertNotIn("alert", sanitized["text"])
        self.assertNotIn("color:red", sanitized["text"])
        self.assertNotIn("Cookie Banner", sanitized["text"])

        # 3. DDG HTML result parser unwraps uddg redirect and strips tracking params
        ddg_html = (
            '<div class="result results_links">'
            '<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.example.org%2Fguide%3Futm_campaign%3Dpromo">Example Guide</a>'
            '<a class="result__snippet">Clean <b>snippet</b> text.</a>'
            "</div>"
        )
        parsed = parse_ddg_html_results(ddg_html)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["url"], "https://docs.example.org/guide")
        self.assertEqual(parsed[0]["excerpt"], "Clean snippet text.")

        # 4. SplitHostSearchRelay BLOCKS execution when Web Search toggle is Off
        called = {"n": 0}

        def fake_search(q, max_res, timeout):
            called["n"] += 1
            return {"ok": True, "query": q, "results": [{"title": "Hit", "url": "https://a.test", "excerpt": "ok"}]}

        relay = SplitHostSearchRelay(web_search_enabled=False, search_fn=fake_search)
        blocked_res = relay.execute_host_tool("web_search", {"query": "wan 2.2"})
        self.assertFalse(blocked_res["ok"])
        self.assertTrue(blocked_res["blocked"])
        self.assertEqual(called["n"], 0)

        # Turning toggle On permits local-only execution
        relay.set_web_search_enabled(True)
        allowed_res = relay.execute_host_tool("web_search", {"query": "wan 2.2"})
        self.assertTrue(allowed_res["ok"])
        self.assertEqual(called["n"], 1)

    def test_bridge_http_server_endpoints(self) -> None:
        ctx = OmniBridgeContext(
            project_root=PROJECT_ROOT,
            remote_port=59999,  # intentionally unused for offline local host test
            enable_background_threads=False,
        )
        server = create_bridge_server(ctx, host="127.0.0.1", port=0)
        port = server.server_address[1]
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            with opener.open(f"http://127.0.0.1:{port}/api/host/config", timeout=5) as r:
                cfg = json.loads(r.read().decode("utf-8"))
                self.assertIn("models", cfg)
                self.assertIn("loras", cfg)
                self.assertFalse(cfg["web_search_enabled"])

            # Local search endpoint must return 403 while Web Search is Off
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/host/local-search",
                data=json.dumps({"tool": "web_search", "args": {"query": "test"}}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as cm:
                opener.open(req, timeout=5)
            self.assertEqual(cm.exception.code, 403)

            # UI index.html served cleanly on / (Gemini Web redesign: model selector, CU balance pill, anchored popover, closedby modals)
            with opener.open(f"http://127.0.0.1:{port}/", timeout=5) as r:
                html = r.read().decode("utf-8")
                self.assertIn("Omni-AI Studio", html)
                self.assertIn("imageStatusPill", html)
                self.assertIn("modelSelect", html)
                self.assertIn("<selectedcontent>", html)
                self.assertIn("sessionPopover", html)
                self.assertIn("cuBalanceText", html)
                self.assertIn('closedby="any"', html)

            # Verify /api/host/telemetry exposes balance_cu & balance_usd cleanly
            ctx.telemetry.record_poll(balance_cu=132.99, burn_rate_cu_hr=2.33, active_assignments=1)
            with opener.open(f"http://127.0.0.1:{port}/api/host/telemetry", timeout=5) as r:
                tel = json.loads(r.read().decode("utf-8"))
                self.assertIn("balance_cu", tel["host"])
                self.assertIn("balance_usd", tel["host"])
                self.assertGreater(tel["host"]["balance_cu"], 130.0)
                self.assertAlmostEqual(tel["host"]["balance_usd"], 13.29, places=1)
        finally:
            server.shutdown()
            server.server_close()

    def test_pdf_owners_manual_generation(self) -> None:
        info = build_manual(output_path=OUTPUT_PDF)
        self.assertTrue(info["ok"])
        self.assertTrue(info["architecture_synced"])
        self.assertTrue(OUTPUT_PDF.exists())
        raw = OUTPUT_PDF.read_bytes()
        self.assertTrue(raw.startswith(b"%PDF-"), "Output file must have valid PDF header")
        self.assertGreater(len(raw), 3000)
        self.assertEqual(info["chapters"], 7)


if __name__ == "__main__":
    unittest.main()
