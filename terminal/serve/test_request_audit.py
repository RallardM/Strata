"""serve/test_request_audit.py - the on-disk audit trail ("request_log", --request-log, $STRATA_REQUEST_LOG).

What it pins down: every request that reached the server leaves exactly one JSON line - including the refused ones -
and the line never carries a prompt, an answer, a key, or a query string that might carry a token.

    python -m unittest serve.test_request_audit -v
"""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.auditlog import AuditLog, open_log, split_path  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import MockEngine, ByteTokenizer, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CTX = 4096
KEY = "s3cret-audit-key"


class SplitPath(unittest.TestCase):
    def test_the_query_is_measured_not_kept(self):
        self.assertEqual(split_path("/v1/chat/completions"), ("/v1/chat/completions", 0))
        self.assertEqual(split_path("/status?token=abc"), ("/status", 9))
        self.assertEqual(split_path(""), ("", 0))


class Writer(unittest.TestCase):
    """The file itself: one JSON object per line, flushed, and nothing but the shape of the request."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "requests.jsonl"
        self.log = open_log(self.path)

    def tearDown(self):
        self.log.close()
        self.dir.cleanup()

    def lines(self):
        return [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def test_one_object_per_line(self):
        self.log.record(ip="127.0.0.1", method="GET", path="/status", status=200, credential="none", when=1.0)
        self.log.record(ip="10.0.0.9", method="POST", path="/v1/chat/completions", status=401, credential="key",
                        request_bytes=40, seconds=0.012, user_agent="curl/8", when=2.0)
        got = self.lines()
        self.assertEqual(len(got), 2)
        self.assertEqual((got[0]["method"], got[0]["status"], got[0]["cred"]), ("GET", 200, "none"))
        self.assertEqual((got[1]["path"], got[1]["status"], got[1]["req_bytes"], got[1]["ua"]),
                         ("/v1/chat/completions", 401, 40, "curl/8"))
        self.assertNotIn("query_len", got[0])

    def test_a_note_is_a_line_too(self):
        self.log.note("start", "model m")
        self.assertEqual(self.lines()[0]["event"], "start")

    def test_a_long_user_agent_is_cut(self):
        self.log.record(ip="1", method="GET", path="/", status=200, user_agent="x" * 5000)
        self.assertLessEqual(len(self.lines()[0]["ua"]), 200)

    def test_writing_after_close_is_silent(self):
        self.log.close()
        self.log.record(ip="1", method="GET", path="/", status=200)
        self.assertEqual(self.lines(), [])


class OverHttp(unittest.TestCase):
    """A real server (the mock engine) with the trail on: what lands in the file for the requests that matter."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "requests.jsonl"
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "</think>\n\nok", max_context=CTX), tok,
                           ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        self.svc.api_key = KEY
        self.svc.audit_log = open_log(self.path)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        if self.svc.audit_log is not None:
            self.svc.audit_log.close()
        self.dir.cleanup()

    def req(self, method, path, body=None, key=None, host=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        h = {"Content-Type": "application/json"}
        if key:
            h["Authorization"] = f"Bearer {key}"
        if host:
            h["Host"] = host
        data = json.dumps(body).encode() if body is not None else None
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                c.request(method, path, body=data, headers=h)
                r = c.getresponse()
                raw = r.read()
            return r.status
        finally:
            c.close()

    def chat(self, key):
        return self.req("POST", "/v1/chat/completions",
                        {"model": "m", "messages": [{"role": "user", "content": "the prompt"}], "max_tokens": 8},
                        key=key)

    def rows(self):
        return [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def wait_for_rows(self, want: int, timeout: float = 10.0):
        import time
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rows = self.rows()
            if len([r for r in rows if "method" in r]) >= want:
                return rows
            time.sleep(0.02)
        return self.rows()

    def test_answered_and_refused_requests_are_both_written(self):
        self.assertEqual(self.chat(KEY), 200)
        self.assertEqual(self.chat("wrong"), 401)
        rows = [r for r in self.wait_for_rows(2) if "method" in r]
        self.assertEqual([(r["method"], r["path"], r["status"], r["cred"]) for r in rows[:2]],
                         [("POST", "/v1/chat/completions", 200, "key"), ("POST", "/v1/chat/completions", 401, "key")])
        self.assertTrue(all(r["ip"] == "127.0.0.1" for r in rows[:2]))

    def test_the_file_holds_no_key_and_no_prompt(self):
        self.chat(KEY)
        self.wait_for_rows(1)
        text = self.path.read_text(encoding="utf-8")
        self.assertNotIn(KEY, text)
        self.assertNotIn("the prompt", text)
        self.assertNotIn("Bearer", text)

    def test_a_token_in_the_url_is_counted_not_written(self):
        self.req("GET", "/status?token=PIN-IN-THE-URL", key=KEY)
        rows = [r for r in self.wait_for_rows(1) if "method" in r]
        self.assertEqual(rows[0]["path"], "/status")
        self.assertEqual(rows[0]["query_len"], len("token=PIN-IN-THE-URL"))
        self.assertNotIn("PIN-IN-THE-URL", self.path.read_text(encoding="utf-8"))

    def test_off_means_no_file(self):
        self.svc.audit_log.close()
        self.svc.audit_log = None
        self.path.unlink()
        self.assertEqual(self.chat(KEY), 200)
        import time
        time.sleep(0.2)
        self.assertFalse(self.path.exists())


class KeylessHostRefusal(unittest.TestCase):
    """A request refused before it reached any handler is still on the trail - that is the line worth reading."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "requests.jsonl"
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "</think>\n\nok", max_context=CTX), tok,
                           ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        self.svc.audit_log = open_log(self.path)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        if self.svc.audit_log is not None:
            self.svc.audit_log.close()
        self.dir.cleanup()

    def test_a_rebinding_host_is_written_as_403(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                c.request("GET", "/status", headers={"Host": "evil.example.com"})
                status = c.getresponse().status
        finally:
            c.close()
        self.assertEqual(status, 403)
        rows = [r for r in self.rows() if "method" in r]
        self.assertEqual([(r["path"], r["status"], r["cred"]) for r in rows], [("/status", 403, "none")])

    def rows(self):
        return [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]


if __name__ == "__main__":
    unittest.main()
