"""serve/auditlog.py - who used this server, written to disk, without the prompts.

The API request monitor (#332, "api_monitor") keeps the last 100 requests in memory and nothing survives a
restart.  An audit trail answers a different question, later: which address asked for what, under which kind of
credential, and what the server answered with.  So this writes one JSON line per finished request - time, client
address, method, path, status, byte counts, user agent - and never a prompt, an answer, a request body or an API
key.  The query string is dropped for the same reason: a caller can carry a token in it, and a log file is read by
everyone who can read the folder.

Off unless the config's "request_log" (or --request-log, $STRATA_REQUEST_LOG) names a file.  Lines are appended
through serve.appendlog, so a second server writing the same file cannot overwrite the first's lines, and each
line is flushed as it is written: a line for a request that crashed the server is still on disk.
"""
from __future__ import annotations

import json
import threading
import time

USER_AGENT_LIMIT = 200          # tells a client apart, and a hostile header cannot grow the log without bound


def split_path(target: str) -> tuple[str, int]:
    """/v1/chat/completions?token=… -> ("/v1/chat/completions", 21): the path, and how long its query was.

    The length is kept because "a request carried a query string" is worth knowing (a token riding in a URL is
    exactly what an audit trail should catch) while the string itself is not."""
    path, sep, query = (target or "").partition("?")
    return path, (len(query) if sep else 0)


class AuditLog:
    """One JSON object per line, appended under a lock: a handler thread never interleaves with another's."""

    def __init__(self, stream, path: str):
        self._stream = stream
        self._lock = threading.Lock()
        self.path = path

    def record(self, *, ip: str, method: str, path: str, status: int | None, query_len: int = 0,
               request_bytes: int | None = None, credential: str = "none", user_agent: str = "",
               seconds: float | None = None, when: float | None = None) -> None:
        """Write one request's line.  `credential` says whether the caller presented a key ("key") or not ("none");
        the key itself is never recorded.  `status` is None when the request ended without an answer."""
        line = {"t": round(when if when is not None else time.time(), 3),
                "ip": ip,
                "method": method,
                "path": path}
        if query_len:
            line["query_len"] = query_len
        line["status"] = status
        line["cred"] = credential
        if request_bytes is not None:
            line["req_bytes"] = request_bytes
        if seconds is not None:
            line["ms"] = round(seconds * 1000.0, 1)
        if user_agent:
            line["ua"] = user_agent[:USER_AGENT_LIMIT]
        text = json.dumps(line, ensure_ascii=True, separators=(",", ":"))
        with self._lock:
            if self._stream.closed:
                return
            self._stream.write(text + "\n")
            self._stream.flush()

    def note(self, kind: str, detail: str) -> None:
        """A server-side event that is not a request: a refused Host, a key that stopped working, a start."""
        line = {"t": round(time.time(), 3), "event": kind, "detail": detail[:500]}
        with self._lock:
            if self._stream.closed:
                return
            self._stream.write(json.dumps(line, ensure_ascii=True, separators=(",", ":")) + "\n")
            self._stream.flush()

    def close(self) -> None:
        with self._lock:
            if not self._stream.closed:
                self._stream.close()

    @property
    def closed(self) -> bool:
        return self._stream.closed


def open_log(path) -> AuditLog:
    """Open (or create) the audit file.  An OSError here stops the start: a server that was asked to keep an audit
    trail and cannot write one is not the server its owner configured."""
    from serve.appendlog import open_append
    return AuditLog(open_append(str(path)), str(path))
