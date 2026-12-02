"""Minimal HTTP client for the docs/API.md endpoints run_folo.py calls."""

from __future__ import annotations

import json
import time

USER_AGENT = "folo-bench-finetune/1"


class ApiError(RuntimeError):
    def __init__(self, status: int, text: str):
        super().__init__(f"HTTP {status}: {text[:500]}")
        self.status = status
        try:
            self.code = json.loads(text)["error"]["code"]
        except Exception:
            self.code = None


class TransportError(RuntimeError):
    """No answer from the server: the request may or may not have reached it."""


def ambiguous(e: BaseException) -> bool:
    return isinstance(e, TransportError) or (isinstance(e, ApiError) and e.status >= 500)


class Api:
    def __init__(self, base: str, token: str | None = None, timeout_s: float = 60, sleep=time.sleep):
        import requests

        self.base, self.timeout_s, self.sleep = base.rstrip("/"), timeout_s, sleep
        self.s = requests.Session()
        self.s.headers["User-Agent"] = USER_AGENT
        if token:
            self.s.headers["Authorization"] = f"Bearer {token}"

    def call(self, method: str, path: str, body=None, ok=(200, 201, 204), retries: int = 5):
        last: Exception | None = None
        for attempt in range(max(1, retries)):
            if attempt:
                self.sleep(min(30, 2 ** (attempt - 1)))
            try:
                r = self.s.request(method, self.base + path, json=body, timeout=self.timeout_s)
            except Exception as e:
                last = TransportError(f"{method} {path}: no answer: {e}")
                continue
            if r.status_code in ok:
                return r.json() if r.content else None
            if r.status_code >= 500:
                last = ApiError(r.status_code, r.text)
                continue
            raise ApiError(r.status_code, r.text)
        assert last is not None
        raise last

    def get(self, path):
        return self.call("GET", path)

    def post(self, path, body=None):
        return self.call("POST", path, body)
