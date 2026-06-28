"""Network helpers: run a callable, and on failure retry once with the proxy enabled.

Honours config.yaml `network.use_proxy` / `proxy_url` (or PROXY_URL from .env). Used by
all download scripts so a flaky direct connection transparently falls back to the proxy.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Callable, TypeVar

T = TypeVar("T")

_PROXY_ENV_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                   "http_proxy", "https_proxy", "all_proxy",
                   "UV_HTTP_PROXY")


@contextmanager
def proxy_env(proxy_url: str):
    """Temporarily export proxy env vars (covers requests, gdown, hf_hub, uv)."""
    saved = {k: os.environ.get(k) for k in _PROXY_ENV_KEYS}
    try:
        for k in _PROXY_ENV_KEYS:
            os.environ[k] = proxy_url
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def with_proxy_fallback(fn: Callable[[], T], *, use_proxy: bool, proxy_url: str) -> T:
    """Call `fn`. On any exception, optionally retry once through the proxy.

    `use_proxy=True` makes the proxy retry available; the first attempt is always direct.
    """
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 — network errors are broad/various
        if not use_proxy:
            raise
        print(f"[netutil] direct attempt failed ({exc!r}); retrying via proxy {proxy_url} ...")
        with proxy_env(proxy_url):
            return fn()
