"""Make alpaca-py REST clients survive flaky connections.

alpaca-py uses a bare requests.Session: no timeout, no transport retries. Alpaca drops idle
keep-alive connections, so the first call after a quiet spell fails with RemoteDisconnected,
and a hung call can stall the runner forever. `harden` fixes both on an existing client.
"""

from __future__ import annotations

import logging

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

log = logging.getLogger("trader.net")

REST_TIMEOUT_S = 10.0

# GET only: resending a POST after a dropped response could place the same order twice.
_RETRY = Retry(
    total=3,
    connect=3,
    read=2,
    status=0,
    backoff_factor=0.5,
    allowed_methods=frozenset({"GET"}),
    raise_on_status=False,
)


class _TimeoutAdapter(HTTPAdapter):
    def send(self, request, timeout=None, **kwargs):  # noqa: ANN001 - mirrors HTTPAdapter.send
        return super().send(request, timeout=REST_TIMEOUT_S if timeout is None else timeout, **kwargs)


def harden(client):
    """Mount a timeout + read-retry adapter on an alpaca-py REST client's session. Returns the client.

    Best effort: if the client has no requests session (alpaca-py internals changed, or a test
    double), log a warning and return it unchanged rather than refuse to trade or load data.
    """
    session = getattr(client, "_session", None)
    if not isinstance(session, requests.Session):
        log.warning("%s has no requests session; REST calls run without timeout or retry", type(client).__name__)
        return client
    adapter = _TimeoutAdapter(max_retries=_RETRY)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return client
