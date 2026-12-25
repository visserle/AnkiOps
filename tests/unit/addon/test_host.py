from __future__ import annotations

import io
import json
from http.server import BaseHTTPRequestHandler
from types import SimpleNamespace
from typing import Any, cast

import pytest

from anki_addon.host import AnkiOpsConnectHost


def test_host_dispatches_on_main_thread() -> None:
    collection = object()
    ran_on_main = []
    calls = []

    def run_on_main(work: Any) -> Any:
        ran_on_main.append(True)
        work()

    def dispatch_action(col: Any, action: Any, params: Any) -> Any:
        calls.append((col, action, params))
        return {"ok": True}

    host = AnkiOpsConnectHost(
        get_collection=lambda: collection,
        run_on_main=run_on_main,
        dispatch_action=dispatch_action,
    )

    assert host.dispatch_payload({"action": "version", "params": {"x": 1}}) == {
        "ok": True
    }
    assert ran_on_main == [True]
    assert calls == [(collection, "version", {"x": 1})]


def test_host_returns_structured_errors() -> None:
    host = AnkiOpsConnectHost(
        get_collection=lambda: None,
        run_on_main=lambda work: work(),
    )

    assert host.handle_payload({"action": "version", "params": {}}) == {
        "result": None,
        "error": "No Anki collection is open.",
    }


def test_host_validates_payload_shape() -> None:
    host = AnkiOpsConnectHost(
        get_collection=lambda: object(),
        run_on_main=lambda work: work(),
    )

    assert host.handle_payload({"action": "version", "params": []}) == {
        "result": None,
        "error": "AnkiOpsConnect requests require action and params.",
    }


def test_host_reads_json_request_body() -> None:
    host = AnkiOpsConnectHost(
        get_collection=lambda: object(),
        run_on_main=lambda work: work(),
    )
    body = b'{"action": "version", "params": {}}'
    handler = cast(
        BaseHTTPRequestHandler,
        SimpleNamespace(
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "Content-Length": str(len(body)),
            },
            rfile=io.BytesIO(body),
        ),
    )

    assert host.read_payload(handler) == {"action": "version", "params": {}}


def test_host_reads_json_request_body_larger_than_one_mib() -> None:
    host = AnkiOpsConnectHost(
        get_collection=lambda: object(),
        run_on_main=lambda work: work(),
    )
    large_value = "x" * (1024 * 1024)
    request_payload = {"action": "version", "params": {"value": large_value}}
    body = json.dumps(request_payload).encode("utf-8")
    handler = cast(
        BaseHTTPRequestHandler,
        SimpleNamespace(
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
            },
            rfile=io.BytesIO(body),
        ),
    )

    payload = host.read_payload(handler)

    assert len(body) > 1024 * 1024
    assert len(payload["params"]["value"]) == 1024 * 1024


def test_host_rejects_invalid_content_length() -> None:
    host = AnkiOpsConnectHost(
        get_collection=lambda: object(),
        run_on_main=lambda work: work(),
    )
    handler = cast(
        BaseHTTPRequestHandler,
        SimpleNamespace(
            headers={
                "Content-Type": "application/json",
                "Content-Length": "chunked",
            },
            rfile=io.BytesIO(b""),
        ),
    )

    with pytest.raises(ValueError, match="Invalid Content-Length header"):
        host.read_payload(handler)
