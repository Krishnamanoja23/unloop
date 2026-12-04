"""Runnable self-check for UNLOOP multi-provider AI routing and HTTP server."""

import json
import os
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

import app


def run_tests():
    # 1. GET /api/ai status reflects configured keys
    status, data = app.handle_get({})
    assert status == 200 and data == {"ok": False, "providers": []}

    env = {"GROQ_API_KEY": "g-key", "GEMINI_API_KEY": "gem-key", "CEREBRAS_API_KEY": "c-key"}
    status, data = app.handle_get(env)
    assert status == 200 and data == {"ok": True, "providers": ["gemini", "groq", "cerebras"]}

    # 2. normalize_messages extracts UNLOOP's leading rules prompt and merges repeats
    sys_p, turns = app.normalize_messages([
        {"role": "user", "content": "SYSTEM RULES"},
        {"role": "user", "content": "Hi"},
        {"role": "user", "content": "Solve 2+2"},
        {"role": "assistant", "content": "4"},
    ])
    assert sys_p == "SYSTEM RULES"
    assert turns == [
        {"role": "user", "content": "Hi\n\nSolve 2+2"},
        {"role": "assistant", "content": "4"},
    ]

    # 3. Fallback: Gemini 429 -> Groq succeeds
    def fake_http(url, payload, headers=None, timeout=35):
        if "generativelanguage.googleapis.com" in url:
            raise app.AIError("rate_limited", "429", 429)
        if "api.groq.com" in url:
            return {"choices": [{"message": {"content": "Answer: 4"}, "finish_reason": "stop"}]}
        raise AssertionError(f"Unexpected URL: {url}")

    with mock.patch.object(app, "http_json", side_effect=fake_http):
        status, res = app.handle_post({"messages": [{"role": "user", "content": "2+2?"}]}, env)
        assert status == 200
        assert res["text"] == "Answer: 4"
        assert res["provider"] == "groq"
        assert res["truncated"] is False

    # 4. Image request skips text-only providers and errors cleanly if none support vision
    status, res = app.handle_post(
        {"messages": [{"role": "user", "content": "solve"}], "image": "abc123"},
        {"CEREBRAS_API_KEY": "c-key"},
    )
    assert status == 400 and res["code"] == "images_unavailable"

    with mock.patch.object(app, "http_json", side_effect=fake_http):
        status, res = app.handle_post(
            {"messages": [{"role": "user", "content": "solve"}], "image": "abc123"},
            {"CEREBRAS_API_KEY": "c-key", "GROQ_API_KEY": "g-key"},
        )
        assert status == 200 and res["provider"] == "groq"

    # 5. Refusal does not fall back to another provider
    called = []

    def fake_refuse(url, payload, headers=None, timeout=35):
        called.append(url)
        raise app.AIError("refused", "blocked", 400)

    with mock.patch.object(app, "http_json", side_effect=fake_refuse):
        status, res = app.handle_post({"messages": [{"role": "user", "content": "bad"}]}, env)
        assert status == 400 and res["code"] == "refused"
        assert len(called) == 1

    # 6. Live ephemeral HTTP server serves HTML and /api/ai
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.UnloopHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as r:
            html = r.read().decode("utf-8")
            assert r.status == 200 and "<title>UNLOOP</title>" in html

        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "or-key"}, clear=False):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ai") as r:
                info = json.loads(r.read().decode("utf-8"))
                assert r.status == 200 and info["ok"] is True and "openrouter" in info["providers"]
    finally:
        srv.shutdown()
        srv.server_close()

    print("All UNLOOP backend checks passed.")


if __name__ == "__main__":
    run_tests()
