"""UNLOOP backend: serves the app and routes /api/ai across free AI providers with fallback."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import socket
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
HTML_PATH = os.path.join(ROOT, "public", "index.html")
MAX_BODY_BYTES = 6 * 1024 * 1024  # 6 MB cap for JSON + optional compressed JPEG


def load_dotenv(path=None):
    """Load simple KEY=VALUE pairs from .env into os.environ without overwriting existing vars."""
    env_path = path or os.path.join(ROOT, ".env")
    if not os.path.isfile(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


class AIError(Exception):
    """Structured error mapped to UNLOOP frontend error codes."""

    def __init__(self, code, message, status=502):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


def normalize_messages(raw_messages):
    """Extract optional leading system instruction and merge consecutive same-role turns."""
    if not isinstance(raw_messages, list) or not raw_messages:
        raise AIError("upstream_error", "messages must be a non-empty list", 400)

    cleaned = []
    for m in raw_messages:
        if not isinstance(m, dict):
            continue
        role = "assistant" if m.get("role") == "assistant" else "user"
        text = str(m.get("content") or "").strip()
        if text:
            cleaned.append({"role": role, "content": text})

    if not cleaned:
        raise AIError("upstream_error", "messages had no text content", 400)

    # UNLOOP chat/solve prepend [CHAT_RULES or TUTOR, ...user/assistant history].
    system_prompt = ""
    if len(cleaned) >= 2 and cleaned[0]["role"] == "user" and cleaned[1]["role"] == "user":
        system_prompt = cleaned[0]["content"]
        cleaned = cleaned[1:]

    merged = []
    for m in cleaned:
        if merged and merged[-1]["role"] == m["role"]:
            merged[-1]["content"] += "\n\n" + m["content"]
        else:
            merged.append(dict(m))

    return system_prompt, merged


def http_json(url, payload, headers=None, timeout=35):
    """POST JSON and return parsed JSON dict, mapping HTTP errors to AIError."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        if e.code == 429:
            raise AIError("rate_limited", f"429 rate limited: {body}", 429)
        if e.code in (400, 403) and ("safety" in body.lower() or "policy" in body.lower()):
            raise AIError("refused", body or "Request refused", 400)
        raise AIError("upstream_error", f"HTTP {e.code}: {body}", 502)
    except Exception as e:
        raise AIError("upstream_error", str(e), 502)


def call_gemini(system_prompt, turns, tier, image_b64, env):
    key = env.get("GEMINI_API_KEY", "").strip()
    model = env.get(
        "GEMINI_COMPLEX_MODEL" if tier == "complex" else "GEMINI_MODEL",
        "gemini-3.8-flash",
    )
    contents = []
    for i, m in enumerate(turns):
        parts = [{"text": m["content"]}]
        if image_b64 and i == len(turns) - 1 and m["role"] == "user":
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": image_b64}})
        contents.append({"role": "model" if m["role"] == "assistant" else "user", "parts": parts})

    payload = {"contents": contents, "generationConfig": {"maxOutputTokens": 2048}}
    if system_prompt:
        payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    data = http_json(url, payload, headers={"x-goog-api-key": key})

    cands = data.get("candidates") or []
    if not cands:
        block = (data.get("promptFeedback") or {}).get("blockReason")
        if block:
            raise AIError("refused", f"Blocked: {block}", 400)
        raise AIError("empty_completion", "No candidates returned", 502)

    c0 = cands[0]
    finish = c0.get("finishReason", "")
    if finish in ("SAFETY", "PROHIBITED_CONTENT", "RECITATION"):
        raise AIError("refused", f"Finish reason: {finish}", 400)

    parts = (c0.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
    if not text:
        raise AIError("empty_completion", "Empty Gemini text", 502)
    return {"text": text, "truncated": finish == "MAX_TOKENS"}


def call_openai_compat(name, url, key, model, system_prompt, turns, image_b64, extra_headers=None):
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    for i, m in enumerate(turns):
        if image_b64 and i == len(turns) - 1 and m["role"] == "user":
            msgs.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": m["content"]},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                    ],
                }
            )
        else:
            msgs.append({"role": m["role"], "content": m["content"]})

    headers = {"Authorization": f"Bearer {key}", **(extra_headers or {})}
    data = http_json(url, {"model": model, "messages": msgs, "max_tokens": 2048}, headers=headers)
    choices = data.get("choices") or []
    if not choices:
        raise AIError("empty_completion", f"{name}: no choices", 502)

    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, list):
        text = "".join(p.get("text", "") for p in content if isinstance(p, dict)).strip()
    else:
        text = str(content or "").strip()
    if not text:
        raise AIError("empty_completion", f"{name}: empty response", 502)
    return {"text": text, "truncated": choices[0].get("finish_reason") == "length"}


def build_providers(env=None):
    """Return configured providers in priority order."""
    env = env if env is not None else os.environ
    order = [
        p.strip().lower()
        for p in env.get("AI_ORDER", "gemini,groq,openrouter,cerebras,mistral,custom").split(",")
        if p.strip()
    ]
    defs = {
        "gemini": {
            "enabled": bool(env.get("GEMINI_API_KEY", "").strip()),
            "vision": True,
            "call": lambda s, t, tier, img: call_gemini(s, t, tier, img, env),
        },
        "groq": {
            "enabled": bool(env.get("GROQ_API_KEY", "").strip()),
            "vision": True,
            "call": lambda s, t, tier, img: call_openai_compat(
                "groq",
                "https://api.groq.com/openai/v1/chat/completions",
                env["GROQ_API_KEY"].strip(),
                env.get(
                    "GROQ_VISION_MODEL",
                    "meta-llama/llama-4-scout-17b-16e-instruct",
                )
                if img
                else env.get(
                    "GROQ_COMPLEX_MODEL" if tier == "complex" else "GROQ_MODEL",
                    "llama-3.3-70b-versatile",
                ),
                s,
                t,
                img,
            ),
        },
        "openrouter": {
            "enabled": bool(env.get("OPENROUTER_API_KEY", "").strip()),
            "vision": True,
            "call": lambda s, t, tier, img: call_openai_compat(
                "openrouter",
                "https://openrouter.ai/api/v1/chat/completions",
                env["OPENROUTER_API_KEY"].strip(),
                env.get("OPENROUTER_MODEL", "openrouter/free"),
                s,
                t,
                img,
                extra_headers={"HTTP-Referer": "https://unloop.app", "X-Title": "UNLOOP"},
            ),
        },
        "cerebras": {
            "enabled": bool(env.get("CEREBRAS_API_KEY", "").strip()),
            "vision": False,
            "call": lambda s, t, tier, img: call_openai_compat(
                "cerebras",
                "https://api.cerebras.ai/v1/chat/completions",
                env["CEREBRAS_API_KEY"].strip(),
                env.get("CEREBRAS_MODEL", "llama-3.3-70b"),
                s,
                t,
                None,
            ),
        },
        "mistral": {
            "enabled": bool(env.get("MISTRAL_API_KEY", "").strip()),
            "vision": False,
            "call": lambda s, t, tier, img: call_openai_compat(
                "mistral",
                "https://api.mistral.ai/v1/chat/completions",
                env["MISTRAL_API_KEY"].strip(),
                env.get("MISTRAL_MODEL", "mistral-small-latest"),
                s,
                t,
                None,
            ),
        },
        "custom": {
            "enabled": bool(env.get("CUSTOM_AI_URL", "").strip() and env.get("CUSTOM_AI_KEY", "").strip()),
            "vision": env.get("CUSTOM_AI_VISION", "0").strip() in ("1", "true", "yes"),
            "call": lambda s, t, tier, img: call_openai_compat(
                "custom",
                env["CUSTOM_AI_URL"].strip(),
                env["CUSTOM_AI_KEY"].strip(),
                env.get("CUSTOM_AI_MODEL", "gpt-4o-mini"),
                s,
                t,
                img,
            ),
        },
    }
    return [(name, defs[name]) for name in order if name in defs and defs[name]["enabled"]]


_PUBLIC_ERRORS = {
    "capability_disabled": "AI service unavailable",
    "images_unavailable": "Image requests are unavailable",
    "image_rejected": "Invalid image payload",
    "rate_limited": "Rate limit reached",
    "refused": "Request refused",
    "empty_completion": "Empty response",
    "upstream_error": "AI request failed",
}


def handle_get(env=None):
    return 200, {"ok": bool(build_providers(env))}


def handle_post(payload, env=None):
    if not isinstance(payload, dict):
        return 400, {"code": "upstream_error", "message": "Invalid JSON body"}

    providers = build_providers(env)
    if not providers:
        return 503, {"code": "capability_disabled", "message": _PUBLIC_ERRORS["capability_disabled"]}

    try:
        system_prompt, turns = normalize_messages(payload.get("messages"))
    except AIError as e:
        return e.status, {"code": e.code, "message": e.message}

    tier = "complex" if payload.get("tier") == "complex" else "default"
    image_b64 = payload.get("image")
    if image_b64 is not None:
        if not isinstance(image_b64, str) or not image_b64.strip():
            return 400, {"code": "image_rejected", "message": _PUBLIC_ERRORS["image_rejected"]}
        image_b64 = image_b64.strip()
        providers = [(n, p) for n, p in providers if p["vision"]]
        if not providers:
            return 400, {"code": "images_unavailable", "message": _PUBLIC_ERRORS["images_unavailable"]}

    last_err = None
    for _, p in providers:
        try:
            res = p["call"](system_prompt, turns, tier, image_b64)
            return 200, {"text": res["text"], "truncated": bool(res.get("truncated"))}
        except AIError as e:
            if e.code == "refused":
                return e.status, {"code": e.code, "message": _PUBLIC_ERRORS["refused"]}
            last_err = e

    err = last_err or AIError("upstream_error", _PUBLIC_ERRORS["upstream_error"], 502)
    return err.status, {"code": err.code, "message": _PUBLIC_ERRORS.get(err.code, _PUBLIC_ERRORS["upstream_error"])}


def send_json(handler, status, obj):
    body = json.dumps(obj).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def serve_api_post(handler):
    try:
        length = int(handler.headers.get("Content-Length", "0"))
    except ValueError:
        return send_json(handler, 400, {"code": "upstream_error", "message": "Bad Content-Length"})
    if length <= 0 or length > MAX_BODY_BYTES:
        return send_json(handler, 413, {"code": "upstream_error", "message": "Request too large or empty"})
    try:
        payload = json.loads(handler.rfile.read(length).decode("utf-8"))
    except Exception:
        return send_json(handler, 400, {"code": "upstream_error", "message": "Invalid JSON"})
    status, data = handle_post(payload)
    send_json(handler, status, data)


class UnloopHandler(BaseHTTPRequestHandler):
    """Serves static UNLOOP HTML and /api/ai endpoints."""

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/ai":
            status, data = handle_get()
            send_json(self, status, data)
            return
        if path in ("/", "/index.html", "/UNLOOP.html"):
            if not os.path.isfile(HTML_PATH):
                self.send_error(404, "public/index.html not found")
                return
            with open(HTML_PATH, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/api/ai":
            self.send_error(404)
            return
        serve_api_post(self)

    def log_message(self, fmt, *args):
        print(f"[unloop] {self.address_string()} - {fmt % args}")


def _lan_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return None


if __name__ == "__main__":
    load_dotenv()
    port = int(os.environ.get("PORT", "8000"))
    providers = [n for n, _ in build_providers()]
    print(f"UNLOOP listening on http://localhost:{port}")
    lan = _lan_ip()
    if lan:
        print(f"Same Wi-Fi phone URL: http://{lan}:{port}")
    print(f"Configured free AI providers: {providers or ['NONE (offline mode)']}")
    ThreadingHTTPServer(("0.0.0.0", port), UnloopHandler).serve_forever()
