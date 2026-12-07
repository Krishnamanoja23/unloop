"""UNLOOP server: serves index.html and answers /api/ai through Groq.

The Groq key stays here on the server and never reaches the browser.
Uses only the Python standard library, so there is nothing to install.

Run:   python server.py
Then:  open http://localhost:8765

Settings (put them in a .env file next to this script, or set them in the environment):
  GROQ_API_KEY   required, from https://console.groq.com/keys
  GROQ_MODEL     default model        (default: openai/gpt-oss-120b)
  GROQ_MODEL_COMPLEX  "Think harder"  (default: same as GROQ_MODEL, with more reasoning)
  GROQ_VISION_MODEL   photo questions (default: qwen/qwen3.8-27b, a Groq preview model)
  HOST / PORT    where to listen      (default: 127.0.0.1 / 8765; use HOST=0.0.0.0 for phones on the same Wi-Fi)
"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))


def load_env_file(path):
    """Read KEY=VALUE lines from a .env file without overriding real environment variables."""
    if not os.path.exists(path):
        return
    if os.path.isdir(path):
        print("Warning: .env is a folder. It must be a plain text file named .env containing GROQ_API_KEY=...")
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


load_env_file(os.path.join(HERE, ".env"))

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
MODEL_COMPLEX = os.environ.get("GROQ_MODEL_COMPLEX", MODEL)
VISION_MODEL = os.environ.get("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8765"))

# Limits so nobody can use this server as a free, unlimited AI proxy.
MAX_BODY_BYTES = 6 * 1024 * 1024      # whole request, including a photo
MAX_IMAGE_B64 = 4 * 1024 * 1024       # the app shrinks photos to 1280px JPEG, well under this
MAX_MESSAGES = 30
MAX_MESSAGE_CHARS = 20000
MAX_TOTAL_CHARS = 60000
MAX_OUTPUT_TOKENS = 4096
RATE_PER_MINUTE = 20                  # per visitor (IP address)

_hits = defaultdict(deque)


def rate_limited(ip):
    now = time.time()
    q = _hits[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE_PER_MINUTE:
        return True
    q.append(now)
    return False


class BadRequest(Exception):
    pass


def clean_messages(raw):
    """Accept only plain {role, content} text turns, within size limits."""
    if not isinstance(raw, list) or not raw or len(raw) > MAX_MESSAGES:
        raise BadRequest("messages must be a non-empty list of at most %d turns" % MAX_MESSAGES)
    out, total = [], 0
    for m in raw:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant") or not isinstance(m.get("content"), str):
            raise BadRequest("each message needs role user/assistant and text content")
        text = m["content"][:MAX_MESSAGE_CHARS]
        total += len(text)
        out.append({"role": m["role"], "content": text})
    if total > MAX_TOTAL_CHARS:
        raise BadRequest("conversation too long")
    if out[-1]["role"] != "user":
        raise BadRequest("last message must be from the user")
    return out


THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)

# Models sometimes write maths as LaTeX even when told not to. The app shows plain text,
# so turn common LaTeX into Unicode (x², √, ×, fractions as (a)/(b)).
_SYMBOLS = {
    "times": "×", "cdot": "·", "approx": "≈", "neq": "≠", "ne": "≠", "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥",
    "pm": "±", "mp": "∓", "div": "÷", "pi": "π", "theta": "θ", "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ",
    "Delta": "Δ", "lambda": "λ", "mu": "μ", "sigma": "σ", "omega": "ω", "Omega": "Ω", "phi": "φ", "rho": "ρ",
    "infty": "∞", "int": "∫", "sum": "∑", "partial": "∂", "rightarrow": "→", "to": "→", "Rightarrow": "⇒",
    "leftarrow": "←", "circ": "°", "degree": "°", "therefore": "∴", "quad": "  ", "qquad": "    ",
    "left": "", "right": "", "displaystyle": "", "limits": "",
}
_SUP = str.maketrans("0123456789+-n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ")


def delatex(t):
    t = t.replace("$$", "")
    t = re.sub(r"\$(?! )([^$\n]{1,120}?)(?<! )\$", r"\1", t)   # $3x = 15$ -> 3x = 15 (leaves "$5 and $10" alone)
    t = re.sub(r"(?<=\S)[ \t]{2,}(?=\S)", " ", t)              # stray double spaces mid-line
    if "\\" not in t:
        return t
    t = re.sub(r"\\begin\{[a-zA-Z*]+\}|\\end\{[a-zA-Z*]+\}", "", t)
    t = re.sub(r"\\\\(\[[0-9.]+[a-z]*\])?[ \t]*$", "", t, flags=re.M)   # line breaks (\\ or \\[4pt]) in aligned blocks
    t = re.sub(r"\\\[|\\\]|\\\(|\\\)|\$\$", "", t)
    t = t.replace("&=", "=").replace("&", "")  if "\\" in t and "&=" in t else t
    for _ in range(5):                                      # innermost braces first, so nesting works
        t = re.sub(r"\\(?:text|mathrm|mathbf|mathit|operatorname|boxed)\{([^{}]*)\}", r"\1", t)
        t = re.sub(r"\^\{([0-9+\-n]+)\}|\^([0-9])", lambda m: (m.group(1) or m.group(2)).translate(_SUP), t)
        t = re.sub(r"\^\{([A-Za-z])\}", r"^\1", t)          # e^{x} -> e^x
        t = re.sub(r"_\{([^{}]*)\}", r"_\1", t)
        t = re.sub(r"\\sqrt\{([^{}]*)\}", r"√(\1)", t)
        t = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", t)
        t = re.sub(r"\^\{([^{}]*)\}", r"^(\1)", t)
    t = re.sub(r"\\([a-zA-Z]+)(?![a-zA-Z])", lambda m: _SYMBOLS.get(m.group(1), m.group(0)), t)
    t = re.sub(r"\\[,;:! ]", " ", t)
    t = re.sub(r"\((\d+(?:\.\d+)?|[A-Za-z])\)/", r"\1/", t)   # (50)/(3) -> 50/3, but (2a) keeps its brackets
    t = re.sub(r"/\((\d+(?:\.\d+)?|[A-Za-z])\)", r"/\1", t)
    t = re.sub(r"(?<=\S)[ \t]{2,}(?=\S)", " ", t)
    t = re.sub(r"[ \t]+\n", "\n", t)
    return re.sub(r"\n{3,}", "\n\n", t)


def call_groq(messages, image_b64, tier):
    # The app sends its instructions as the first message of a conversation.
    # Sending them as a system message makes the model follow them more reliably.
    is_conversation = len(messages) > 1 and messages[0]["role"] == "user"
    if is_conversation:
        messages[0] = {"role": "system", "content": messages[0]["content"]}
    if image_b64:
        model = VISION_MODEL
        last = messages[-1]
        last["content"] = [
            {"type": "text", "text": last["content"]},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_b64}},
        ]
    else:
        model = MODEL_COMPLEX if tier == "complex" else MODEL

    payload = {"model": model, "messages": messages, "max_tokens": MAX_OUTPUT_TOKENS}
    if model.startswith("openai/gpt-oss"):
        payload["reasoning_effort"] = "high" if tier == "complex" else "medium"

    def send(body):
        req = urllib.request.Request(
            GROQ_URL,
            data=json.dumps(body).encode("utf-8"),
            headers={"Authorization": "Bearer " + API_KEY, "Content-Type": "application/json", "User-Agent": "unloop-server"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        data = send(payload)
    except urllib.error.HTTPError as e:
        # If this model rejects the reasoning setting, try once more without it.
        if e.code == 400 and "reasoning_effort" in payload:
            payload.pop("reasoning_effort")
            data = send(payload)
        else:
            raise

    choice = (data.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content") or ""
    text = THINK_RE.sub("", text).strip()
    if is_conversation:  # not for single prompts: those ask for JSON, where backslashes matter
        text = delatex(text)
    if not text:
        raise RuntimeError("empty_completion")
    return {"text": text, "truncated": choice.get("finish_reason") == "length"}


class Handler(BaseHTTPRequestHandler):
    server_version = "UNLOOP"

    def log_message(self, fmt, *args):
        # Log the request line only, never message contents.
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    def send_json(self, status, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            # Serve only the app page. Never serve other files (the .env holds the key).
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/ai":
            # The app checks this on load: ok=true turns on "Live AI".
            self.send_json(200, {"ok": bool(API_KEY)})
        else:
            self.send_json(404, {"code": "not_found", "message": "not found"})

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/api/ai":
            return self.send_json(404, {"code": "not_found", "message": "not found"})
        if not API_KEY:
            return self.send_json(503, {"code": "sampling_disabled", "message": "GROQ_API_KEY is not set on the server"})
        if rate_limited(self.client_address[0]):
            return self.send_json(429, {"code": "rate_limited", "message": "too many requests"})

        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY_BYTES:
            return self.send_json(413, {"code": "image_rejected" if length > MAX_BODY_BYTES else "bad_request", "message": "request too large or empty"})
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = clean_messages(body.get("messages"))
            image = body.get("image")
            if image is not None and (not isinstance(image, str) or len(image) > MAX_IMAGE_B64 or not re.fullmatch(r"[A-Za-z0-9+/=]+", image)):
                return self.send_json(400, {"code": "image_rejected", "message": "bad image"})
            tier = body.get("tier") if body.get("tier") in ("default", "complex") else "default"
        except (ValueError, BadRequest) as e:
            return self.send_json(400, {"code": "bad_request", "message": str(e)})

        try:
            result = call_groq(messages, image, tier)
            self.send_json(200, result)
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            sys.stderr.write("Groq error %s: %s\n" % (e.code, detail))
            if e.code == 429:
                self.send_json(429, {"code": "rate_limited", "message": "Groq rate limit reached"})
            elif e.code in (401, 403):
                self.send_json(502, {"code": "sampling_disabled", "message": "Groq rejected the API key"})
            elif image:
                self.send_json(502, {"code": "image_rejected", "message": "Groq could not read the photo"})
            else:
                self.send_json(502, {"code": "upstream_error", "message": "Groq error %s" % e.code})
        except RuntimeError as e:
            self.send_json(502, {"code": str(e), "message": str(e)})
        except Exception as e:  # network trouble, timeouts
            sys.stderr.write("Upstream failure: %r\n" % (e,))
            self.send_json(502, {"code": "upstream_error", "message": "could not reach Groq"})


def main():
    if not API_KEY:
        print("Warning: GROQ_API_KEY is not set. The app will run in offline mode.\n"
              "Add it to a .env file next to server.py:  GROQ_API_KEY=your-key-here")
    print("UNLOOP running at http://%s:%d  (text model: %s, photo model: %s)" % (
        "localhost" if HOST in ("127.0.0.1", "0.0.0.0") else HOST, PORT, MODEL, VISION_MODEL))
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
