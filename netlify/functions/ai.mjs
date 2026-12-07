// UNLOOP AI endpoint on Netlify: answers the app's requests to /api/ai through Groq.
// The Groq key lives in Netlify's environment variables (GROQ_API_KEY) and never reaches the browser.
// Same behaviour as server.py, which runs the app locally.
//
// Optional environment variables:
//   GROQ_MODEL          default model        (openai/gpt-oss-120b)
//   GROQ_MODEL_COMPLEX  "Think harder"       (same as GROQ_MODEL, with more reasoning)
//   GROQ_VISION_MODEL   photo questions      (qwen/qwen3.8-27b, a Groq preview model)

const GROQ_URL = "https://api.groq.com/openai/v1/chat/completions";
const env = (k, d = "") => ((typeof process !== "undefined" && process.env && process.env[k]) || d).trim();

const MAX_BODY_CHARS = 6 * 1024 * 1024;
const MAX_IMAGE_B64 = 4 * 1024 * 1024;
const MAX_MESSAGES = 30;
const MAX_MESSAGE_CHARS = 20000;
const MAX_TOTAL_CHARS = 60000;
const MAX_OUTPUT_TOKENS = 4096;
const RATE_PER_MINUTE = 20;

// Per-visitor rate limit. Netlify may run several copies of this function, so it is a soft limit.
const hits = new Map();
function rateLimited(ip) {
  const now = Date.now(), list = (hits.get(ip) || []).filter(t => now - t < 60000);
  if (list.length >= RATE_PER_MINUTE) { hits.set(ip, list); return true }
  list.push(now); hits.set(ip, list);
  if (hits.size > 5000) hits.clear();
  return false;
}

const json = (status, obj) => new Response(JSON.stringify(obj), {
  status, headers: { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" },
});

class BadRequest extends Error { }

function cleanMessages(raw) {
  if (!Array.isArray(raw) || !raw.length || raw.length > MAX_MESSAGES) throw new BadRequest(`messages must be a non-empty list of at most ${MAX_MESSAGES} turns`);
  let total = 0;
  const out = raw.map(m => {
    if (!m || !["user", "assistant"].includes(m.role) || typeof m.content !== "string") throw new BadRequest("each message needs role user/assistant and text content");
    const content = m.content.slice(0, MAX_MESSAGE_CHARS); total += content.length;
    return { role: m.role, content };
  });
  if (total > MAX_TOTAL_CHARS) throw new BadRequest("conversation too long");
  if (out[out.length - 1].role !== "user") throw new BadRequest("last message must be from the user");
  return out;
}

// Models sometimes write maths as LaTeX even when told not to. The app shows plain text,
// so turn common LaTeX into Unicode (x², √, ×, fractions as a/b).
const SYMBOLS = {
  times: "×", cdot: "·", approx: "≈", neq: "≠", ne: "≠", leq: "≤", le: "≤", geq: "≥", ge: "≥",
  pm: "±", mp: "∓", div: "÷", pi: "π", theta: "θ", alpha: "α", beta: "β", gamma: "γ", delta: "δ",
  Delta: "Δ", lambda: "λ", mu: "μ", sigma: "σ", omega: "ω", Omega: "Ω", phi: "φ", rho: "ρ",
  infty: "∞", int: "∫", sum: "∑", partial: "∂", rightarrow: "→", to: "→", Rightarrow: "⇒",
  leftarrow: "←", circ: "°", degree: "°", therefore: "∴", quad: "  ", qquad: "    ",
  left: "", right: "", displaystyle: "", limits: "",
};
const SUP = { 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹", "+": "⁺", "-": "⁻", n: "ⁿ" };
const sup = s => [...s].map(c => SUP[c] || c).join("");

export function delatex(t) {
  t = t.split("$$").join("");
  t = t.replace(/\$(?! )([^$\n]{1,120}?)(?<! )\$/g, "$1");          // $3x = 15$ -> 3x = 15 (leaves "$5 and $10" alone)
  t = t.replace(/(?<=\S)[ \t]{2,}(?=\S)/g, " ");
  if (!t.includes("\\")) return t;
  t = t.replace(/\\begin\{[a-zA-Z*]+\}|\\end\{[a-zA-Z*]+\}/g, "");
  t = t.replace(/\\\\(\[[0-9.]+[a-z]*\])?[ \t]*$/gm, "");   // line breaks (\\ or \\[4pt]) in aligned blocks
  t = t.replace(/\\\[|\\\]|\\\(|\\\)/g, "");
  if (t.includes("&=")) t = t.split("&=").join("=").split("&").join("");
  for (let i = 0; i < 5; i++) {   // innermost braces first, so nesting works
    t = t.replace(/\\(?:text|mathrm|mathbf|mathit|operatorname|boxed)\{([^{}]*)\}/g, "$1");
    t = t.replace(/\^\{([0-9+\-n]+)\}|\^([0-9])/g, (m, a, b) => sup(a || b));
    t = t.replace(/\^\{([A-Za-z])\}/g, "^$1");   // e^{x} -> e^x
    t = t.replace(/_\{([^{}]*)\}/g, "_$1");
    t = t.replace(/\\sqrt\{([^{}]*)\}/g, "√($1)");
    t = t.replace(/\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}/g, "($1)/($2)");
    t = t.replace(/\^\{([^{}]*)\}/g, "^($1)");
  }
  t = t.replace(/\\([a-zA-Z]+)(?![a-zA-Z])/g, (m, w) => (w in SYMBOLS ? SYMBOLS[w] : m));
  t = t.replace(/\\[,;:! ]/g, " ");
  t = t.replace(/\((\d+(?:\.\d+)?|[A-Za-z])\)\//g, "$1/").replace(/\/\((\d+(?:\.\d+)?|[A-Za-z])\)/g, "/$1");   // (50)/(3) -> 50/3, but (2a) keeps its brackets
  t = t.replace(/(?<=\S)[ \t]{2,}(?=\S)/g, " ");
  t = t.replace(/[ \t]+\n/g, "\n");
  return t.replace(/\n{3,}/g, "\n\n");
}

class GroqError extends Error { constructor(status, detail) { super(`Groq ${status}`); this.status = status; this.detail = detail } }

async function callGroq(messages, image, tier, key) {
  // The app sends its instructions as the first message of a conversation; send them as a system message.
  const isConversation = messages.length > 1 && messages[0].role === "user";
  if (isConversation) messages[0] = { role: "system", content: messages[0].content };

  const model = image ? env("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
    : tier === "complex" ? env("GROQ_MODEL_COMPLEX", env("GROQ_MODEL", "openai/gpt-oss-120b"))
      : env("GROQ_MODEL", "openai/gpt-oss-120b");
  if (image) {
    const last = messages[messages.length - 1];
    last.content = [{ type: "text", text: last.content }, { type: "image_url", image_url: { url: "data:image/jpeg;base64," + image } }];
  }
  const payload = { model, messages, max_tokens: MAX_OUTPUT_TOKENS };
  if (model.startsWith("openai/gpt-oss")) payload.reasoning_effort = tier === "complex" ? "high" : "medium";

  const send = async body => {
    const r = await fetch(GROQ_URL, {
      method: "POST",
      headers: { Authorization: "Bearer " + key, "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(25000),
    });
    if (!r.ok) throw new GroqError(r.status, (await r.text().catch(() => "")).slice(0, 300));
    return r.json();
  };

  let data;
  try { data = await send(payload) }
  catch (e) {
    // If this model rejects the reasoning setting, try once more without it.
    if (e instanceof GroqError && e.status === 400 && payload.reasoning_effort) { delete payload.reasoning_effort; data = await send(payload) }
    else throw e;
  }
  const choice = (data.choices || [])[0] || {};
  let text = ((choice.message || {}).content || "").replace(/<think>[\s\S]*?<\/think>\s*/g, "").trim();
  if (isConversation) text = delatex(text);   // not for single prompts: those ask for JSON, where backslashes matter
  if (!text) throw new Error("empty_completion");
  return { text, truncated: choice.finish_reason === "length" };
}

export default async (req, context) => {
  const key = env("GROQ_API_KEY");
  if (req.method === "GET") return json(200, { ok: !!key });   // the app checks this on load
  if (req.method !== "POST") return json(405, { code: "bad_request", message: "method not allowed" });
  if (!key) return json(503, { code: "sampling_disabled", message: "AI is not configured" });

  const ip = (context && context.ip) || req.headers.get("x-nf-client-connection-ip") || "unknown";
  if (rateLimited(ip)) return json(429, { code: "rate_limited", message: "too many requests" });

  let messages, image, tier;
  try {
    const raw = await req.text();
    if (!raw || raw.length > MAX_BODY_CHARS) return json(413, { code: raw ? "image_rejected" : "bad_request", message: "request too large or empty" });
    const body = JSON.parse(raw);
    messages = cleanMessages(body.messages);
    image = body.image;
    if (image != null && (typeof image !== "string" || image.length > MAX_IMAGE_B64 || !/^[A-Za-z0-9+/=]+$/.test(image)))
      return json(400, { code: "image_rejected", message: "bad image" });
    tier = body.tier === "complex" ? "complex" : "default";
  } catch (e) {
    return json(400, { code: "bad_request", message: e instanceof BadRequest ? e.message : "invalid JSON" });
  }

  try {
    return json(200, await callGroq(messages, image || null, tier, key));
  } catch (e) {
    if (e instanceof GroqError) {
      console.error("Groq error", e.status, e.detail);
      if (e.status === 429) return json(429, { code: "rate_limited", message: "busy, try again shortly" });
      if (e.status === 401 || e.status === 403) return json(502, { code: "sampling_disabled", message: "AI is not available" });
      if (image) return json(502, { code: "image_rejected", message: "could not read the photo" });
      return json(502, { code: "upstream_error", message: "AI request failed" });
    }
    if (e.message === "empty_completion") return json(502, { code: "empty_completion", message: "empty answer" });
    console.error("Upstream failure", e && e.message);
    return json(502, { code: "upstream_error", message: "AI request failed" });
  }
};

export const config = { path: "/api/ai" };
