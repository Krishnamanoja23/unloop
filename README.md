# UNLOOP (Free Multi-AI Edition)

Serves `public/index.html` (your `UNLOOP.html` app) and routes `/api/ai` across multiple free AI APIs with automatic fallback. API keys stay on the server—never in the browser HTML.

## 1. Get free AI API keys (add 1 or more)
All of these offer free tiers without a credit card:
- **Google Gemini** (`GEMINI_API_KEY`) — https://aistudio.google.com/apikey (supports text + photo questions)
- **Groq** (`GROQ_API_KEY`) — https://console.groq.com/keys (supports text + photo questions)
- **OpenRouter** (`OPENROUTER_API_KEY`) — https://openrouter.ai/keys (uses `openrouter/free`, supports text + photos)
- **Cerebras** (`CEREBRAS_API_KEY`) — https://cloud.cerebras.ai/ (text)
- **Mistral** (`MISTRAL_API_KEY`) — https://console.mistral.ai/ (text)

If you add multiple keys, UNLOOP tries them in `AI_ORDER` (`gemini,groq,openrouter,cerebras,mistral,custom`) and automatically falls back to the next provider if one hits a rate limit or fails.

## 2. Run locally (works on your PC + phones on the same Wi-Fi)
```bash
copy .env.example .env
# Paste at least one key into .env
python app.py
```
It prints both `http://localhost:8000` and your `http://<LAN-IP>:8000` Wi-Fi phone URL.

## 3. Get a free public URL for any phone anywhere
1. Push this folder to a **GitHub** repository (do **not** commit `.env`).
2. Import the repo into **Vercel** (free Hobby tier) or **Render** (free Web Service with start command `python app.py`).
3. Add your chosen API key(s) (e.g. `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`) in the host's **Environment Variables** settings.
4. Open the generated `https://...` URL on any phone.
