"""
Wrapper around the LLM. Two providers are supported, picked in config/settings.py:

  - "huggingface": the Hugging Face Inference API. Needs a token in the HF_TOKEN
    environment variable. Works with open-source instruct models such as Qwen, Llama,
    Mistral, or Phi.
  - "ollama": a local model served by Ollama. No API key, fully offline.

Everything else in the project only calls ask_raw(), so switching provider in settings
changes nothing downstream.

Set the token once:   export HF_TOKEN="hf_..."
Health check:         python -m src.llm
"""

import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config.settings import (
    LLM_PROVIDER, LLM_TEMPERATURE as TEMPERATURE, LLM_NUM_CTX as NUM_CTX,
    HF_MODEL, OLLAMA_MODEL,
)

# Hugging Face OpenAI-compatible router. It auto-selects a live backend for the model,
# so we don't depend on the old serverless endpoint (which can be cold and hang).
HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"
HF_TIMEOUT = 60   # seconds — fail fast instead of hanging the dashboard

_ollama_cache = {}


class LLMError(RuntimeError):
    """The language model could not be reached or did not answer."""


def _hf_token():
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not token:
        raise RuntimeError(
            "No Hugging Face token found. Put one in the .env file:  HF_TOKEN=hf_...\n"
            "(create a free token at https://huggingface.co/settings/tokens)"
        )
    return token


def _get_ollama(temperature):
    if temperature not in _ollama_cache:
        from langchain_ollama import ChatOllama
        _ollama_cache[temperature] = ChatOllama(
            model=OLLAMA_MODEL, temperature=temperature, num_ctx=NUM_CTX
        )
    return _ollama_cache[temperature]


def ask_raw(prompt, temperature=TEMPERATURE):
    """Plain string in, string out. Used by the agent, the judges, and the analysers.
    temperature=0 gives deterministic output for format-strict extraction.
    Any provider failure is raised as LLMError, so callers have one error to handle."""
    try:
        return _call_provider(prompt, temperature)
    except Exception as e:
        raise LLMError(f"{LLM_PROVIDER} call failed: {e}") from e


def _call_provider(prompt, temperature):
    if LLM_PROVIDER == "huggingface":
        import requests
        resp = requests.post(
            HF_ROUTER_URL,
            headers={"Authorization": f"Bearer {_hf_token()}"},
            json={
                "model": HF_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                # HF rejects exactly 0.0, so nudge it up; temperature=0 callers still work
                "temperature": max(float(temperature), 0.01),
                "max_tokens": 1200,   # headroom so multi-item replies aren't cut off
            },
            timeout=HF_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    # local Ollama path
    resp = _get_ollama(temperature).invoke(prompt)
    return (resp.content if hasattr(resp, "content") else str(resp)).strip()


def health_check():
    """Verify the configured provider is reachable and can generate."""
    print(f"[provider] {LLM_PROVIDER}")
    if LLM_PROVIDER == "huggingface":
        if not (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")):
            print("[X] HF_TOKEN not set.  fix: export HF_TOKEN=hf_...")
            return False
        try:
            out = ask_raw("Reply with exactly one word: OK")
            print(f"[ok] Hugging Face model '{HF_MODEL}' ready -> {out[:40]}")
            return True
        except Exception as e:
            print(f"[X] HF call failed: {e}")
            print("    try another HF_MODEL in config/settings.py, or set LLM_PROVIDER='ollama'")
            return False

    # ollama
    import requests
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=3)
        tags = [m["name"] for m in r.json().get("models", [])]
    except Exception:
        print("[X] Ollama not reachable. fix: brew services start ollama")
        return False
    if not any(OLLAMA_MODEL in t for t in tags):
        print(f"[X] model '{OLLAMA_MODEL}' not pulled. fix: ollama pull {OLLAMA_MODEL}")
        return False
    out = ask_raw("Reply with exactly one word: OK")
    print(f"[ok] Ollama model '{OLLAMA_MODEL}' ready -> {out[:40]}")
    return True


if __name__ == "__main__":
    ok = health_check()
    sys.exit(0 if ok else 1)
