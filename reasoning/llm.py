"""Local LLM via Ollama's HTTP API (no data leaves the machine).

If Ollama is not running, generate() raises LLMUnavailable; the pipeline then falls back to an
extractive answer (best evidence sentences), so the system still works and says so.
"""
from __future__ import annotations

import time

import requests

URL = "http://localhost:11434"


class LLMUnavailable(RuntimeError):
    pass


def available(model: str) -> bool:
    try:
        tags = requests.get(f"{URL}/api/tags", timeout=3).json()
        names = {m["name"] for m in tags.get("models", [])}
        return model in names or f"{model}:latest" in names
    except Exception:
        return False


def generate(prompt: str, model: str, num_ctx: int = 4096, max_tokens: int = 300, system: str | None = None) -> dict:
    body = {"model": model, "prompt": prompt, "stream": False,
            "options": {"temperature": 0, "seed": 42, "num_ctx": num_ctx, "num_predict": max_tokens,
                        "repeat_penalty": 1.15}}
    if system:
        body["system"] = system
    t0 = time.time()
    try:
        r = requests.post(f"{URL}/api/generate", json=body, timeout=600)
        r.raise_for_status()
    except Exception as e:
        raise LLMUnavailable(f"Ollama not reachable or model '{model}' missing ({e}). "
                             f"Start Ollama and run: ollama pull {model}")
    j = r.json()
    return {"text": j.get("response", "").strip(), "seconds": round(time.time() - t0, 2),
            "prompt_tokens": j.get("prompt_eval_count"), "output_tokens": j.get("eval_count")}
