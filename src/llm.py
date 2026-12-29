"""LLM client abstraction: Ollama (local) or OpenAI-compatible API.

No hard dependency: uses stdlib urllib so it works without extra packages.
The backend is selected by config.LLM_BACKEND ('ollama' | 'openai_compatible').
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .config import (
    API_BASE_URL,
    API_KEY,
    API_MODEL,
    LLM_BACKEND,
    LLM_MAX_TOKENS,
    LLM_MODEL,
    LLM_TEMPERATURE,
    OLLAMA_BASE_URL,
)


@dataclass
class LLMResult:
    text: str
    model: str
    latency_sec: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error


class LLMClient:
    def __init__(self, backend: str | None = None, model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, temperature: float | None = None, max_tokens: int | None = None,
                 timeout: int = 300):
        self.backend = backend or LLM_BACKEND
        self.model = model or (API_MODEL if self.backend == "openai_compatible" else LLM_MODEL)
        self.base_url = (base_url or (API_BASE_URL if self.backend == "openai_compatible" else OLLAMA_BASE_URL)).rstrip("/")
        self.api_key = api_key if api_key is not None else API_KEY
        self.temperature = LLM_TEMPERATURE if temperature is None else temperature
        self.max_tokens = LLM_MAX_TOKENS if max_tokens is None else max_tokens
        self.timeout = timeout

    def complete(self, prompt: str, system: str | None = None, temperature: float | None = None,
                 max_tokens: int | None = None) -> LLMResult:
        t0 = time.time()
        if self.backend == "none":
            return LLMResult("", self.model, 0.0, error="LLM disabled")
        if self.backend == "ollama":
            return self._ollama(prompt, system, temperature, max_tokens, t0)
        if self.backend == "openai_compatible":
            return self._openai(prompt, system, temperature, max_tokens, t0)
        if self.backend == "local_hf":
            return self._local_hf(prompt, system, temperature, max_tokens, t0)
        return LLMResult("", self.model, time.time() - t0, error=f"unknown backend {self.backend}")

    # -------------------------------------------------------- local transformers
    def _local_hf(self, prompt, system, temperature, max_tokens, t0) -> LLMResult:
        try:
            from .local_llm import get_local_llm
            from .config import ROOT
            model_dir = self.model
            p = Path(model_dir)
            if not p.is_absolute():
                p = ROOT / model_dir
            llm = get_local_llm(
                str(p),
                max_new_tokens=max_tokens or self.max_tokens,
                temperature=self.temperature if temperature is None else temperature,
            )
            res = llm.generate(prompt, system=system, max_new_tokens=max_tokens or self.max_tokens,
                               temperature=self.temperature if temperature is None else temperature)
            return LLMResult(
                text=res["text"], model=str(p.name), latency_sec=res["gen_sec"],
                prompt_tokens=res.get("prompt_tokens", 0), completion_tokens=res.get("completion_tokens", 0),
            )
        except Exception as e:  # noqa: BLE001
            return LLMResult("", self.model, time.time() - t0, error=f"{type(e).__name__}: {e}")

    # ---------------------------------------------------------------- ollama
    def _ollama(self, prompt, system, temperature, max_tokens, t0) -> LLMResult:
        url = f"{self.base_url}/api/chat"
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature if temperature is None else temperature,
                "num_predict": max_tokens or self.max_tokens,
                "num_ctx": 8192,
            },
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                body = json.loads(r.read().decode("utf-8"))
            text = (body.get("message") or {}).get("content", "")
            pt = int(body.get("prompt_eval_count") or 0)
            ct = int(body.get("eval_count") or 0)
            return LLMResult(text=text, model=self.model, latency_sec=time.time() - t0,
                             prompt_tokens=pt, completion_tokens=ct)
        except Exception as e:  # noqa: BLE001
            return LLMResult("", self.model, time.time() - t0, error=f"{type(e).__name__}: {e}")

    # ------------------------------------------------------------ openai api
    def _openai(self, prompt, system, temperature, max_tokens, t0) -> LLMResult:
        url = f"{self.base_url}/chat/completions"
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                body = json.loads(r.read().decode("utf-8"))
            text = body["choices"][0]["message"]["content"]
            usage = body.get("usage", {})
            return LLMResult(text=text, model=self.model, latency_sec=time.time() - t0,
                             prompt_tokens=int(usage.get("prompt_tokens", 0)),
                             completion_tokens=int(usage.get("completion_tokens", 0)))
        except Exception as e:  # noqa: BLE001
            return LLMResult("", self.model, time.time() - t0, error=f"{type(e).__name__}: {e}")

    # ------------------------------------------------------------ availability
    def healthy(self) -> bool:
        if self.backend == "ollama":
            try:
                r = urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=5)
                return r.status == 200
            except Exception:
                return False
        if self.backend == "openai_compatible":
            return bool(self.base_url and self.api_key and self.model)
        return False

    def list_models(self) -> list[str]:
        if self.backend == "ollama":
            try:
                with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=8) as r:
                    body = json.loads(r.read().decode("utf-8"))
                return [m.get("name", "") for m in body.get("models", [])]
            except Exception:
                return []
        return [self.model] if self.model else []


__all__ = ["LLMClient", "LLMResult"]
