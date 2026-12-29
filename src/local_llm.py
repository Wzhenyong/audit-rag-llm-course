"""Local 4-bit LLM backend (transformers + bitsandbytes) for CPU/GPU inference.

Keeps a process-level singleton model so repeated calls share the loaded weights.
This avoids the external Ollama dependency while still giving ~18 tok/s on a
6GB+ laptop GPU with Qwen2.5-7B-Instruct (4-bit NF4).
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_LOCK = threading.Lock()
_INSTANCES: dict[str, "LocalHFLLM"] = {}


class LocalHFLLM:
    def __init__(self, model_dir: str, max_new_tokens: int = 512, temperature: float = 0.0,
                 load_4bit: bool = True, device: str | None = None):
        self.model_dir = str(model_dir)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.load_4bit = load_4bit
        self.device = device
        self.tok = None
        self.model = None
        self.load_sec = 0.0
        self._loaded = False
        self._load_lock = threading.Lock()

    # ------------------------------------------------------------ loading
    def load(self):
        if self._loaded:
            return self
        with self._load_lock:
            if self._loaded:
                return self
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            t0 = time.time()
            self.tok = AutoTokenizer.from_pretrained(self.model_dir, trust_remote_code=True)
            use_cuda = torch.cuda.is_available() and self.load_4bit
            if use_cuda:
                from transformers import BitsAndBytesConfig
                cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_dir, trust_remote_code=True, quantization_config=cfg,
                    device_map={"": 0},
                )
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_dir, trust_remote_code=True,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    device_map="auto" if torch.cuda.is_available() else None,
                )
            self.model.eval()
            self.load_sec = time.time() - t0
            self._loaded = True
            return self

    # ----------------------------------------------------------- generation
    def generate(self, prompt: str, system: str | None = None, max_new_tokens: int | None = None,
                 temperature: float | None = None) -> dict:
        self.load()
        import torch

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(text, return_tensors="pt")
        # move to model device
        try:
            dev = next(self.model.parameters()).device
            inputs = {k: v.to(dev) for k, v in inputs.items()}
        except Exception:
            pass

        n_in = int(inputs["input_ids"].shape[1])
        max_new = max_new_tokens or self.max_new_tokens
        do_sample = (temperature if temperature is not None else self.temperature) > 0
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new,
                do_sample=do_sample,
                temperature=(temperature if temperature is not None else self.temperature) if do_sample else None,
                top_p=None,
                pad_token_id=self.tok.eos_token_id,
            )
        gen_sec = time.time() - t0
        n_out = int(out.shape[1] - n_in)
        ans = self.tok.decode(out[0][n_in:], skip_special_tokens=True)
        return {
            "text": ans,
            "gen_sec": gen_sec,
            "prompt_tokens": n_in,
            "completion_tokens": n_out,
            "load_sec": self.load_sec,
        }


def get_local_llm(model_dir: str, **kwargs) -> LocalHFLLM:
    key = str(model_dir)
    with _LOCK:
        if key not in _INSTANCES:
            _INSTANCES[key] = LocalHFLLM(key, **kwargs)
        return _INSTANCES[key]
