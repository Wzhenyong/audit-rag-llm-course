"""Test the 4-bit quantized local LLM (transformers + bitsandbytes) for latency.

Usage: python scripts/test_llm.py [model_dir]
Measures: load time, tokens/s, VRAM used, simple QA.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load_model(model_dir: str):
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, trust_remote_code=True, quantization_config=cfg, device_map={"": 0}
    )
    model.eval()
    load_sec = time.time() - t0
    return tok, model, load_sec


def generate(tok, model, prompt: str, max_new_tokens: int = 256):
    messages = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    gen_sec = time.time() - t0
    n_out = out.shape[1] - inputs.input_ids.shape[1]
    ans = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return ans, gen_sec, n_out, inputs.input_ids.shape[1]


if __name__ == "__main__":
    model_dir = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "models" / "Qwen2.5-7B-Instruct")
    print("CUDA:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        torch.cuda.reset_peak_memory_stats()
    tok, model, load_sec = load_model(model_dir)
    vram_after_load = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0
    print(f"load: {load_sec:.1f}s  vram_after_load: {vram_after_load:.2f} GB")

    prompt = (
        "请阅读以下资料并回答问题，引用资料时用[S1]标注。\n"
        "[S1] 中国注册会计师审计准则第1313号——分析程序：分析程序，是指注册会计师通过分析不同财务数据之间以及财务数据与非财务数据之间的内在关系，对财务信息作出评价。\n"
        "问题：分析程序是什么？"
    )
    ans, gen_sec, n_out, n_in = generate(tok, model, prompt, 256)
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
    print(f"in_tokens={n_in} out_tokens={n_out} gen_sec={gen_sec:.1f} tok/s={n_out/max(gen_sec,0.01):.1f}")
    print(f"peak_vram={peak:.2f} GB")
    print("ANSWER:", ans[:400])
