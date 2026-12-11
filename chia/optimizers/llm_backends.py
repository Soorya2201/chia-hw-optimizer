"""Where the architecture agent's LLM runs.

    CHIA_LLM_BACKEND=ollama   (default) local Ollama server, JSON-schema constrained
    CHIA_LLM_BACKEND=hf       Hugging Face transformers on a local GPU/CPU (CARC)
    CHIA_LLM_BACKEND=anthropic  Claude API (optional, needs credentials)

CHIA_LLM_MODEL overrides the model for any backend.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

DEFAULT_MODEL = {
    "ollama": "qwen2.5:3b",
    "hf": "Qwen/Qwen2.5-7B-Instruct",
    "anthropic": "claude-opus-5-5",
}


def _extract_json(text: str) -> dict:
    """Parse the first JSON object in free text (for backends without schema decoding)."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in model output")
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(text[start:], start):
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("unterminated JSON object in model output")


class OllamaBackend:
    def __init__(self, model, seed=0):
        self.model = model
        self.seed = seed
        self.host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host

    def complete(self, system, user, schema):
        body = {
            "model": self.model, "stream": False, "format": schema,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "options": {"temperature": 0.7, "seed": self.seed, "num_ctx": 8192},
        }
        req = urllib.request.Request(f"{self.host}/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            out = json.loads(r.read())
        self.seed += 1
        usage = {"input_tokens": out.get("prompt_eval_count", 0),
                 "output_tokens": out.get("eval_count", 0)}
        return _extract_json(out["message"]["content"]), usage, self.model


class HFBackend:
    _cache = {}

    def __init__(self, model, seed=0):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.model_id = model
        self.seed = seed
        if model not in self._cache:
            tok = AutoTokenizer.from_pretrained(model)
            if torch.cuda.is_available():
                # Older GPUs (P100, V100) have no bf16: fall back to fp16 there.
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype,
                                                          device_map="auto")
            else:
                lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype="auto")
            self._cache[model] = (tok, lm)
        self.tok, self.lm = self._cache[model]

    def complete(self, system, user, schema):
        user = (user + "\n\nReply with ONLY one JSON object matching this JSON schema, "
                "no prose before or after:\n" + json.dumps(schema))
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        enc = self.tok.apply_chat_template(msgs, add_generation_prompt=True,
                                           return_tensors="pt", return_dict=True)
        ids = enc["input_ids"].to(self.lm.device)
        mask = enc["attention_mask"].to(self.lm.device)
        self.torch.manual_seed(self.seed)
        self.seed += 1
        out = self.lm.generate(input_ids=ids, attention_mask=mask, max_new_tokens=2048, do_sample=True, temperature=0.7,
                               top_p=0.95, pad_token_id=self.tok.eos_token_id)
        text = self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        usage = {"input_tokens": int(ids.shape[1]),
                 "output_tokens": int(out.shape[1] - ids.shape[1])}
        return _extract_json(text), usage, self.model_id


class AnthropicBackend:
    def __init__(self, model, seed=0):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model

    def complete(self, system, user, schema):
        resp = self.client.beta.messages.create(
            model=self.model, max_tokens=16000, system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": os.environ.get("CHIA_LLM_EFFORT", "medium"),
                           "format": {"type": "json_schema", "schema": schema}},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"LLM refused: {resp.stop_details}")
        text = next(b.text for b in resp.content if b.type == "text")
        usage = {"input_tokens": resp.usage.input_tokens,
                 "output_tokens": resp.usage.output_tokens}
        return json.loads(text), usage, resp.model


def make_backend(seed=0):
    name = os.environ.get("CHIA_LLM_BACKEND", "ollama")
    model = os.environ.get("CHIA_LLM_MODEL", DEFAULT_MODEL[name])
    cls = {"ollama": OllamaBackend, "hf": HFBackend, "anthropic": AnthropicBackend}[name]
    return cls(model, seed)
