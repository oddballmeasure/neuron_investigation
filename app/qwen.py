"""Qwen3.5-9B (Alibaba Qwen team) adapter for the Neuron Explorer.

What's special about Qwen3.5
----------------------------
* Hybrid attention. 3 of every 4 layers use *Gated DeltaNet* linear attention:
  each head keeps a fixed-size memory matrix that it updates token by token
  (decay gate + delta rule) instead of looking back at every earlier token.
  Every 4th layer (3, 7, ..., 31) is ordinary full attention with an output gate.
* Dense MLP like Gemma: 32 layers x 12,288 SwiGLU neurons,
      a = silu(x @ W_gate[i]) * (x @ W_up[i]),   out = sum_i a_i * W_down[:, i]
  so the Gemma adapter (4-bit NF4 loading, hooks on down_proj, rank-one edits of
  W_down) works unchanged; this file only handles Qwen's tokens and chat format.
* No <bos> token of its own: like most interpretability tooling we put
  <|endoftext|> in front of raw text so position 0 is a fixed attention sink.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import torch

from gemma import GemmaLab
from lab import ROOT

MODEL_DIR = Path(os.environ.get("QWEN_DIR") or ROOT / "models" / "Qwen3.5-9B")


class QwenLab(GemmaLab):
    key = "qwen"
    display = "Qwen3.5 9B"
    pronoun = "it"
    default_edit_layer = 8
    model_dir = MODEL_DIR
    params_text = "9B dense (+ small vision encoder, unused here)"

    def __init__(self):
        super().__init__()
        self.layer_types = [("full_attention" if t == "full_attention" else "linear_attention (Gated DeltaNet)")
                            for t in self.layer_types]
        self.sink = self.tok.convert_tokens_to_ids("<|endoftext|>")
        self.stop = [i for i in {self.tok.convert_tokens_to_ids("<|im_end|>"), self.sink,
                                 self.cfg("eos_token_id", None)} if isinstance(i, int)]

    def _find_layers(self):
        best = None
        for name, mod in self.model.named_modules():
            if (isinstance(mod, torch.nn.ModuleList) and len(mod) and hasattr(mod[0], "mlp")
                    and "visual" not in name and "mtp" not in name):
                if best is None or len(mod) > len(best):
                    best = mod
        return best

    def clean(self, text):
        text = text.split("</think>")[-1]
        text = re.split(r"<\|im_end\|>|<\|endoftext\|>", text)[0]
        return re.sub(r"<\|[a-z_]+\|>", "", text).strip()

    marks = {"<think>": ("thought", "</think>"),
             "<tool_call>": ("tool_call", "</tool_call>"),
             "<tool_response>": ("tool_response", "</tool_response>")}

    def chat_ids(self, messages, thinking=False):
        return self.tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=thinking,
                                            return_tensors="pt", return_dict=True)["input_ids"].to(self.device)

    def encode(self, text, chat, limit=None, thinking=False):
        if chat:
            ids = self.chat_ids([{"role": "user", "content": text}], thinking=thinking).cpu()
        else:
            ids = self.tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
        if ids.shape[1] == 0 or ids[0, 0].item() != self.sink:
            ids = torch.cat([torch.tensor([[self.sink]]), ids], dim=1)
        return ids[:, :limit or self.max_tokens].to(self.device)

    @property
    def gen_kwargs(self):
        return {"eos_token_id": self.stop, "pad_token_id": self.sink}

    def _gen(self, ids, max_new_tokens):
        out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                  max_new_tokens=max_new_tokens, do_sample=False, **self.gen_kwargs)
        return self.clean(self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False))

    def info(self):
        return {**super().info(), "sliding_window": None,
                "n_linear_heads": self.cfg("linear_num_value_heads", None)}
