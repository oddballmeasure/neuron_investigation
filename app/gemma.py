"""Gemma 4 12B adapter for the Neuron Explorer.

Vocabulary (the "Learn" tab has the long version):

* residual stream  - the 3840-dim vector each token carries from layer to layer.
* MLP neuron       - one of the 15,360 hidden units inside a layer's feed-forward
                     block. Gemma uses a *gated* MLP:

                        a = gelu(x @ W_gate[i]) * (x @ W_up[i])     <- the neuron's activation
                        out = sum_i a_i * W_down[:, i]              <- what it writes back

                     So every neuron has an "input direction" (rows of W_gate/W_up:
                     what it reads) and an "output direction" (column of W_down: what
                     it writes into the residual stream).
* logit lens       - pushing an intermediate residual vector straight through the
                     final norm + unembedding to see what the model "would predict"
                     if it stopped at that layer.
"""

from __future__ import annotations

import os
import re
from contextlib import contextmanager

import torch

import device as hw
from lab import ROOT, DenseActs, Lab, apply_ops

MODEL_DIR = ROOT / "models" / "gemma-4-12B-it"
if os.environ.get("GEMMA_DIR"):
    from pathlib import Path
    MODEL_DIR = Path(os.environ["GEMMA_DIR"])


def clean_reply(text: str) -> str:
    """Gemma 4 may write hidden 'thinking' before a <channel|> marker and then the
    real answer. Keep only the final answer and drop control tokens.
    (Pass text decoded WITH special tokens so the marker is visible.)"""
    text = text.split("<channel|>")[-1]
    text = re.sub(r"<\|?[a-z_]+\|?>", "", text).strip()
    if text.startswith("thought"):
        text = text[len("thought"):].lstrip()
    return text


class EditedLinear(torch.nn.Module):
    """Full-precision stand-in for a quantised down_proj (4-bit rounding would erase a precise edit)."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = torch.nn.Parameter(weight.float().contiguous(), requires_grad=False)
        self.out_features, self.in_features = weight.shape

    def forward(self, x):
        return (x.float() @ self.weight.T).to(x.dtype)


class GemmaLab(Lab):
    key = "gemma"
    display = "Gemma 4 12B"
    pronoun = "she"
    default_edit_layer = 16
    model_dir = MODEL_DIR
    params_text = "12B dense"

    def __init__(self):
        super().__init__()
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(self.model_dir)
        quant = None
        if hw.QUANT_4BIT:  # NVIDIA: 4-bit NF4. Mac / CPU: plain bfloat16 (bitsandbytes is CUDA-only)
            from transformers import BitsAndBytesConfig
            quant = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            )
        self.model = self._load(quant)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = next(self.model.parameters()).device

        self.layers = self._find_layers()
        self.mlps = [layer.mlp for layer in self.layers]
        self.n_layers = len(self.layers)
        self.d_mlp = self.mlps[0].down_proj.in_features
        self.d_model = self.mlps[0].down_proj.out_features
        self.final_norm = self._find_final_norm()
        self.unembed_w = self.model.get_output_embeddings().weight  # [vocab, d_model]
        self.softcap = self.cfg("final_logit_softcapping", None)
        self.layer_types = list(self.cfg("layer_types", ["?"] * self.n_layers))
        self._junk_mask()
        self._w_cache: dict[tuple[int, str], torch.Tensor] = {}
        self._orig_down: dict[int, torch.nn.Module] = {}
        self._perm_handles = []
        self.load_atlas()
        self.load_neuron_edits()
        self._attach_perm_hooks()

    def _attach_perm_hooks(self):
        """Permanent neuron edits: a pre-hook on every down_proj (re-attached whenever a fact
        edit swaps a down_proj module). It runs before any capture() hook, so the probe and
        the inspector show the edited activations."""
        for h in self._perm_handles:
            h.remove()
        self._perm_handles = []
        for li, mlp in enumerate(self.mlps):
            def hook(mod, args, li=li):
                ops = self.perm.get(li)
                if not ops or self.perm_off:
                    return None
                a = args[0].clone()
                apply_ops(a, ops)
                return (a,) + tuple(args[1:])
            self._perm_handles.append(mlp.down_proj.register_forward_pre_hook(hook))

    # ------------------------------------------------------------------ loading
    def _load(self, quant):
        import transformers

        errors = []
        for name in ("AutoModelForImageTextToText", "Gemma4UnifiedForConditionalGeneration"):
            cls = getattr(transformers, name, None)
            if cls is None:
                continue
            try:
                kw = {"quantization_config": quant} if quant is not None else {}
                return cls.from_pretrained(self.model_dir, device_map=hw.device_map(), dtype=torch.bfloat16, **kw)
            except Exception as e:  # noqa: BLE001
                errors.append(f"{name}: {e}")
        raise RuntimeError("Could not load model:\n" + "\n".join(errors))

    def cfg(self, key, default=None):
        try:
            cfg = self.model.config
            return getattr(getattr(cfg, "text_config", cfg), key, default)
        except Exception:  # noqa: BLE001  (per-layer "heterogeneous" attrs raise)
            return default

    def _find_layers(self):
        best = None
        for name, mod in self.model.named_modules():
            if isinstance(mod, torch.nn.ModuleList) and len(mod) > 0 and hasattr(mod[0], "mlp"):
                if "vision" in name or "audio" in name:
                    continue
                if best is None or len(mod) > len(best):
                    best = mod
        if best is None:
            raise RuntimeError("could not find decoder layers")
        return best

    def _find_final_norm(self):
        for name, mod in self.model.named_modules():
            if name.endswith("language_model.norm") or name == "model.norm" or name.endswith("text_model.norm"):
                return mod
        return [m for n, m in self.model.named_modules() if n.split(".")[-1] == "norm"][-1]

    # ----------------------------------------------------------------- helpers
    def weight(self, layer: int, which: str) -> torch.Tensor:
        """Dequantised bf16 weight of gate_proj / up_proj / down_proj (small cache)."""
        key = (layer, which)
        if key not in self._w_cache:
            w = getattr(self.mlps[layer], which).weight
            if hasattr(w, "quant_state") and w.quant_state is not None:
                import bitsandbytes.functional as bnbf
                w = bnbf.dequantize_4bit(w.data, w.quant_state)
            w = w.to(torch.bfloat16)
            if len(self._w_cache) >= 6:
                self._w_cache.pop(next(iter(self._w_cache)))
            self._w_cache[key] = w
        return self._w_cache[key]

    def neuron_vectors(self, layer, idx):
        return (self.weight(layer, "down_proj")[:, idx], self.weight(layer, "gate_proj")[idx],
                self.weight(layer, "up_proj")[idx])

    def logits_from_resid(self, resid):
        h = self.final_norm(resid.to(torch.bfloat16))
        logits = (h @ self.unembed_w.T).float()
        if self.softcap:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        return logits

    def clean(self, text):
        return clean_reply(text)

    # Gemma 4's hidden sections. With thinking off, the chat template pre-fills an
    # EMPTY thought channel ("<|channel>thought\n<channel|>") so the model answers
    # straight away; with thinking on, a "<|think|>" system turn asks it to reason first.
    marks = {"<|channel>": ("thought", "<channel|>"),
             "<|tool_call>": ("tool_call", "<tool_call|>"),
             "<|tool_response>": ("tool_response", "<tool_response|>")}

    def chat_ids(self, messages, thinking=False):
        return self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                            return_dict=True, enable_thinking=thinking)["input_ids"].to(self.device)

    def encode(self, text: str, chat: bool, limit: int | None = None, thinking: bool = False) -> torch.Tensor:
        if chat:
            ids = self.chat_ids([{"role": "user", "content": text}], thinking=thinking).cpu()
        else:  # control tokens typed as text (<|turn>, <|channel>…) become the real tokens
            ids = self.tok(text, return_tensors="pt")["input_ids"]
        bos = self.tok.bos_token_id
        if bos is not None and (ids.shape[1] == 0 or ids[0, 0].item() != bos):
            ids = torch.cat([torch.tensor([[bos]]), ids], dim=1)  # Gemma needs <bos> first
        while bos is not None and ids.shape[1] > 1 and ids[0, 1].item() == bos:
            ids = ids[:, 1:]  # pasted transcript already starts with <bos>
        return ids[:, :limit or self.max_tokens].to(self.device)

    @contextmanager
    def capture(self, store_acts: bool = True, edits: dict | None = None, store_resid: bool = True):
        """Hook every MLP: record neuron activations (input of down_proj) and the
        residual stream after each layer.

        `edits` = {layer: [(idx, op, value), ...]} rewrites neurons on the fly:
            op "scale": a *= value     (x0 = ablate, x10 = amplify; does nothing if a ~ 0)
            op "add":   a += value     (nudge it up/down regardless of input)
            op "set":   a  = value     (clamp: force the neuron "on" at a fixed level)
        The edit applies at every token position, including tokens being generated."""
        acts, resid, handles = {}, {}, []
        edits = {int(k): v for k, v in (edits or {}).items()}

        for li, mlp in enumerate(self.mlps):
            def pre_hook(mod, args, li=li):
                a = args[0]
                if li in edits:
                    a = a.clone()
                    for idx, op, val in edits[li]:
                        if op == "scale":
                            a[..., idx] *= val
                        elif op == "add":
                            a[..., idx] += val
                        else:
                            a[..., idx] = val
                if store_acts:
                    acts[li] = a[0].detach()
                if li in edits:
                    return (a,) + tuple(args[1:])
            handles.append(mlp.down_proj.register_forward_pre_hook(pre_hook))

            if store_resid:
                def out_hook(mod, args, out, li=li):
                    h = out[0] if isinstance(out, tuple) else out
                    resid[li] = h[0].detach()
                handles.append(self.layers[li].register_forward_hook(out_hook))
        try:
            yield acts, resid
        finally:
            for h in handles:
                h.remove()

    def stack(self, acts):
        return DenseActs(torch.stack([acts[l] for l in range(self.n_layers)]))

    # ------------------------------------------------------------- edit sites
    def edit_module(self, layer):
        return self.mlps[layer].down_proj

    def apply_rank_one(self, layer, delta, u, sign=1.0):
        mlp = self.mlps[layer]
        if not isinstance(mlp.down_proj, EditedLinear):
            self._orig_down[layer] = mlp.down_proj
            mlp.down_proj = EditedLinear(self.weight(layer, "down_proj"))
            self._attach_perm_hooks()
        lin = mlp.down_proj
        lin.weight.data.add_(sign * torch.outer(delta.to(lin.weight.device, torch.float32),
                                                u.to(lin.weight.device, torch.float32)))
        self._w_cache.pop((layer, "down_proj"), None)

    def restore_layer(self, layer):
        if layer in self._orig_down:
            self.mlps[layer].down_proj = self._orig_down.pop(layer)
            self._w_cache.pop((layer, "down_proj"), None)
            self._attach_perm_hooks()

    def info(self):
        return {
            **self.base_info(), "name": self.model_dir.name,
            "n_heads": self.cfg("num_attention_heads", None),
            "n_kv_heads": self.cfg("num_key_value_heads", None),
            "head_dim": self.cfg("head_dim", None),
            "sliding_window": self.cfg("sliding_window", None),
            "activation": self.cfg("hidden_activation", None) or self.cfg("hidden_act", None),
            "quant": hw.quant_text(), "params": self.params_text,
        }
