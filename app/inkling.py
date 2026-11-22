"""Inkling-2-Mini (Thinking Machines) adapter for the Neuron Explorer.

How Inkling differs from Gemma, and what a "neuron" means here
---------------------------------------------------------------
* Mixture of experts (MoE). Each layer's MLP is 128 small MLPs ("experts") of
  1,152 hidden units each. A router picks the 8 best experts for every token, so
  only 8 x 1,152 = 9,216 of the layer's 147,456 units run for that token.
      expert e:  h = softcap4(g) * sigmoid(g) * softcap25(u),  g = x.W_gate[e], u = x.W_up[e]
      output  =  sum over the 8 routed experts of  w_e * (W_down[e] @ h)
  A neuron in this app = one hidden unit of one expert: index = expert * 1152 + unit.
  Its activation = w_e * h (routing weight times the unit's value), 0 when its
  expert was not routed. That way "activation x W_down column" is exactly what it
  adds to the residual stream, as for Gemma.
* A looped transformer. There are 24 physical layers, but layers 6-17 run three
  times in a row (the "loop"), with each pass getting messages from the previous
  one. So the model computes through 6 + 12 x 3 + 6 = 48 *virtual* layers. This
  app numbers virtual layers 0-47; loop passes share weights but not activations.
* Block attention residuals. Instead of one running residual sum, Inkling keeps
  a "block state" every 6 layers and each layer attends over them. The logit lens
  uses the same final read-out (final_input -> norm -> lm_head) the model uses.

Fitting it on a 16 GB card
--------------------------
The checkpoint stores expert weights in NVFP4 (4-bit, 20 layers) and MXFP8
(8-bit, 4 layers): 15.7 GB. Unpacked to bf16 they'd be ~45 GB. transformers can
only keep NVFP4 packed on Blackwell GPUs (an RTX 50xx), so we load everything
except the experts normally (~4 GB, bf16) and keep the experts PACKED: the looped
layers on the GPU, the rest in pinned CPU RAM. Only the experts a token is routed to are
unpacked, on the GPU, when they run. The code below follows
transformers' own dequantisation (Inkling2LoopDequantizeExperts).
"""

from __future__ import annotations

import re
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from lab import ROOT, Lab, SparseActs
from moe import ExpertStore, PackedExperts, drop_expert_conversions, free_ram_gb, patch_no_experts, placement

MODEL_DIR = ROOT / "models" / "Inkling-2-Mini"


# ============================================================================ lab
class InklingLab(Lab):
    key = "inkling"
    display = "Inkling-2-Mini"
    pronoun = "it"
    skip_first = True       # we prepend <|begin_of_text|>
    atlas_k = 8
    default_edit_layer = 5
    key_is_neurons = False  # keys are the 2304-dim inputs of the expert block

    def __init__(self, progress=print):
        super().__init__()
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.bot = self.tok.convert_tokens_to_ids("<|begin_of_text|>")
        progress("loading attention, embeddings and routers (bf16)…")
        self.model = self._load_model()
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = next(self.model.parameters()).device
        self.text = self.model.model.language_model
        tc = self.text.config
        self.phys_layers = self.text.layers
        self.n_phys = len(self.phys_layers)
        self.loop = (tc.loop_layer_index_start, tc.loop_layer_index_end, tc.loop_num_passes)
        a, b, passes = self.loop
        self.vmap = list(range(a)) + list(range(a, b)) * passes + list(range(b, self.n_phys))
        self.vpass = [0] * a + [p for p in range(passes) for _ in range(a, b)] + [0] * (self.n_phys - b)
        self.n_layers = len(self.vmap)
        self.n_experts = tc.n_routed_experts
        self.top_k = tc.num_experts_per_tok
        self.units = tc.moe_intermediate_size
        self.d_mlp = self.n_experts * self.units
        self.d_model = tc.hidden_size
        self.unembed_w = self.model.lm_head.weight
        self.softcap = tc.final_logit_softcapping
        lt = list(tc.layer_types)
        self.layer_types = []
        for v, p in enumerate(self.vmap):
            kind = "full_attention" if lt[p] != "hybrid_sliding" else "sliding_attention"
            if a <= p < b:
                kind += f" · loop pass {self.vpass[v] + 1}"
            self.layer_types.append(kind)
        self._junk_mask()

        self._vl, self._vcount, self._rec = 0, 0, None
        self.text.register_forward_pre_hook(self._reset_counter)
        for layer in self.phys_layers:
            layer.register_forward_pre_hook(self._next_layer)
        self.stores = self._attach_experts(progress)
        self._patch: dict[int, tuple] = {}  # fact-editor rank-one patches per physical layer
        self.load_atlas()
        self.load_neuron_edits()

    # ----------------------------------------------------------------- loading
    def _load_model(self):
        import transformers.models.inkling2_loop.modeling_inkling2_loop as M
        from transformers import AutoConfig
        from transformers import Inkling2LoopForConditionalGeneration

        # 1. no expert parameters in the module tree, 2. don't unpack the checkpoint's
        # expert tensors (they become "unexpected keys"); we read them ourselves below.
        patch_no_experts(M, "Inkling2LoopExperts", "Inkling2LoopPreTrainedModel")
        drop_expert_conversions(("nkling2",))
        # 3. no NVFP4 quantizer (it needs a Blackwell GPU)
        config = AutoConfig.from_pretrained(MODEL_DIR)
        if hasattr(config, "quantization_config"):
            delattr(config, "quantization_config")
        model = Inkling2LoopForConditionalGeneration.from_pretrained(
            MODEL_DIR, config=config, dtype=torch.bfloat16, device_map={"": 0})
        model.model.vision_tower = torch.nn.Module()  # text only: free ~0.8 GB
        torch.cuda.empty_cache()
        return model

    def _attach_experts(self, progress):
        from safetensors import safe_open

        a, b, _ = self.loop
        # looped layers run 3x per token, so they get the GPU first
        order = list(range(a, b)) + [l for l in range(self.n_phys) if not a <= l < b]
        stores = [None] * self.n_phys
        path = next(MODEL_DIR.glob("model*.safetensors"))
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for n, l in enumerate(order):
                pre = f"model.llm.layers.{l}.mlp.experts."
                t = {"w13": f.get_tensor(pre + "w13_weight"), "s13": f.get_tensor(pre + "w13_weight_scale"),
                     "w2": f.get_tensor(pre + "w2_weight"), "s2": f.get_tensor(pre + "w2_weight_scale")}
                if t["w13"].dtype == torch.uint8:  # NVFP4: per-expert factor = amax / denominator
                    t["f13"] = f.get_tensor(pre + "w13_weight_amax") / f.get_tensor(pre + "w13_weight_outer_scale_denominator")
                    t["f2"] = f.get_tensor(pre + "w2_weight_amax") / f.get_tensor(pre + "w2_weight_outer_scale_denominator")
                else:
                    t["f13"] = t["f2"] = torch.ones(t["w13"].shape[0])
                est = sum(x.numel() * x.element_size() for x in t.values()) / 1e9
                place = placement(est, torch.cuda.mem_get_info()[0] / 1e9, free_ram_gb())
                progress(f"experts of layer {l} ({n + 1}/{self.n_phys}) → {place}")
                stores[l] = ExpertStore(t, self.device, place)
                self.phys_layers[l].mlp.experts = PackedExperts(self, stores[l], "softcap")
                del t
        torch.cuda.empty_cache()
        return stores

    # ------------------------------------------------------------ bookkeeping
    def _reset_counter(self, mod, args):
        self._vcount = 0

    def _next_layer(self, mod, args):
        self._vl = self._vcount
        self._vcount += 1

    # ------------------------------------------------------------------ basics
    thinking_ok = False     # replies start directly as text (thinking effort 0)
    max_probe_tokens = 512

    def clean(self, text):
        text = text.split("<|content_text|>")[-1]
        text = re.split(r"<\|(?:end_message|content_model_end_sampling|message_\w+)\|>", text)[0]
        return re.sub(r"<\|[a-z_0-9]+\|>", "", text).strip()

    def chat_ids(self, messages, thinking=False):  # thinking not supported here (see below)
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True, reasoning_effort=0)["input_ids"]
        # start the reply ourselves, as plain text: skips the (hidden) thinking block
        start = self.tok("<|message_model|><|content_text|>", add_special_tokens=False,
                         return_tensors="pt")["input_ids"]
        return torch.cat([ids, start], 1).to(self.device)

    def encode(self, text, chat, limit=None, thinking=False):
        if chat:
            ids = self.chat_ids([{"role": "user", "content": text}]).cpu()
        else:
            ids = self.tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
            ids = torch.cat([torch.tensor([[self.bot]]), ids], 1)
        return ids[:, :limit or self.max_tokens].to(self.device)

    @property
    def gen_kwargs(self):
        stop = [self.tok.convert_tokens_to_ids(t) for t in ("<|end_message|>", "<|content_model_end_sampling|>")]
        return {"eos_token_id": stop, "pad_token_id": self.tok.pad_token_id}

    def _gen(self, ids, max_new_tokens):
        out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                  max_new_tokens=max_new_tokens, do_sample=False, **self.gen_kwargs)
        return self.clean(self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False))

    def logits_from_resid(self, resid):
        h = self.text.norm(resid).to(torch.bfloat16)
        logits = (h @ self.unembed_w.T).float()
        return torch.tanh(logits / self.softcap) * self.softcap

    def _compile_neuron_edits(self):
        super()._compile_neuron_edits()
        moe: dict[int, dict] = {}  # {virtual layer: {expert: [(unit, op, value)]}}
        for vl, ops in self.perm.items():
            for idx, op, val in ops:
                e, unit = divmod(int(idx), self.units)
                moe.setdefault(vl, {}).setdefault(e, []).append((unit, op, val))
        self.perm_moe = moe

    # ---------------------------------------------------------------- capture
    @contextmanager
    def capture(self, store_acts=True, edits=None, store_resid=True):
        """Same contract as Gemma's: acts[virtual layer] and resid[virtual layer].
        Steering edits are applied inside the expert code (see moe.PackedExperts)."""
        acts, resid, handles = ({} if store_acts else None), {}, []
        parsed = {}
        for vl, items in (edits or {}).items():
            for idx, op, val in items:
                e, unit = divmod(int(idx), self.units)
                parsed.setdefault(int(vl), {}).setdefault(e, []).append((unit, op, val))
        self._rec = {"acts": acts, "edits": parsed}

        if store_resid:
            def out_hook(mod, args, kwargs, out):
                h_in, bs = args[0], args[1]
                if mod.is_block_boundary:
                    bs = torch.cat([bs, h_in.unsqueeze(-2)], dim=-2)
                r = self.text.final_input(bs, out)[0]  # what the model would read out here
                resid[self._vl] = r[0].detach()
            for layer in self.phys_layers:
                handles.append(layer.register_forward_hook(out_hook, with_kwargs=True))
        try:
            yield (acts if acts is not None else {}), resid
        finally:
            self._rec = None
            for h in handles:
                h.remove()

    def stack(self, acts):
        E = torch.stack([acts[l][0] for l in range(self.n_layers)])
        V = torch.stack([acts[l][1] for l in range(self.n_layers)])
        return SparseActs(E, V, self.n_experts)

    # ----------------------------------------------------------------- neurons
    def neuron_vectors(self, layer, idx):
        e, u = divmod(idx, self.units)
        st = self.stores[self.vmap[layer]]
        W13, W2 = st.get([e])
        g = W13[0, 2 * u].float() * st.f13[e]
        up = W13[0, 2 * u + 1].float() * st.f13[e]
        down = W2[0, :, u].float() * st.f2[e]
        return down, g, up

    def neuron_meta(self, layer, idx):
        e, u = divmod(idx, self.units)
        p = self.vmap[layer]
        same = [v for v, q in enumerate(self.vmap) if q == p and v != layer]
        st = self.stores[p]
        return {"expert": e, "unit": u, "phys_layer": p, "loop_pass": self.vpass[layer] + 1 if same else None,
                "shares_weights_with": same, "units_per_expert": self.units, "n_experts": self.n_experts,
                "storage": ("NVFP4 4-bit" if st.nvfp4 else "MXFP8 8-bit") + {"gpu": ", GPU", "pinned": ", CPU RAM", "mmap": ", SSD (memory-mapped)"}[st.place]}

    # --------------------------------------------------------------- edit sites
    # The fact editor edits a physical layer outside the loop (so the edit runs
    # exactly once per token). The "memory" it rewrites is the whole expert block:
    # key = the block's 2304-dim input, value = what the block writes. The edit
    # is a rank-one linear patch added next to the 128 experts.
    def editable_layers(self):
        a, b, _ = self.loop
        return [v for v, p in enumerate(self.vmap) if not a <= p < b]

    def edit_module(self, layer):
        return self.phys_layers[self.vmap[layer]].mlp

    def apply_rank_one(self, layer, delta, u, sign=1.0):
        p = self.vmap[layer]
        if p not in self._patch:
            P = torch.zeros(self.d_model, self.d_model, device=self.device)

            def hook(mod, args, out, P=P):
                x = args[0]
                return out + (x.float() @ P.T).to(out.dtype)
            self._patch[p] = (P, self.phys_layers[p].mlp.register_forward_hook(hook))
        self._patch[p][0].add_(sign * torch.outer(delta.to(self.device, torch.float32),
                                                  u.to(self.device, torch.float32)))

    def restore_layer(self, layer):
        p = self.vmap[layer]
        if p in self._patch:
            self._patch.pop(p)[1].remove()

    def _param_summary(self):
        dense = sum(p.numel() for p in self.text.parameters()) + self.unembed_w.numel()
        expert = self.n_phys * self.n_experts * 3 * self.d_model * self.units
        active = dense + self.n_phys * self.top_k * 3 * self.d_model * self.units
        return f"{(dense + expert) / 1e9:.1f}B total, {active / 1e9:.1f}B active per token (MoE)"

    def info(self):
        a, b, passes = self.loop
        gpu = sum(s.bytes for s in self.stores if s.on_gpu) / 1e9
        cpu = sum(s.bytes for s in self.stores if not s.on_gpu) / 1e9
        return {
            **self.base_info(), "name": MODEL_DIR.name,
            "n_heads": self.text.config.num_attention_heads,
            "n_kv_heads": self.text.config.num_key_value_heads,
            "head_dim": self.text.config.head_dim,
            "sliding_window": getattr(self.text.config, "sliding_window", None),
            "activation": "softcapped SwiGLU",
            "quant": f"experts packed NVFP4/MXFP8 ({gpu:.1f} GB on GPU, {cpu:.1f} GB in CPU RAM); rest bf16",
            "params": self._param_summary(),
            "n_experts": self.n_experts, "top_k": self.top_k, "units_per_expert": self.units,
            "phys_layers": self.n_phys, "loop": {"start": a, "end": b, "passes": passes},
            "vmap": self.vmap,
        }
