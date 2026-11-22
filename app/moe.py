"""Packed mixture-of-experts engine (used by Inkling; written to be reusable by other MoE models).

Big MoE models don't fit on a 16 GB GPU even at 4 bits, but each token only uses
8 of their 128-256 experts per layer. So we keep every layer's experts PACKED
(4-bit NVFP4 or 8-bit MXFP8, ~0.56 bytes per weight) in one of three places:

    "gpu"    - VRAM (fastest; used first, and for the layers that run most often)
    "pinned" - page-locked CPU RAM (fast copies to the GPU)
    "mmap"   - a file on the SSD, paged in by the OS on demand (slowest, but
               needs no RAM of its own)

and unpack only the experts the router picked, on the GPU, right before they run.

Packed format (the one Inkling ships in):
    w13  uint8 [E, 2U, H/2]  gate/up rows INTERLEAVED (row 2u = gate u, 2u+1 = up u),
                              two 4-bit E2M1 codes per byte, even element in the low nibble
    s13  fp8   [E, 2U, H/16] one e4m3 scale per 16 values
    w2   uint8 [E, H, U/2],  s2 fp8 [E, H, U/16]
    f13, f2 fp32 [E]         per-expert factor: value = E2M1 * block scale * factor
or MXFP8 (Inkling's last 4 layers): fp8 values, one power-of-two scale (uint8, 2^(s-127)) per 32.

Neuron = one hidden unit of one expert, activation = routing weight x unit value
(0 when the expert wasn't routed), so activation x W_down column is exactly what it
adds to the residual stream.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


class ExpertStore:
    """The packed weights of one layer's experts. `tensors` maps w13/s13/w2/s2/f13/f2
    to CPU tensors (possibly memory-mapped); `place` is "gpu", "pinned" or "mmap"."""

    def __init__(self, tensors: dict, device, place: str):
        self.device, self.place = device, place
        self.on_gpu = place == "gpu"

        def put(t):
            if place == "gpu":
                return t.to(device)
            if place == "pinned":
                try:
                    return t.pin_memory()
                except RuntimeError:
                    return t.clone()
            return t  # mmap: leave it on disk

        self.nvfp4 = tensors["w13"].dtype == torch.uint8
        fix = (lambda s: s.view(torch.float8_e4m3fn) if self.nvfp4 and s.dtype == torch.uint8 else s)
        self.w13, self.s13 = put(tensors["w13"]), put(fix(tensors["s13"]))
        self.w2, self.s2 = put(tensors["w2"]), put(fix(tensors["s2"]))
        self.f13 = tensors["f13"].float().to(device)
        self.f2 = tensors["f2"].float().to(device)
        self.n_experts = self.w13.shape[0]
        if self.nvfp4:
            lut = torch.tensor(E2M1)
            b = torch.arange(256)
            self.lut = torch.stack((lut[b & 0xF], lut[b >> 4]), -1).to(device, torch.bfloat16)  # [256, 2]
        self.bytes = sum(t.numel() * t.element_size() for t in (self.w13, self.s13, self.w2, self.s2))

    def _fetch(self, t, experts):
        if self.on_gpu:
            return t[experts]
        out = torch.empty((len(experts),) + tuple(t.shape[1:]), dtype=t.dtype, device=self.device)
        for j, e in enumerate(experts):
            out[j].copy_(t[e], non_blocking=self.place == "pinned")
        return out

    def _deq(self, w, s):
        """Packed [n, R, C'] + block scales -> bf16 [n, R, C] (still missing the per-expert factor)."""
        if self.nvfp4:
            v = F.embedding(w.int(), self.lut)  # byte -> its 2 E2M1 values: [n, R, C/2, 2]
            v = v.view(*s.shape, 16) * s.to(torch.bfloat16)[..., None]
        else:
            v = w.to(torch.bfloat16).view(*s.shape, 32)
            v = v * torch.exp2(s.float() - 127).to(torch.bfloat16)[..., None]  # 2^k: exact in bf16
        return v.reshape(w.shape[0], w.shape[1], -1)

    def get(self, experts):
        """bf16 W13 [n, 2U, H] (gate/up rows interleaved) and W2 [n, H, U]."""
        W13 = self._deq(self._fetch(self.w13, experts), self._fetch(self.s13, experts))
        W2 = self._deq(self._fetch(self.w2, experts), self._fetch(self.s2, experts))
        return W13, W2


# ------------------------------------------------------------------ activations
def act_forward(gu: torch.Tensor, kind: str) -> torch.Tensor:
    g, u = gu[:, 0::2], gu[:, 1::2]
    if kind == "softcap":  # Inkling: softcap4(g) * sigmoid(g) * softcap25(u)
        return (4.0 * torch.tanh(g / 4.0)) * torch.sigmoid(g) * (25.0 * torch.tanh(u / 25.0))
    return F.silu(g) * u   # SwiGLU (DeepSeek, Qwen-MoE, Llama...)


def act_backward(gu: torch.Tensor, dh: torch.Tensor, kind: str) -> torch.Tensor:
    """d(loss)/d(gu) given d(loss)/dh, interleaved like gu."""
    g, u = gu[:, 0::2], gu[:, 1::2]
    sg = torch.sigmoid(g)
    if kind == "softcap":
        tg, tu = torch.tanh(g / 4.0), torch.tanh(u / 25.0)
        cg, cu = 4.0 * tg, 25.0 * tu
        dg = dh * cu * ((1 - tg * tg) * sg + cg * sg * (1 - sg))
        du = dh * cg * sg * (1 - tu * tu)
    else:
        dg = dh * u * sg * (1 + g * (1 - sg))
        du = dh * g * sg
    dgu = torch.empty_like(gu)
    dgu[:, 0::2], dgu[:, 1::2] = dg, du
    return dgu


class _ExpertFn(torch.autograd.Function):
    """One expert on its tokens, differentiable w.r.t. the input and routing weight
    WITHOUT keeping the unpacked weights for the backward pass (they are unpacked
    again instead). Used only when gradients are on (the fact editor)."""

    @staticmethod
    def forward(ctx, x, w, W13, W2, store, e, kind):
        f13, f2 = store.f13[e], store.f2[e]
        gu = (x @ W13.T).float() * f13
        a = act_forward(gu, kind) * w[:, None]
        y = (a.to(torch.bfloat16) @ W2.T).float() * f2
        ctx.save_for_backward(x, w)
        ctx.store, ctx.e, ctx.kind = store, e, kind
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        store, e, kind = ctx.store, ctx.e, ctx.kind
        W13, W2 = store.get([e])
        W13, W2 = W13[0], W2[0]
        f13, f2 = store.f13[e], store.f2[e]
        gu = (x @ W13.T).float() * f13
        h = act_forward(gu, kind)
        da = ((dy * f2).to(torch.bfloat16) @ W2).float()  # [n, U]
        dw = (da * h).sum(-1)
        dgu = act_backward(gu, da * w[:, None], kind)
        dx = ((dgu * f13).to(torch.bfloat16) @ W13).to(x.dtype)
        return dx, dw, None, None, None, None, None


class PackedExperts(torch.nn.Module):
    """Drop-in replacement for a transformers `*Experts` module
    (forward(hidden [T, H], top_k_index [T, k], top_k_weights [T, k]) -> [T, H])
    that runs on packed weights and reports to the lab:
        lab._vl   current (virtual) layer index
        lab._rec  None, or {"acts": dict|None, "edits": {layer: {expert: [(unit, op, val)]}}}
    """

    CHUNK = 16  # experts unpacked at once

    def __init__(self, lab, store: ExpertStore, kind: str):
        super().__init__()
        self.lab, self.store, self.kind = lab, store, kind

    def forward(self, hidden, top_k_index, top_k_weights):
        lab, st, kind = self.lab, self.store, self.kind
        vl, rec = lab._vl, lab._rec
        T, U = hidden.shape[0], lab.units
        out = torch.zeros(T, hidden.shape[1], device=hidden.device, dtype=torch.float32)
        edits = rec["edits"].get(vl, {}) if rec else {}
        perm = None if lab.perm_off else getattr(lab, "perm_moe", {}).get(vl)
        if perm:  # permanent neuron edits first, then this request's steering edits
            edits = {e: perm.get(e, []) + edits.get(e, []) for e in set(perm) | set(edits)}
        record = rec is not None and rec["acts"] is not None
        V = torch.zeros(T, top_k_index.shape[1], U, device=hidden.device, dtype=torch.bfloat16) if record else None
        grad = torch.is_grad_enabled()

        def apply_edits(a, e, rows=slice(None)):
            for unit, op, val in edits.get(e, ()):
                if op == "scale":
                    a[rows, unit] *= val
                elif op == "add":
                    a[rows, unit] += val
                else:
                    a[rows, unit] = val

        if T == 1 and not grad:  # generating: one token, k experts -> batched matmuls
            idx = top_k_index[0]
            W13, W2 = st.get(idx if st.on_gpu else idx.tolist())
            gu = torch.bmm(W13, hidden[0][None, :, None].expand(len(idx), -1, 1))[..., 0].float()
            a = act_forward(gu * st.f13[idx][:, None], kind) * top_k_weights[0][:, None].float()
            if record:
                V[0] = a.to(torch.bfloat16)
            if edits:
                for j, e in enumerate(idx.tolist()):
                    apply_edits(a, e, j)
            y = torch.bmm(W2, a.to(torch.bfloat16)[..., None])[..., 0].float() * st.f2[idx][:, None]
            out = y.sum(0, keepdim=True)
        else:
            # group (token, slot) assignments by expert with ONE sort (one GPU sync)
            k = top_k_index.shape[1]
            flat = top_k_index.reshape(-1)
            order = torch.argsort(flat, stable=True)
            counts = torch.bincount(flat, minlength=st.n_experts).tolist()
            groups, start = {}, 0
            for e, c in enumerate(counts):
                if c:
                    sel = order[start:start + c]
                    groups[e] = (sel // k, sel % k)
                    start += c
            experts = list(groups)
            for c in range(0, len(experts), self.CHUNK):
                chunk = experts[c:c + self.CHUNK]
                W13, W2 = st.get(chunk)
                for j, e in enumerate(chunk):
                    tok, slot = groups[e]
                    x, w = hidden[tok], top_k_weights[tok, slot]
                    if grad:
                        out = out.index_add(0, tok, _ExpertFn.apply(x, w, W13[j], W2[j], st, e, kind))
                        continue
                    gu = (x @ W13[j].T).float() * st.f13[e]
                    a = act_forward(gu, kind) * w[:, None].float()
                    if record:
                        V[tok, slot] = a.to(torch.bfloat16)
                    apply_edits(a, e)
                    out.index_add_(0, tok, (a.to(torch.bfloat16) @ W2[j].T).float() * st.f2[e])
                del W13, W2

        # "set"/"add" on an expert the router did NOT pick for a token: inject that
        # unit's output direction there too (its activation counts as 0 otherwise).
        for e, ops in edits.items():
            extra = [(unit, val) for unit, op, val in ops if op in ("set", "add") and val != 0]
            if not extra:
                continue
            missing = ~(top_k_index == e).any(-1)
            if missing.any():
                W2 = st.get([e])[1][0].float() * st.f2[e]
                out[missing] += sum(val * W2[:, unit] for unit, val in extra)

        if record:
            rec["acts"][vl] = (top_k_index.to(torch.int16), V)
        return out.to(hidden.dtype)


class NoExperts(torch.nn.Module):
    """Placeholder so transformers doesn't allocate (or unpack) expert weights."""

    def __init__(self, config=None):
        super().__init__()


def drop_expert_conversions(model_types: tuple[str, ...]):
    """Remove transformers' checkpoint converters that would build the experts'
    full-size tensors: those checkpoint keys then become 'unexpected' and are skipped."""
    from transformers import conversion_mapping as CM

    CM.get_checkpoint_conversion_mapping(model_types[0])
    cache = CM._checkpoint_conversion_mapping_cache
    for k in list(cache):
        if any(m in k for m in model_types) and cache[k]:
            cache[k] = [t for t in cache[k]
                        if not any("experts" in p for p in getattr(t, "_original_source_patterns", []))]


def patch_no_experts(module, experts_cls_name: str, pretrained_cls_name: str):
    """Make `module.<experts_cls_name>` a parameter-free placeholder (and skip its init)."""
    setattr(module, experts_cls_name, NoExperts)
    pre = getattr(module, pretrained_cls_name)
    if not getattr(pre, "_explorer_patched", False):
        orig = pre._init_weights

        def _init_weights(self, mod):
            if not isinstance(mod, NoExperts):
                orig(self, mod)
        pre._init_weights = _init_weights
        pre._explorer_patched = True


def placement(est_gb: float, free_vram_gb: float, free_ram_gb: float, reserve_vram=4.0, reserve_ram=6.0):
    # reserve_vram: room for activations, the atlas and PyTorch's cache. On Windows a GPU that runs
    # full doesn't fail, it quietly spills into system RAM and everything gets ~20x slower.
    if free_vram_gb - est_gb > reserve_vram:
        return "gpu"
    if free_ram_gb - est_gb > reserve_ram:
        return "pinned"
    return "mmap"


def free_ram_gb() -> float:
    try:
        import psutil
        return psutil.virtual_memory().available / 1e9
    except ImportError:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 1e9
