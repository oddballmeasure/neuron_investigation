"""Passes tab: look inside every forward pass of a reply, layer by layer, and edit neurons
in chosen passes only.

A "pass" is one forward run through all the layers that writes ONE token of the reply.
Pass p (0-based) reads the token at position n_prompt - 1 + p and outputs token
n_prompt + p. Because attention is causal, running the finished transcript through the
model once (teacher forcing) reproduces what every pass saw, so all passes can be
inspected without generating again.

    pass_overview  one forward over the whole transcript: for every pass and every layer,
                   the logit lens (what that layer would say), how likely the token that was
                   finally chosen already is, and how big the attention / MLP updates were.
    pass_detail    one pass in depth: per layer, the lens' top tokens, how much attention and
                   the MLP pushed the choice (first-order attribution), and the neurons that
                   pushed for / against the chosen token or fired hardest.
    pass_rerun     edit neurons in chosen passes only ("from pass 12 to 15, silence L41·N4261"),
                   keep everything written before the first edited pass, and let the model
                   carry on from there.

Pass edits are {layer, idx, op, value, from, to}: passes `from`..`to` inclusive (to=None:
until the end). op is "scale" (×value, 0 = silence), "add" or "set", as in the steering lab.
Only dense MLPs (Gemma, Qwen): Inkling's experts store activations differently.
"""
from __future__ import annotations

import time
from contextlib import contextmanager

import torch

FAR = 10 ** 9


class PassesMixin:
    # ------------------------------------------------------------------ plumbing
    def _passes_check(self):
        if getattr(self, "n_experts", None) or not hasattr(self.mlps[0], "down_proj"):
            raise ValueError(f"The Passes tab needs a dense model; {self.display} uses experts.")

    def _block_outs(self, layer):
        """The modules whose outputs are added to the residual stream: Gemma normalises the
        attention and MLP outputs (post_*_layernorm) before adding them; Qwen adds them as-is."""
        if hasattr(layer, "pre_feedforward_layernorm") and hasattr(layer, "post_feedforward_layernorm"):
            return layer.post_attention_layernorm, layer.post_feedforward_layernorm
        return layer.self_attn, layer.mlp

    @staticmethod
    def _pass_ops(items, n_prompt: int) -> dict:
        """[{layer, idx, op, value, from, to}] -> {layer: [(idx, op, value, pos_a, pos_b)]},
        absolute token positions [pos_a, pos_b) whose forward pass is edited."""
        out: dict[int, list] = {}
        for it in items or []:
            a = 0 if it.get("prompt") else n_prompt - 1 + max(0, int(it.get("from") or 0))
            to = it.get("to")
            b = FAR if to is None else n_prompt - 1 + int(to) + 1
            out.setdefault(int(it["layer"]), []).append(
                (int(it["idx"]), it.get("op", "scale"), float(it["value"]), a, b))
        return out

    @staticmethod
    def _first_pass(items) -> int:
        """First pass whose output can change (an edit also applied to the prompt changes
        the very first pass)."""
        return min(0 if it.get("prompt") else max(0, int(it.get("from") or 0)) for it in items)

    @contextmanager
    def _pass_hooks(self, ops: dict, rec: dict | None = None, grad: bool = False):
        """Hooks for the Passes tab. st["pos"] must hold the absolute position of the first
        token of the next forward call (the hooks see only that call's tokens).
        rec (optional) collects per layer: "on" [S] neurons > 0.5, "acts" (last token),
        "resid" [S, D] after the layer, "upd" [S] |resid change|, "attn"/"mlp" [S] block norms.
        grad=True adds a zero vector (requires_grad) to every neuron vector and block output of
        the last token, so a backward pass gives d(target)/d(activation)."""
        st = {"pos": 0, "z": {}, "za": {}, "zm": {}, "a_out": {}, "m_out": {}}
        hs = []

        def add_z(t, key, li):
            z = torch.zeros(t.shape[-1], device=t.device, dtype=t.dtype, requires_grad=True)
            st[key][li] = z
            return t + z

        for li, mlp in enumerate(self.mlps):
            def pre(mod, args, li=li):
                a = args[0]
                S, p0, changed = a.shape[-2], st["pos"], False
                for idx, op, val, pa, pb in ops.get(li, ()):
                    lo, hi = max(pa - p0, 0), min(pb - p0, S)
                    if lo >= hi:
                        continue
                    if not changed:
                        a, changed = a.clone(), True
                    if op == "scale":
                        a[..., lo:hi, idx] *= val
                    elif op == "add":
                        a[..., lo:hi, idx] += val
                    else:
                        a[..., lo:hi, idx] = val
                if grad:
                    a, changed = add_z(a, "z", li), True
                if rec is not None:
                    rec["on"][li] = (a[0].detach() > 0.5).sum(-1)
                    if rec.get("keep_last"):
                        rec["acts"][li] = a[0, -1].detach().float()
                return ((a,) + tuple(args[1:])) if changed else None
            hs.append(mlp.down_proj.register_forward_pre_hook(pre))

        if rec is not None or grad:
            for li, layer in enumerate(self.layers):
                am, mm = self._block_outs(layer)
                for mod, key, zkey, okey in ((am, "attn", "za", "a_out"), (mm, "mlp", "zm", "m_out")):
                    def bo(m, args, out, li=li, key=key, zkey=zkey, okey=okey):
                        h = out[0] if isinstance(out, tuple) else out
                        if rec is not None:
                            rec[key][li] = h[0].detach().float().norm(dim=-1)
                        if not grad:
                            return None
                        st[okey][li] = h[0, -1].detach().float()
                        h2 = add_z(h, zkey, li)
                        return ((h2,) + tuple(out[1:])) if isinstance(out, tuple) else h2
                    hs.append(mod.register_forward_hook(bo))
                if rec is not None:
                    def lay(m, args, kwargs, out, li=li):
                        x = args[0] if args else kwargs["hidden_states"]
                        h = out[0] if isinstance(out, tuple) else out
                        rec["resid"][li] = h[0].detach()
                        rec["upd"][li] = (h[0].float() - x[0].float()).norm(dim=-1).detach()
                    hs.append(layer.register_forward_hook(lay, with_kwargs=True))
        try:
            yield st
        finally:
            for h in hs:
                h.remove()

    def _lens_mask(self, ids: list[int]) -> torch.Tensor:
        """Mask special tokens in the lens, except the control tokens this transcript uses
        (<channel|>, <turn|>… are real choices the model makes)."""
        m = self.junk.clone()
        m[torch.tensor(sorted(set(ids)), device=m.device)] = False
        return m

    def _prefill(self, ids: list[int], upto: int, ops: dict):
        """Run tokens [0, upto) with the edits, return the KV cache."""
        if upto <= 0:
            return None
        with self._pass_hooks(ops) as st:
            st["pos"] = 0
            out = self.model(input_ids=torch.tensor([ids[:upto]], device=self.device), use_cache=True)
        return out.past_key_values

    # ------------------------------------------------------------------ overview
    @torch.no_grad()
    def pass_overview(self, ids: list[int], n_prompt: int, edits: list[dict] | None = None) -> dict:
        self._passes_check()
        with self.lock:
            ids = ids[:self.max_probe_tokens]
            T, L = len(ids), self.n_layers
            n_prompt = max(1, min(int(n_prompt), T - 1))
            rec = {"on": {}, "resid": {}, "upd": {}, "attn": {}, "mlp": {}, "acts": {}}
            t0 = time.time()
            with self._pass_hooks(self._pass_ops(edits, n_prompt), rec):
                out = self.forward(torch.tensor([ids], device=self.device))
            pos = torch.arange(n_prompt - 1, T - 1, device=self.device)
            chosen = torch.tensor(ids[n_prompt:], device=self.device)
            mask = self._lens_mask(ids)
            P = len(pos)
            p_ch, rank, top, top_p = [], [], [], []
            for l in range(L):
                R = rec["resid"][l][pos]
                pc_l, rk_l, tp_l, tv_l = [], [], [], []
                for c in range(0, P, 192):
                    p = self.logits_from_resid(R[c:c + 192]).masked_fill(mask, -1e9).softmax(-1)
                    ch = chosen[c:c + 192]
                    pc = p.gather(1, ch[:, None])[:, 0]
                    rk_l += ((p > pc[:, None]).sum(-1) + 1).tolist()
                    v, i = p.max(-1)
                    pc_l += pc.tolist()
                    tv_l += v.tolist()
                    tp_l += i.tolist()
                p_ch.append([round(x, 4) for x in pc_l])
                rank.append(rk_l)
                top.append(tp_l)
                top_p.append([round(x, 3) for x in tv_l])
                rec["resid"][l] = None
            vocab = sorted({t for row in top for t in row})
            vmap = {t: j for j, t in enumerate(vocab)}
            fin = out.logits[0, pos].float().softmax(-1)
            fv, fi = fin.topk(3, dim=-1)
            sl = slice(n_prompt - 1, T - 1)

            def rows(key, nd=1):
                return [[round(x, nd) for x in rec[key][l][sl].tolist()] for l in range(L)]
            res = {
                "tokens": [self.decode_tok(t) for t in ids], "kinds": self._token_kinds(ids),
                "n_prompt": n_prompt, "n_passes": P, "n_layers": L, "layer_types": self.layer_types,
                "p": p_ch, "rank": rank, "top": [[vmap[t] for t in row] for row in top], "top_p": top_p,
                "vocab": [self.decode_tok(t) for t in vocab],
                "upd": rows("upd"), "attn": rows("attn"), "mlp": rows("mlp"),
                "on": [rec["on"][l][sl].tolist() for l in range(L)],
                "final": [[[self.decode_tok(i), round(v, 4)] for v, i in zip(vr, ir)]
                          for vr, ir in zip(fv.tolist(), fi.tolist())],
                "truncated": T >= self.max_probe_tokens, "seconds": round(time.time() - t0, 1),
            }
            del rec, out
            return res

    # ------------------------------------------------------------------ one pass
    def pass_detail(self, ids: list[int], n_prompt: int, p: int, edits: list[dict] | None = None,
                    k: int = 6) -> dict:
        self._passes_check()
        with self.lock:
            ids = ids[:self.max_probe_tokens]
            n_prompt = max(1, min(int(n_prompt), len(ids) - 1))
            t = n_prompt - 1 + int(p)
            if not (n_prompt - 1 <= t < len(ids) - 1):
                raise ValueError("no such pass")
            L, N = self.n_layers, self.d_mlp
            chosen = ids[t + 1]
            ops = self._pass_ops(edits, n_prompt)
            t0 = time.time()
            with torch.no_grad():
                cache = self._prefill(ids, t, ops)
            rec = {"on": {}, "resid": {}, "upd": {}, "attn": {}, "mlp": {}, "acts": {}, "keep_last": True}
            with torch.enable_grad(), self._pass_hooks(ops, rec, grad=True) as st:
                st["pos"] = t
                out = self.model(input_ids=torch.tensor([[ids[t]]], device=self.device),
                                 past_key_values=cache, use_cache=True)
                lg = out.logits[0, -1].float()
                masked = lg.detach().clone()
                masked[chosen] = -1e9
                runner = int(masked.argmax())
                target = lg[chosen] - lg[runner]
                target.backward()
            del cache, out
            with torch.no_grad():
                fin = lg.detach().softmax(-1)
                fv, fi = fin.topk(8)
                mask = self._lens_mask(ids)
                peak = self.atlas["vals"][:, :, 0].float() if self.atlas is not None else None
                if peak is not None:
                    peak = peak.clamp(min=0.25 * peak.median(dim=1, keepdim=True).values).to(self.device)
                layers, want, push = [], set(), set()
                edited_here = {(l, o[0]) for l, os in ops.items() for o in os if o[3] <= t < o[4]}
                for l in range(L):
                    r = rec["resid"][l][-1]
                    lg_l = self.logits_from_resid(r[None])[0]
                    lens_margin = float(lg_l[chosen] - lg_l[runner])
                    pr = lg_l.masked_fill(mask, -1e9).softmax(-1)
                    v, i = pr.topk(5)
                    a = rec["acts"][l]
                    g = st["z"][l].grad.float() if st["z"][l].grad is not None else torch.zeros_like(a)
                    attr = a * g
                    ga = st["za"][l].grad
                    gm = st["zm"][l].grad
                    rel = a / peak[l] if peak is not None else a
                    fv_, fi_ = attr.topk(k)
                    av_, ai_ = (-attr).topk(k)
                    sv_, si_ = rel.topk(k)

                    def pack(ix, extra=None):
                        return [[n, round(float(attr[n]), 4), round(float(a[n]), 3), round(float(rel[n]), 3)]
                                for n in ix]
                    row = {
                        "layer": l, "type": self.layer_types[l] if l < len(self.layer_types) else "",
                        "lens": [[self.decode_tok(x), round(y, 4)] for x, y in zip(i.tolist(), v.tolist())],
                        "p": round(float(pr[chosen]), 5), "rank": int((pr > pr[chosen]).sum()) + 1,
                        "p_runner": round(float(pr[runner]), 5), "margin": round(lens_margin, 3),
                        "upd": round(float(rec["upd"][l][-1]), 1),
                        "attn": round(float(rec["attn"][l][-1]), 1), "mlp": round(float(rec["mlp"][l][-1]), 1),
                        "attn_push": round(float((st["a_out"][l] * ga.float()).sum()), 4) if ga is not None else 0,
                        "mlp_push": round(float((st["m_out"][l] * gm.float()).sum()), 4) if gm is not None else 0,
                        "neuron_push": round(float(attr.sum()), 4),
                        "on": int(rec["on"][l][-1]),
                        "for": pack(fi_.tolist()), "against": pack(ai_.tolist()), "active": pack(si_.tolist()),
                    }
                    for key in ("for", "against", "active"):
                        for n, *_ in row[key]:
                            want.add((l, n))
                            if key != "active":
                                push.add((l, n))
                    layers.append(row)
                labels = self._labels(want, push)
            toks = [self.decode_tok(x) for x in ids[:t + 2]]
            return {
                "pass": int(p), "pos": t, "token": self.decode_tok(chosen), "token_id": chosen,
                "runner": self.decode_tok(runner), "margin": round(float(target.detach()), 3),
                "kind": self._token_kinds(ids[:t + 2])[t + 1],
                "before": "".join(toks[max(0, t - 40):t + 1]),
                "final": [[self.decode_tok(i), round(v, 4)] for v, i in zip(fv.tolist(), fi.tolist())],
                "layers": layers, "labels": labels, "edited_here": sorted(edited_here),
                "normalised": peak is not None, "seconds": round(time.time() - t0, 1),
            }

    # ------------------------------------------------------------------ re-run
    @torch.no_grad()
    def pass_rerun(self, ids: list[int], n_prompt: int, edits: list[dict], max_new_tokens: int = 1024,
                   alts: list | None = None) -> dict:
        """Keep the transcript up to the first edited pass, then generate greedily with the
        pass edits applied by position (each edit only in its own passes)."""
        self._passes_check()
        if not edits:
            raise ValueError("no edits")
        with self.lock:
            n_prompt = max(1, min(int(n_prompt), len(ids) - 1))
            p0 = min(self._first_pass(edits), len(ids) - n_prompt)
            s = n_prompt - 1 + p0                 # position read by the first edited pass
            ops = self._pass_ops(edits, n_prompt)
            stop = self._stop_ids()
            t0 = time.time()
            cache = self._prefill(ids, s, ops)
            full = list(ids[:s + 1])
            new_alts = []
            with self._pass_hooks(ops) as st:
                pos = s
                while len(full) - n_prompt < max_new_tokens:
                    st["pos"] = pos
                    out = self.model(input_ids=torch.tensor([[full[pos]]], device=self.device),
                                     past_key_values=cache, use_cache=True)
                    cache = out.past_key_values
                    pr = out.logits[0, -1].float().softmax(-1)
                    v, i = pr.topk(5)
                    new_alts.append([[self.decode_tok(x), round(y, 4)] for x, y in zip(i.tolist(), v.tolist())])
                    nxt = int(i[0])
                    full.append(nxt)
                    pos += 1
                    if nxt in stop:
                        break
            del cache
            old = list(alts or [])[:p0]
            old += [[] for _ in range(p0 - len(old))]  # alternatives not sent: unknown
            tr = self._trace_from(full, n_prompt, old + new_alts, time.time() - t0)
            tr["from_pass"] = p0
            return tr
