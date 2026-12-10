"""Model-agnostic interpretability toolkit shared by every model the explorer can load.

A concrete model ("adapter") lives in its own file (gemma.py, inkling.py) and
provides the model-specific pieces:

    encode(text, chat)        -> input ids
    chat_ids(messages, thinking) -> ids of a chat prompt, ready for the reply
                                 (thinking=True lets the model write its hidden reasoning first)
    clean(text)               -> the user-visible reply (strip thinking / control tokens)
    capture(...)              -> context manager yielding (acts, resid), see below
    neuron_vectors(l, i)      -> (w_down column, w_gate row, w_up row) of a neuron
    neuron_meta(l, i)         -> extra facts for the inspector (expert number, ...)
    logits_from_resid(r)      -> logit lens
    edit sites                -> for the "Rewrite a fact" tab (see editing.py)

Everything else (probe, neuron inspector, ablation, steering, concept finder,
atlas, layer overview, explanations) is written once here.

`capture()` yields `acts`, a dict {layer: tensor}. Its stacked form is an Acts
object: DenseActs for an ordinary MLP (every neuron has a value at every token)
or SparseActs for a mixture-of-experts MLP (only the routed experts' neurons
are non-zero, so we only store those).
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F

import device as hw
from passes import PassesMixin

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def apply_ops(a: torch.Tensor, ops) -> None:
    """Edit neuron activations in place. a: [..., N]; ops: [(idx, op, value)] applied in order."""
    for idx, op, val in ops:
        if op == "scale":
            a[..., idx] *= val
        elif op == "add":
            a[..., idx] += val
        else:  # "set"
            a[..., idx] = val


# ===================================================================== activations
class DenseActs:
    """acts[L, T, N]: every neuron of every layer at every token."""

    def __init__(self, A: torch.Tensor):
        self.A = A
        self.L, self.T, self.N = A.shape

    def dense(self, l: int) -> torch.Tensor:  # [T, N] float
        return self.A[l].float()

    def token_acts(self, l: int, idx: int) -> torch.Tensor:  # [T]
        return self.A[l, :, idx].float().cpu()

    # (layer by layer / a few tokens at a time, so a 1,000-token transcript doesn't need
    # several GB of float copies)
    def heat(self):
        return torch.stack([self.A[l].float().abs().mean(-1) for l in range(self.L)])

    def on_frac(self):
        return torch.stack([(self.A[l].float() > 0.5).float().mean(-1) for l in range(self.L)])

    def topk(self, peak: torch.Tensor | None, k: int, chunk: int = 32):
        """Per token: the k neurons (any layer) most excited relative to their peak."""
        pk = peak.to(self.A.device).float().clamp(min=1e-3)[:, None, :] if peak is not None else None
        out = []
        for t0 in range(0, self.T, chunk):
            raw = self.A[:, t0:t0 + chunk].float()          # [L, c, N]
            norm = raw / pk if pk is not None else raw
            c = raw.shape[1]
            vals, idxs = norm.permute(1, 0, 2).reshape(c, -1).topk(k, dim=-1)
            rawv = raw.permute(1, 0, 2).reshape(c, -1).gather(1, idxs)
            for t in range(c):
                row = []
                for v, ix, a in zip(vals[t].tolist(), idxs[t].tolist(), rawv[t].tolist()):
                    l, n = divmod(ix, self.N)
                    row.append((l, n, v, a))
                out.append(row)
        return out

    def token_mean(self, skip_first: bool) -> torch.Tensor:  # [L, N]
        A = self.A[:, 1:] if skip_first and self.T > 1 else self.A
        return A.float().mean(1)

    def sums(self, skip_first: bool):
        """(sum over tokens [L,N], count of a>0.5 [L,N], n_tokens)"""
        A = (self.A[:, 1:] if skip_first and self.T > 1 else self.A).float()
        return A.sum(1), (A > 0.5).float().sum(1), A.shape[1]

    def cpu(self):
        return DenseActs(self.A.to("cpu", torch.float16))


class SparseActs:
    """Mixture-of-experts activations. For every layer and token only the k routed
    experts run, so we store which experts (E[L, T, k]) and their hidden units'
    values (V[L, T, k, U]). Neuron index = expert * U + unit."""

    def __init__(self, E: torch.Tensor, V: torch.Tensor, n_experts: int):
        self.E, self.V = E, V
        self.L, self.T, self.k, self.U = V.shape
        self.n_experts = n_experts
        self.N = n_experts * self.U

    def dense(self, l: int) -> torch.Tensor:  # [T, N] float (zeros for unrouted experts)
        D = torch.zeros(self.T, self.n_experts, self.U, device=self.V.device)
        D.scatter_(1, self.E[l].long()[..., None].expand(-1, -1, self.U), self.V[l].float())
        return D.view(self.T, self.N)

    def token_acts(self, l: int, idx: int) -> torch.Tensor:
        e, u = divmod(idx, self.U)
        hit = self.E[l].long() == e  # [T, k]
        vals = (self.V[l, :, :, u].float() * hit).sum(-1)
        return vals.cpu()

    def heat(self):
        return self.V.float().abs().sum((-1, -2)) / self.N

    def on_frac(self):
        return (self.V.float() > 0.5).float().sum((-1, -2)) / self.N

    def topk(self, peak: torch.Tensor | None, k: int):
        V = self.V.float()
        norm = V
        if peak is not None:
            pk = peak.to(V.device).float().clamp(min=1e-3).view(self.L, self.n_experts, self.U)
            li = torch.arange(self.L, device=V.device)[:, None, None]
            norm = V / pk[li, self.E.long()]  # [L, T, k, U]
        flat = norm.permute(1, 0, 2, 3).reshape(self.T, -1)
        vals, idxs = flat.topk(min(k, flat.shape[1]), dim=-1)
        out = []
        per_layer = self.k * self.U
        for t in range(self.T):
            row = []
            for v, ix in zip(vals[t].tolist(), idxs[t].tolist()):
                l, rem = divmod(ix, per_layer)
                slot, u = divmod(rem, self.U)
                e = int(self.E[l, t, slot])
                row.append((l, e * self.U + u, v, float(V[l, t, slot, u])))
            out.append(row)
        return out

    def _sum(self, V, E):  # V [L, T, k, U] -> [L, N] summed over tokens
        S = torch.zeros(self.L, self.n_experts, self.U, device=V.device)
        for l in range(self.L):
            S[l].index_add_(0, E[l].reshape(-1).long(), V[l].reshape(-1, self.U))
        return S.view(self.L, self.N)

    def token_mean(self, skip_first: bool) -> torch.Tensor:
        s, _, n = self.sums(skip_first)
        return s / max(n, 1)

    def sums(self, skip_first: bool):
        V, E = (self.V[:, 1:], self.E[:, 1:]) if skip_first and self.T > 1 else (self.V, self.E)
        V = V.float()
        return self._sum(V, E), self._sum((V > 0.5).float(), E), V.shape[1]

    def cpu(self):
        return SparseActs(self.E.cpu(), self.V.to("cpu", torch.float16), self.n_experts)


# ============================================================================ lab
class Lab(PassesMixin):
    """Base class. Subclasses set the attributes listed in __init__."""

    key = "base"            # short id used for data file names ("gemma", "inkling")
    display = "Model"       # human name
    pronoun = "it"          # how the UI refers to the model
    skip_first = True       # position 0 is <bos> (an attention sink): ignore it in stats
    max_tokens = 160         # longest prompt for most tools
    max_probe_tokens = 1024  # the Probe can take whole chat transcripts (thinking included)
    atlas_k = 10
    thinking_ok = True       # can this model write hidden reasoning before its answer?
    # control tokens that open a hidden section of the reply: {open: (kind, close)}
    marks: dict = {}

    def __init__(self):
        self.lock = threading.RLock()
        self.last: dict | None = None
        self.atlas = None
        # set by subclasses:
        self.tok = self.model = self.device = None
        self.n_layers = self.d_mlp = self.d_model = 0
        self.layer_types: list[str] = []
        self.unembed_w: torch.Tensor | None = None  # [vocab, d_model]
        self.junk: torch.Tensor | None = None       # [vocab] bool: special tokens
        # permanent neuron edits (see "Permanent neuron edits" below)
        self.neuron_edits: list[dict] = []
        self.perm: dict[int, list] = {}  # {layer: [(idx, op, value)]} of the enabled edits
        self.perm_off = False            # True = run the original, unedited model

    # paths ------------------------------------------------------------------
    @property
    def atlas_path(self) -> Path:
        return DATA / ("atlas.pt" if self.key == "gemma" else f"atlas_{self.key}.pt")

    @property
    def edits_path(self) -> Path:
        return DATA / ("weight_edits.pt" if self.key == "gemma" else f"weight_edits_{self.key}.pt")

    @property
    def neuron_edits_path(self) -> Path:
        return DATA / f"neuron_edits_{self.key}.json"

    def load_atlas(self):
        self.atlas = torch.load(self.atlas_path) if self.atlas_path.exists() else None

    def _junk_mask(self):
        vocab = self.unembed_w.shape[0]
        special = set(self.tok.all_special_ids) | set(getattr(self.tok, "added_tokens_decoder", {}).keys())
        self.junk = torch.zeros(vocab, dtype=torch.bool, device=self.device)
        self.junk[[i for i in special if i < vocab]] = True

    # to implement -------------------------------------------------------------
    def encode(self, text: str, chat: bool, limit: int | None = None, thinking: bool = False) -> torch.Tensor: raise NotImplementedError
    def chat_ids(self, messages: list[dict], thinking: bool = False) -> torch.Tensor: raise NotImplementedError
    def clean(self, text: str) -> str: return text
    def capture(self, store_acts=True, edits=None, store_resid=True): raise NotImplementedError
    def stack(self, acts: dict): raise NotImplementedError
    def neuron_vectors(self, layer: int, idx: int): raise NotImplementedError
    def neuron_meta(self, layer: int, idx: int) -> dict: return {}
    def logits_from_resid(self, resid: torch.Tensor) -> torch.Tensor: raise NotImplementedError
    def info(self) -> dict: raise NotImplementedError

    # helpers ------------------------------------------------------------------
    def decode_tok(self, tid: int) -> str:
        return self.tok.decode([int(tid)])

    def forward(self, ids):
        return self.model(input_ids=ids, use_cache=False)

    @property
    def gen_kwargs(self) -> dict:
        return {}

    def _gen(self, ids, max_new_tokens):
        out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                  max_new_tokens=max_new_tokens, do_sample=False, **self.gen_kwargs)
        return self.clean(self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False))

    # --------------------------------------------------------- reasoning trace
    # A chat reply is more than its visible text. Gemma 4 writes
    #     <|channel>thought\n ...hidden reasoning... <channel|> answer <turn|>
    # and the prompt itself is wrapped in control tokens (<|turn>user ... <turn|>).
    # _gen_trace keeps every token, labels which section it belongs to, and records
    # the model's top alternatives at each step (how sure it was).

    def _token_kinds(self, ids: list[int]) -> list[str]:
        """Label each token: "ctl" (control token), "thought", "tool_call",
        "tool_response" (inside a hidden section) or "text"."""
        if getattr(self, "_mark_ids", None) is None:
            conv = self.tok.convert_tokens_to_ids
            self._mark_ids = {conv(o): (k, conv(c)) for o, (k, c) in self.marks.items()}
            self._special_ids = set(torch.nonzero(self.junk.cpu()).flatten().tolist())
        kind, close, out = "text", None, []
        for t in ids:
            if t in self._mark_ids:
                kind, close = self._mark_ids[t]
                out.append("ctl")
            elif close is not None and t == close:
                kind, close = "text", None
                out.append("ctl")
            elif t in self._special_ids:
                out.append("ctl")
            else:
                out.append(kind)
        return out

    def _stop_ids(self) -> set:
        e = self.gen_kwargs.get("eos_token_id", None)
        if e is None:
            e = self.model.generation_config.eos_token_id
        return set(e if isinstance(e, (list, tuple)) else [e])

    @torch.no_grad()
    def _gen_trace(self, ids, max_new_tokens: int, alts: int = 5) -> dict:
        from transformers import LogitsProcessor, LogitsProcessorList
        rec = []

        class Record(LogitsProcessor):
            def __call__(self, input_ids, scores):
                if alts:
                    v, i = scores[0].float().softmax(-1).topk(alts)
                    rec.append((v.tolist(), i.tolist()))
                return scores

        t0 = time.time()
        out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                  max_new_tokens=max_new_tokens, do_sample=False,
                                  logits_processor=LogitsProcessorList([Record()]), **self.gen_kwargs)
        secs = time.time() - t0
        alt_rows = [[[self.decode_tok(i), round(v, 4)] for v, i in zip(vs, is_)] for vs, is_ in rec]
        return self._trace_from(out[0].tolist(), ids.shape[1], alt_rows, secs)

    def _trace_from(self, full: list[int], n_prompt: int, alt_rows: list, secs: float) -> dict:
        """The trace dict (sections, kinds, alternatives…) of a finished generation."""
        gen = full[n_prompt:]
        kinds = self._token_kinds(full)
        gk = kinds[n_prompt:]
        stopped = "end" if gen and gen[-1] in self._stop_ids() else "length"

        # the hidden sections, as text
        sections, cur = [], None
        for t, k in zip(gen, gk):
            if k in ("thought", "tool_call", "tool_response"):
                if cur is None or cur["kind"] != k:
                    cur = {"kind": k, "ids": []}
                    sections.append(cur)
                cur["ids"].append(t)
            elif k != "ctl":
                cur = None
            elif cur is not None and t not in self._mark_ids:  # a closing token ends it
                cur = None
        for s in sections:
            txt = self.tok.decode(s.pop("ids"), skip_special_tokens=False)
            if s["kind"] == "thought" and txt.startswith("thought"):  # Gemma names the channel
                txt = txt[len("thought"):]
            s["text"] = txt.strip()
        sections = [s for s in sections if s["text"]]
        in_thought = bool(gk) and gk[-1] == "thought" and stopped == "length"
        answer = "" if in_thought else self.clean(self.tok.decode(gen, skip_special_tokens=False))
        return {
            "answer": answer,
            "thinking": "\n\n".join(s["text"] for s in sections if s["kind"] == "thought"),
            "sections": sections,
            "ids": full, "tokens": [self.decode_tok(t) for t in full], "kinds": kinds,
            "n_prompt": n_prompt, "n_gen": len(gen),
            "alts": alt_rows[:len(gen)],
            "stopped": stopped, "cut_off_while_thinking": in_thought,
            "seconds": round(secs, 1), "tok_per_s": round(len(gen) / max(secs, 1e-6), 1),
        }

    def _gen_split(self, ids, max_new_tokens):
        """(visible answer, hidden thinking) of one greedy generation."""
        r = self._gen_trace(ids, max_new_tokens, alts=0)
        return r["answer"], r["thinking"]

    @torch.no_grad()
    def chat(self, messages: list[dict], thinking: bool = False, max_new_tokens: int = 1024) -> dict:
        """A (multi-turn) chat reply with its full trace. Earlier assistant turns are
        sent back without their thinking (that's how these models are trained)."""
        with self.lock:
            ids = self.chat_ids(messages, thinking=thinking and self.thinking_ok)
            return self._gen_trace(ids, max_new_tokens)

    # ---------------------------------------------------------------- analysis
    @torch.no_grad()
    def analyze(self, text: str, chat: bool = False, top_k: int = 24, ids: list[int] | None = None) -> dict:
        with self.lock:
            if ids:
                ids = torch.tensor([ids[:self.max_probe_tokens]], device=self.device)
            else:
                ids = self.encode(text, chat, limit=self.max_probe_tokens)
            with self.capture() as (acts, resid):
                out = self.forward(ids)
            T = ids.shape[1]
            tokens = [self.decode_tok(t) for t in ids[0].tolist()]
            A = self.stack(acts)
            acts.clear()
            peak = self.atlas["vals"][:, :, 0] if self.atlas is not None else None
            top = [[{"layer": l, "idx": n, "score": round(s, 3), "act": round(a, 3)} for l, n, s, a in row]
                   for row in A.topk(peak, top_k)]
            heat, on_frac = A.heat(), A.on_frac()
            self.last = {"ids": ids, "tokens": tokens, "acts": A.cpu(), "text": text, "chat": chat}

            R = torch.stack([resid[l] for l in range(self.n_layers)])  # [L, T, D]
            lens = self._lens(R)
            resid_norm = R.float().norm(dim=-1)

            probs = out.logits[0, -1].float().softmax(-1)
            pv, pi = probs.topk(10)
            nxt = [{"tok": self.decode_tok(i), "p": round(v, 4)} for v, i in zip(pv.tolist(), pi.tolist())]
        return {
            "tokens": tokens, "n_layers": self.n_layers, "d_mlp": self.d_mlp,
            "top_neurons": top, "heat": heat.tolist(), "on_frac": on_frac.tolist(),
            "logit_lens": lens, "resid_norm": resid_norm.tolist(), "next_tokens": nxt,
            "normalised": self.atlas is not None, "kinds": self._token_kinds(ids[0].tolist()),
            "truncated": (len(ids[0]) >= self.max_probe_tokens),
        }

    def _lens(self, R: torch.Tensor) -> list:
        """Logit lens of residuals R [L, T, D]: top token + probability per layer and token."""
        lens = []
        for l in range(R.shape[0]):
            row = []
            for t0 in range(0, R.shape[1], 256):  # chunks: [T, vocab] logits are big
                p = self.logits_from_resid(R[l, t0:t0 + 256]).masked_fill(self.junk, -1e9).softmax(-1)
                pv, pi = p.max(-1)
                row += [{"tok": self.decode_tok(i), "p": round(v, 3)} for v, i in zip(pv.tolist(), pi.tolist())]
            lens.append(row)
        return lens

    # ------------------------------------------------------------ thought map
    # "Thoughts" tab: cut a chat transcript (prompt, hidden thinking, answer) into
    # steps (lines / sentences) and find the neurons behind each step:
    #   strongest  = highest mean activation over the step's tokens (÷ atlas peak)
    #   specific   = that mean minus the mean over the whole reply: neurons that
    #                switch on for THIS step rather than for the reply in general
    # Labels come from the atlas ("fires on": the tokens where the neuron peaked in
    # the atlas corpus) and from W_down ("pushes": tokens its output promotes).

    @staticmethod
    def _steps(tokens: list[str], kinds: list[str], n_prompt: int) -> list[dict]:
        steps, cur = [], None

        def close():
            nonlocal cur
            if cur is not None:
                txt = "".join(tokens[cur["a"]:cur["b"]]).strip()
                if txt and txt not in ("system", "user", "model", "thought"):
                    cur["text"] = txt
                    steps.append(cur)
            cur = None

        for t in range(1, len(tokens)):
            k = kinds[t]
            if k == "ctl":
                close()
                continue
            kk = "prompt" if t < n_prompt else ("answer" if k == "text" else k)
            if cur is not None and cur["kind"] != kk:
                close()
            if cur is None:
                cur = {"kind": kk, "a": t, "b": t}
            cur["b"] = t + 1
            tok = tokens[t]
            if "\n" in tok or (tok.rstrip().endswith((".", "?", "!", ":")) and cur["b"] - cur["a"] >= 30):
                close()
        close()
        return steps

    def _labels(self, neurons: set, pushes_for: set) -> dict:
        """Short descriptions of neurons for the Thoughts tab.
        ctx    = the atlas contexts where the neuron peaked, as (text before, peak token)
        pushes = tokens its output directly promotes (only meaningful in late layers)"""
        out = {}
        at = self.atlas
        for l, n in neurons:
            d = {}
            if at is not None:
                ctx, seen = [], set()
                for v, s, p in zip(at["vals"][l, n, :8].tolist(), at["snip"][l, n, :8].tolist(),
                                   at["pos"][l, n, :8].tolist()):
                    if v <= 0:
                        continue
                    toks = at["tokens"][s]
                    t = toks[p]
                    if t.strip().lower() in seen and len(ctx) >= 1:
                        continue
                    seen.add(t.strip().lower())
                    ctx.append(["".join(toks[max(0, p - 6):p])[-40:], t])
                    if len(ctx) >= 3:
                        break
                d["ctx"] = ctx
                d["peak"] = round(float(at["vals"][l, n, 0]), 3)
            out[f"{l}:{n}"] = d
        by_layer: dict[int, list] = {}
        for l, n in pushes_for:
            by_layer.setdefault(l, []).append(n)
        for l, ns in sorted(by_layer.items()):
            for c in range(0, len(ns), 128):  # [k, vocab] logits: chunk
                chunk = ns[c:c + 128]
                W = torch.stack([self.neuron_vectors(l, n)[0] for n in chunk]).to(self.unembed_w.dtype)  # [k, d]
                lo = (W @ self.unembed_w.T).float().masked_fill(self.junk, -1e9)
                pi = lo.topk(4, dim=-1).indices.tolist()
                for n, row in zip(chunk, pi):
                    out.setdefault(f"{l}:{n}", {})["pushes"] = [self.decode_tok(i) for i in row]
        return out

    @torch.no_grad()
    def thought_map(self, ids: list[int], n_prompt: int, layer_min: int = 0,
                    k_tok: int = 8, k_step: int = 12, clip: float | None = None,
                    pushes_from: int = 0, edits: list[dict] | None = None) -> dict:
        """`edits` (same format as steering) are applied during the forward pass, so a
        transcript written with neurons silenced is mapped with them silenced too.

        Scores:
            r = activation / atlas peak, optionally clipped to [0, clip] (a cap of ~3 hides
                the few "massive activation" neurons that fire at 100x their usual level on
                formatting tokens; no cap shows everything)
            specific(step)  = mean r over the step - mean r over the whole reply
            strong(step)    = mean r over the step
            token           = r at that token - mean r over the reply
        Early layers mostly track spelling / token identity; layer_min can skip them.
        pushes_from: the first layer whose neurons get a "pushes towards" label (the
        direct effect of W_down on the output; mostly noise before the last layers)."""
        with self.lock:
            L = self.n_layers
            lmin = max(0, min(L - 1, int(layer_min or 0)))
            ids = ids[:self.max_probe_tokens]
            x = torch.tensor([ids], device=self.device)
            with self.capture(edits=self._edits_from_list(edits) if edits else None) as (acts, resid):
                self.forward(x)
            A = self.stack(acts)
            acts.clear()
            T = len(ids)
            tokens = [self.decode_tok(t) for t in ids]
            kinds = self._token_kinds(ids)
            peak = self.atlas["vals"][:, :, 0].float() if self.atlas is not None else None
            if peak is not None:  # neurons that barely fired in the atlas would get huge ratios
                peak = peak.clamp(min=0.25 * peak.median(dim=1, keepdim=True).values).to(self.device)
            R = torch.stack([resid[l] for l in range(L)])
            resid.clear()
            lens = self._lens(R)
            del R
            heat = A.heat()  # [L, T] mean |activation|

            steps = self._steps(tokens, kinds, n_prompt)
            gen = [t for t in range(n_prompt, T) if kinds[t] != "ctl"] or list(range(1, T))
            gen_i = torch.tensor(gen, device=self.device)
            S, N = len(steps), self.d_mlp
            strong = torch.zeros(S, L, N, device=self.device)
            spec = torch.zeros_like(strong)
            tok_v, tok_i = [], []  # per-layer top-k candidates for every token
            for l in range(lmin, L):
                D = A.dense(l).float().to(self.device)  # [T, N]
                D = D / peak[l] if peak is not None else D
                if clip:
                    D = D.clamp(0, clip)
                g = D[gen_i].mean(0)
                for j, st in enumerate(steps):
                    m = D[st["a"]:st["b"]].mean(0)
                    strong[j, l] = m
                    spec[j, l] = m - g
                v, i = (D - g).topk(k_tok, dim=-1)
                tok_v.append(v)
                tok_i.append(i + l * N)
            tv, ti = torch.cat(tok_v, 1), torch.cat(tok_i, 1)
            v, j = tv.topk(k_tok, dim=-1)
            ti = ti.gather(1, j)
            tok_top = [[[ix // N, ix % N, round(s, 3)] for s, ix in zip(vr, ir)]
                       for vr, ir in zip(v.tolist(), ti.tolist())]
            want, push = set(), set()
            late = max(0, int(pushes_from))
            for j, st in enumerate(steps):
                for name, M in (("strong", strong[j]), ("specific", spec[j])):
                    vv, ii = M.flatten().topk(k_step)
                    st[name] = [[ix // N, ix % N, round(s, 3)] for s, ix in zip(vv.tolist(), ii.tolist())]
                    for l, n, _ in st[name]:
                        want.add((l, n))
                        if l >= late:
                            push.add((l, n))
                st["layers"] = [round(x, 4) for x in heat[:, st["a"]:st["b"]].float().mean(1).tolist()]
            del strong, spec
            for row in tok_top:
                for l, n, _ in row:
                    want.add((l, n))
                    if l >= late:
                        push.add((l, n))
            labels = self._labels(want, push)
            self.last = {"ids": x, "tokens": tokens, "acts": A.cpu(), "text": "".join(tokens), "chat": False}
        return {"tokens": tokens, "kinds": kinds, "n_prompt": n_prompt, "top": tok_top, "lens": lens,
                "steps": steps, "labels": labels, "normalised": peak is not None, "n_layers": L,
                "layer_min": lmin, "pushes_from": late, "clip": clip,
                "truncated": T >= self.max_probe_tokens}

    @torch.no_grad()
    def neuron(self, layer: int, idx: int, k: int = 16) -> dict:
        with self.lock:
            w_down, w_gate, w_up = self.neuron_vectors(layer, idx)
            out_logits = (w_down.to(self.unembed_w.dtype) @ self.unembed_w.T).float().masked_fill(self.junk, 0)
            pv, pi = out_logits.topk(k)
            nv, ni = (-out_logits).topk(k)
            promote = [{"tok": self.decode_tok(i), "s": round(v, 3)} for v, i in zip(pv.tolist(), pi.tolist())]
            suppress = [{"tok": self.decode_tok(i), "s": round(-v, 3)} for v, i in zip(nv.tolist(), ni.tolist())]
            in_scores = (self.unembed_w @ w_gate.to(self.unembed_w.dtype)).float().masked_fill(self.junk, -1e9)
            iv, ii = in_scores.topk(k)
            reads = [{"tok": self.decode_tok(i), "s": round(v, 3)} for v, i in zip(iv.tolist(), ii.tolist())]
            info = {
                "layer": layer, "idx": idx, "layer_type": self.layer_types[layer],
                "promote": promote, "suppress": suppress, "reads": reads,
                "out_norm": round(float(w_down.float().norm()), 4),
                "gate_norm": round(float(w_gate.float().norm()), 4),
                "up_norm": round(float(w_up.float().norm()), 4),
                "gate_up_cos": round(float(F.cosine_similarity(w_gate.float(), w_up.float(), dim=0)), 4),
                **self.neuron_meta(layer, idx),
            }
            if self.last is not None:
                a = self.last["acts"].token_acts(layer, idx)
                info["prompt"] = {"tokens": self.last["tokens"], "acts": [round(x, 3) for x in a.tolist()]}
            if self.atlas is not None:
                info["atlas"] = self.atlas_examples(layer, idx)
            return info

    def atlas_examples(self, layer, idx, window=12):
        at = self.atlas
        out = []
        for v, s, p in zip(at["vals"][layer, idx].tolist(), at["snip"][layer, idx].tolist(),
                           at["pos"][layer, idx].tolist()):
            if v <= 0:
                continue
            toks = at["tokens"][s]
            lo = max(0, p - window)
            out.append({"act": round(v, 3), "snippet": s, "pos": p - lo, "tokens": toks[lo:p + 4]})
        return {"examples": out, "mean": round(float(at["mean"][layer, idx]), 4),
                "frac_on": round(float(at["frac_on"][layer, idx]), 4)}

    @torch.no_grad()
    def ablate(self, layer: int, idx: int, scale: float = 0.0, pos: int | None = None) -> dict:
        """Re-run the last prompt with one neuron scaled; compare next-token predictions."""
        with self.lock:
            if self.last is None:
                raise ValueError("analyse a prompt first")
            ids = self.last["ids"]
            pos = ids.shape[1] - 1 if pos is None else pos
            base = self.forward(ids).logits[0, pos].float().softmax(-1)
            with self.capture(store_acts=False, store_resid=False, edits={layer: [(idx, "scale", scale)]}):
                new = self.forward(ids).logits[0, pos].float().softmax(-1)
            diff = new - base
            kl = float((base * (base.clamp_min(1e-9).log() - new.clamp_min(1e-9).log())).sum())

            def fmt(p, n=8):
                v, i = p.topk(n)
                return [{"tok": self.decode_tok(t), "p": round(x, 4)} for x, t in zip(v.tolist(), i.tolist())]

            uv, ui = diff.topk(8)
            dv, di = (-diff).topk(8)
            return {
                "pos": pos, "token": self.last["tokens"][pos], "scale": scale,
                "before": fmt(base), "after": fmt(new), "kl": round(kl, 6),
                "rose": [{"tok": self.decode_tok(t), "d": round(x, 4)} for x, t in zip(uv.tolist(), ui.tolist())],
                "fell": [{"tok": self.decode_tok(t), "d": round(x, 4)} for x, t in zip(dv.tolist(), di.tolist())],
            }

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 200, system: str | None = None) -> str:
        with self.lock:
            msgs = ([{"role": "system", "content": system}] if system else []) + [
                {"role": "user", "content": prompt}]
            return self._gen(self.chat_ids(msgs), max_new_tokens)

    @staticmethod
    def _edits_from_list(items: list[dict]) -> dict:
        edits: dict[int, list] = {}
        for it in items:
            edits.setdefault(int(it["layer"]), []).append(
                (int(it["idx"]), it.get("op", "set"), float(it["value"])))
        return edits

    @torch.no_grad()
    def steer(self, prompt: str, items: list[dict], max_new_tokens: int = 120,
              chat: bool = True, baseline: bool = True, thinking: bool = False, trace: bool = False) -> dict:
        """Generate the same prompt twice, once normally and once with neurons edited.
        trace=True also returns the edited run's full token trace (for the Thoughts tab)."""
        with self.lock:
            ids = self.encode(prompt, chat, thinking=thinking and chat and self.thinking_ok)
            edits = self._edits_from_list(items)
            base, base_think = self._gen_split(ids, max_new_tokens) if baseline else (None, None)
            with self.capture(store_acts=False, store_resid=False, edits=edits):
                tr = self._gen_trace(ids, max_new_tokens, alts=5 if trace else 0)
                steered, steered_think = tr["answer"], tr["thinking"]
            logits0 = self.forward(ids).logits[0, -1].float()
            with self.capture(store_acts=False, store_resid=False, edits=edits):
                logits1 = self.forward(ids).logits[0, -1].float()
            p0, p1 = logits0.softmax(-1), logits1.softmax(-1)
            kl = float((p0 * (p0.clamp_min(1e-9).log() - p1.clamp_min(1e-9).log())).sum())
            return {"baseline": base, "steered": steered, "kl_first": round(kl, 5), "n_edits": len(items),
                    "baseline_thinking": base_think, "steered_thinking": steered_think,
                    "steered_trace": tr if trace else None}

    @torch.no_grad()
    def concept_neurons(self, text: str, n: int = 20, layer_min: int = 0,
                        layer_max: int | None = None) -> list[dict]:
        """Neurons that respond to a concept: average activation over the concept's
        tokens, minus the neuron's usual level, divided by its peak (atlas)."""
        layer_max = self.n_layers - 1 if layer_max is None else layer_max
        with self.lock:
            ids = self.encode(text, chat=False)
            with self.capture(store_resid=False) as (acts, _):
                self.forward(ids)
            act = self.stack(acts).token_mean(self.skip_first)  # [L, N]
            if self.atlas is not None:
                peak = self.atlas["vals"][:, :, 0].to(self.device).float()
                base = self.atlas["mean"].to(self.device).float().clamp(min=0)
                score = (act - base) / peak.clamp(min=1.0)
                score = score.masked_fill((act <= 0) | (peak < 0.5), -1e9)
            else:
                peak = act.abs().amax(-1, keepdim=True).expand_as(act)
                score = act
            mask = torch.zeros_like(score, dtype=torch.bool)
            mask[layer_min:layer_max + 1] = True
            score = score.masked_fill(~mask, -1e9)
            v, i = score.flatten().topk(n)
            out = []
            for sc, ix in zip(v.tolist(), i.tolist()):
                l, k = divmod(ix, self.d_mlp)
                out.append({"layer": l, "idx": k, "score": round(sc, 3),
                            "act": round(float(act[l, k]), 3), "peak": round(float(peak[l, k]), 3)})
            return out

    def explain(self, layer: int, idx: int) -> str:
        n = self.neuron(layer, idx)
        lines = []
        if "atlas" in n:
            for ex in n["atlas"]["examples"][:8]:
                toks = list(ex["tokens"])
                toks[ex["pos"]] = f"[[{toks[ex['pos']]}]]"
                lines.append(f"- act {ex['act']:.2f}: " + "".join(toks).replace("\n", "\\n"))
        if "prompt" in n:
            acts = n["prompt"]["acts"]
            best = sorted(range(len(acts)), key=lambda i: -acts[i])[:3]
            for b in best:
                if acts[b] <= 0:
                    continue
                toks = list(n["prompt"]["tokens"])
                lo = max(0, b - 10)
                seg = toks[lo:b + 3]
                seg[b - lo] = f"[[{seg[b - lo]}]]"
                lines.append(f"- act {acts[b]:.2f} (user prompt): " + "".join(seg).replace("\n", "\\n"))
        promote = ", ".join(repr(p["tok"]) for p in n["promote"][:12])
        suppress = ", ".join(repr(p["tok"]) for p in n["suppress"][:8])
        where = (f"unit {n['unit']} of expert {n['expert']} in mixture-of-experts layer {layer}"
                 if "expert" in n else f"neuron {idx} in MLP layer {layer}")
        prompt = (
            f"You are an interpretability researcher studying {where} "
            f"(of {self.n_layers}) of a transformer language model.\n\n"
            "Text excerpts where it fired strongly (the token it fired on is in [[double brackets]]):\n"
            + ("\n".join(lines) or "(no examples available)")
            + f"\n\nWhen it fires it pushes the model's next-token prediction TOWARD: {promote}\n"
            f"and AWAY from: {suppress}\n\n"
            "In 2-4 plain-English sentences for a curious beginner, give your best hypothesis for what "
            "this neuron detects and what it seems to do. Mention what the firing tokens have in common. "
            "If the evidence is mixed (polysemantic), say so. Be honest about uncertainty."
        )
        return self.generate(prompt, max_new_tokens=260)

    # ------------------------------------------------------------------ atlas
    @torch.no_grad()
    def build_atlas(self, snippets: list[str], progress=None) -> None:
        L, N, K = self.n_layers, self.d_mlp, self.atlas_k
        dev = self.device
        vals = torch.full((L, N, K), -1e4, device=dev)
        snip = torch.zeros((L, N, K), dtype=torch.int16, device=dev)
        pos = torch.zeros((L, N, K), dtype=torch.int16, device=dev)
        s_sum = torch.zeros((L, N), device=dev)
        s_on = torch.zeros((L, N), device=dev)
        count = 0
        all_tokens = []
        with self.lock, self.original_model():  # the atlas describes the unedited neurons
            for si, text in enumerate(snippets):
                ids = self.encode(text, chat=False)
                all_tokens.append([self.decode_tok(t) for t in ids[0].tolist()])
                with self.capture(store_resid=False) as (acts, _):
                    self.forward(ids)
                A = self.stack(acts)
                s, on, n = A.sums(self.skip_first)
                s_sum += s
                s_on += on
                count += n
                for l in range(L):
                    D = A.dense(l)  # [T, N]
                    if self.skip_first and D.shape[0] > 1:
                        D[0] = -1e4  # <bos> is an attention sink: activations there are meaningless
                    m, am = D.max(0)
                    cv = torch.cat([vals[l], m[:, None]], -1)
                    cs = torch.cat([snip[l], torch.full_like(m, si, dtype=torch.int16)[:, None]], -1)
                    cp = torch.cat([pos[l], am.to(torch.int16)[:, None]], -1)
                    vals[l], order = cv.topk(K, dim=-1)
                    snip[l] = cs.gather(-1, order)
                    pos[l] = cp.gather(-1, order)
                del A, acts
                if si % 25 == 24:  # snippets of different lengths fragment PyTorch's cache; on Windows a
                    hw.empty_cache()  # full GPU silently spills into (slow) system RAM
                if progress:
                    progress(si + 1, len(snippets))
        atlas = {"vals": vals.cpu(), "snip": snip.cpu(), "pos": pos.cpu(),
                 "mean": (s_sum / max(count, 1)).cpu(), "frac_on": (s_on / max(count, 1)).cpu(),
                 "tokens": all_tokens, "snippets": snippets}
        del vals, snip, pos
        hw.empty_cache()
        self.atlas_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(atlas, self.atlas_path)
        self.atlas = atlas

    @torch.no_grad()
    def layer_overview(self, layer: int, k: int = 40) -> dict:
        res = {"layer": layer, "layer_type": self.layer_types[layer]}
        if self.last is not None:
            A = self.last["acts"].dense(layer)
            if self.skip_first and A.shape[0] > 1:
                A[0] = -1e4
            mx, at = A.max(0)
            v, i = mx.topk(k)
            res["top"] = [{"idx": int(n), "act": round(float(x), 3),
                           "tok": self.last["tokens"][int(at[n])]} for x, n in zip(v, i)]
        if self.atlas is not None:
            peak = self.atlas["vals"][layer, :, 0].float()
            frac = self.atlas["frac_on"][layer].float()
            score = (peak / (frac + 0.01)).masked_fill(peak <= 0, -1)
            v, i = score.topk(k)
            res["selective"] = [{"idx": int(n), "peak": round(float(peak[n]), 3),
                                 "frac_on": round(float(frac[n]), 4)} for n in i]
        return res

    def base_info(self) -> dict:
        return {
            "key": self.key, "display": self.display, "pronoun": self.pronoun,
            "n_layers": self.n_layers, "d_mlp": self.d_mlp, "d_model": self.d_model,
            "vocab": int(self.unembed_w.shape[0]), "layer_types": self.layer_types,
            "total_neurons": self.n_layers * self.d_mlp,
            "atlas": self.atlas is not None,
            "atlas_snippets": len(self.atlas["snippets"]) if self.atlas else 0,
            "vram_gb": round(hw.allocated_gb(), 2), "device": hw.DEVICE,
            "editable_layers": self.editable_layers(),
            "default_edit_layer": self.default_edit_layer,
            "neuron_edits_on": sum(1 for g in self.neuron_edits if g.get("enabled", True)),
            "neuron_edits_neurons": sum(len(v) for v in self.perm.values()),
            "thinking_ok": self.thinking_ok, "max_probe_tokens": self.max_probe_tokens,
        }

    # ------------------------------------------------- permanent neuron edits
    # Saved groups of neuron edits ("silence L42·N10158", "boost the Paris neurons"...).
    # Unlike steering they stay on for every request (probe, chat, steering, explanations)
    # until disabled or deleted. They are applied by hooks inside the forward pass, like
    # steering, so the weights in models/ never change and every edit undoes exactly.
    # Stored in data/neuron_edits_<model>.json.
    def load_neuron_edits(self):
        p = self.neuron_edits_path
        try:
            self.neuron_edits = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
        except Exception as e:  # noqa: BLE001
            print(f"could not read {p}: {e}", flush=True)
            self.neuron_edits = []
        self._compile_neuron_edits()

    def _save_neuron_edits(self):
        p = self.neuron_edits_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.neuron_edits, indent=1), encoding="utf-8")
        self._compile_neuron_edits()

    def _compile_neuron_edits(self):
        perm: dict[int, list] = {}
        for g in self.neuron_edits:
            if g.get("enabled", True):
                for it in g["items"]:
                    perm.setdefault(int(it["layer"]), []).append((int(it["idx"]), it["op"], float(it["value"])))
        self.perm = perm  # swapped in one go: hooks never see a half-built dict

    def add_neuron_edit(self, name: str, kind: str, items: list[dict], note: str = "") -> dict:
        g = {"id": uuid.uuid4().hex[:8], "name": name.strip() or "neuron edit", "kind": kind, "note": note,
             "enabled": True, "created": time.strftime("%Y-%m-%d %H:%M"),
             "items": [{"layer": int(i["layer"]), "idx": int(i["idx"]), "op": i["op"], "value": float(i["value"])}
                       for i in items]}
        with self.lock:
            self.neuron_edits.append(g)
            self._save_neuron_edits()
        return g

    def update_neuron_edit(self, gid: str, **changes) -> None:
        with self.lock:
            for g in self.neuron_edits:
                if g["id"] == gid:
                    g.update({k: v for k, v in changes.items() if v is not None})
            self._save_neuron_edits()

    def delete_neuron_edit(self, gid: str | None) -> None:
        with self.lock:
            self.neuron_edits = [g for g in self.neuron_edits if gid is not None and g["id"] != gid]
            self._save_neuron_edits()

    @contextmanager
    def original_model(self):
        """Temporarily switch the permanent neuron edits off."""
        old, self.perm_off = self.perm_off, True
        try:
            yield
        finally:
            self.perm_off = old

    @torch.no_grad()
    def compare_neuron_edits(self, prompt: str, max_new_tokens: int = 120, chat: bool = True,
                             thinking: bool = False) -> dict:
        """Same prompt, original model vs with every enabled permanent edit."""
        with self.lock:
            ids = self.encode(prompt, chat, thinking=thinking and chat and self.thinking_ok)
            with self.original_model():
                base, base_think = self._gen_split(ids, max_new_tokens)
                logits0 = self.forward(ids).logits[0, -1].float()
            edited, edited_think = self._gen_split(ids, max_new_tokens)
            logits1 = self.forward(ids).logits[0, -1].float()
            p0, p1 = logits0.softmax(-1), logits1.softmax(-1)
            kl = float((p0 * (p0.clamp_min(1e-9).log() - p1.clamp_min(1e-9).log())).sum())
            return {"original": base, "edited": edited, "kl_first": round(kl, 5),
                    "original_thinking": base_think, "edited_thinking": edited_think,
                    "n_neurons": sum(len(v) for v in self.perm.values())}

    # ------------------------------------------------------------ edit sites
    # The fact editor (editing.py) treats one module per layer as a linear
    # key -> value memory. It reads keys from the module's INPUT and adds a
    # rank-one update to what the module writes.
    default_edit_layer = 16
    key_is_neurons = True  # True if a key dimension = one neuron of this layer

    def editable_layers(self) -> list[int]:
        return list(range(self.n_layers))

    def edit_module(self, layer: int) -> torch.nn.Module:
        raise NotImplementedError

    def apply_rank_one(self, layer: int, delta: torch.Tensor, u: torch.Tensor, sign: float = 1.0):
        raise NotImplementedError

    def restore_layer(self, layer: int):
        pass
