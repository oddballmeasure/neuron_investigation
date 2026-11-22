"""Permanent weight editing: rewrite a fact inside a model's MLP weights.

This is a simplified version of ROME ("Locating and Editing Factual Associations
in GPT", Meng et al. 2022). The idea:

  An MLP layer behaves like a key -> value memory.
    key   k = the neuron activations (input of down_proj) at the LAST TOKEN OF THE
              SUBJECT, e.g. at "Tower" in "The Eiffel Tower is located in".
              It encodes "we are talking about the Eiffel Tower".
    value v = W_down @ k, what the layer writes into the residual stream; later
              layers read it to recall facts about the subject ("in Paris").

  To make the model believe the Eiffel Tower is in Rome:
    1. compute k (averaged over a few different contexts so it's robust);
    2. find, by gradient descent, a vector delta that, added to v at that token,
       makes the model say " Rome" (while not changing what it thinks the
       Eiffel Tower *is*: the KL term keeps "Eiffel Tower is a ..." stable);
    3. bake it into the weights with a RANK-ONE update
            W_down  <-  W_down + delta * u^T,   with  u . k = 1
       so W_down_new @ k = W_down @ k + delta. Keys that look different from k
       (other subjects) are barely affected. u = C^-1 k / (k^T C^-1 k), where
       C is the (here: diagonal) second moment of keys over normal text, so the
       edit uses neurons that are rarely active in ordinary text.

Where exactly the "memory" lives is up to the model adapter (lab.edit_module):
  Gemma:    down_proj of the chosen MLP layer; key = its 15,360 neuron activations.
            The 4-bit down_proj is swapped for a full-precision copy and edited.
  Inkling:  the whole mixture-of-experts block of a non-looped layer; key = the
            block's 2,304-dim input. The rank-one update is a small linear patch
            added next to the 128 experts (the experts themselves stay packed).
The files in models/ are never modified: edits are saved to data/ and
re-applied at start-up, and can be reverted exactly.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path

import torch

import device as hw
import torch.nn.functional as F


# Unrelated chat questions used to measure collateral damage: their answers should
# NOT change after an edit.
GENERAL = ["What is the capital of Germany?", "Who wrote Romeo and Juliet?", "What is 7 times 8?",
           "What colour is a ripe banana?", "Name a famous museum in Paris.", "What is water made of?",
           "Write a Python function that adds two numbers.", "What is the largest planet in our solar system?"]

# Raw-text contexts (the subject's key should not depend on what came before)
CONTEXTS = ["{}", "Here is a fact. {}", "Encyclopedia entry. {}", "I was reading earlier today. {}"]


class FactEditor:
    def __init__(self, lab):
        self.lab = lab
        self.path = lab.edits_path
        self.log: list[str] = []  # progress messages for the UI
        self.banks: dict[int, torch.Tensor] = {}    # layer -> sample of ordinary keys
        self.edits: list[dict] = []
        for p in lab.model.parameters():
            p.requires_grad_(False)
        if self.path.exists():
            for e in torch.load(self.path):
                self._apply(e)
                self.edits.append(e)
            print(f"re-applied {len(self.edits)} weight edit(s)", flush=True)

    # ---------------------------------------------------------------- plumbing
    def _apply(self, e, sign=1.0):
        self.lab.apply_rank_one(e["layer"], e["delta"], e["u"], sign)

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.edits, self.path)

    def list(self):
        return [{k: v for k, v in e.items() if k not in ("delta", "u")} for e in self.edits]

    def revert(self, edit_id: str | None = None):
        with self.lab.lock:
            keep = []
            for e in self.edits:
                if edit_id is None or e["id"] == edit_id:
                    self._apply(e, sign=-1.0)
                else:
                    keep.append(e)
            self.edits = keep
            # layers with no edits left get their exact original module back
            used = {e["layer"] for e in self.edits}
            for layer in self.lab.editable_layers():
                if layer not in used:
                    self.lab.restore_layer(layer)
            self._save()
            hw.empty_cache()

    # ---------------------------------------------------------------- helpers
    def _subject_ids(self, text: str, subject: str):
        i = text.find(subject)
        if i < 0:
            raise ValueError(f"subject {subject!r} must appear in the prompt")
        ids = self.lab.encode(text, chat=False)
        pre = self.lab.encode(text[: i + len(subject)], chat=False)
        return ids, pre.shape[1] - 1

    @torch.no_grad()
    def _read(self, ids: torch.Tensor, layer: int):
        """Run the model; return the edit site's input (keys) and output (values), [T, *]."""
        got = {}
        mod = self.lab.edit_module(layer)

        def pre(m, a):
            got["k"] = a[0][0].detach()

        def post(m, a, o):
            got["v"] = (o[0] if isinstance(o, tuple) else o)[0].detach()
        h1 = mod.register_forward_pre_hook(pre)
        h2 = mod.register_forward_hook(post)
        try:
            self.lab.forward(ids)
        finally:
            h1.remove()
            h2.remove()
        return got["k"], got["v"]

    @torch.no_grad()
    def _key_bank(self, layer: int, n_tokens: int = 6000) -> torch.Tensor:
        """Sample of ordinary keys (edit-site inputs) at this layer: [N, n]."""
        if layer in self.banks:
            return self.banks[layer]
        lab = self.lab
        from corpus import CORPUS
        snippets = lab.atlas["snippets"] if lab.atlas else CORPUS
        cols, total = [], 0
        g = torch.Generator().manual_seed(0)
        for i in torch.randperm(len(snippets), generator=g).tolist():
            ids = lab.encode(snippets[i], chat=False)
            a = self._read(ids, layer)[0][1:]  # skip <bos>
            cols.append(a.to(torch.bfloat16))
            total += a.shape[0]
            if total >= n_tokens:
                break
        K = torch.cat(cols, 0)[:n_tokens].T.contiguous()  # [N, n]
        self.banks = {layer: K}  # keep only one layer cached (~180 MB)
        return K

    @torch.no_grad()
    def _neighbors(self, subject: str, n: int = 12) -> list[str]:
        """Ask the model for things similar to the subject: the edit must leave them alone."""
        txt = self.lab.generate(
            f'List {n} other well-known things of the same kind as "{subject}". '
            "One per line, names only, no numbering, no descriptions.", max_new_tokens=160)
        out = []
        for line in txt.splitlines():
            name = line.strip().lstrip("-*•0123456789.) ").strip().strip("*").strip()
            if 2 < len(name) < 60 and name.lower() != subject.lower() and subject.lower() not in name.lower():
                out.append(name)
        return out[:n]

    @torch.no_grad()
    def _cinv(self, layer: int, k: torch.Tensor, beta: float = 0.05,
              protect: torch.Tensor | None = None, w_protect: float = 0.05) -> torch.Tensor:
        """C^-1 k, where C = K K^T / n + w * P P^T + lam*I.
        K = ordinary keys (so the edit avoids directions normal text uses),
        P = keys of protected neighbour subjects (heavily weighted, so the edit
        barely touches them). Computed with the Woodbury identity so we never
        build the N x N matrix."""
        K = self._key_bank(layer)
        n = K.shape[1]
        A = K.float() / n ** 0.5                     # [N, n]
        lam = beta * float((A * A).sum() / A.shape[0])  # beta * average variance
        if protect is not None and protect.numel():
            A = torch.cat([A, protect.float().T * w_protect ** 0.5], 1)
            n = A.shape[1]
        G = A.T @ A + lam * torch.eye(n, device=A.device)  # [n, n]
        y = torch.linalg.solve(G, A.T @ k)
        out = (k - A @ y) / lam
        del A, G
        hw.empty_cache()
        return out

    # ------------------------------------------------- sequences & evaluation
    def _chat_ids(self, question: str) -> torch.Tensor:
        return self.lab.chat_ids([{"role": "user", "content": question}])

    def _item(self, prefix: torch.Tensor, text: str, subject: str, tgt: torch.Tensor | None):
        """prefix ids + text (+ target, teacher-forced). Returns the sequence, the
        positions of the subject's last token inside `text`, and the index whose
        output predicts the first target token."""
        tok = self.lab.tok
        body = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.lab.device)
        pos, start = [], 0
        while True:
            i = text.find(subject, start)
            if i < 0:
                break
            n = len(tok(text[: i + len(subject)], add_special_tokens=False)["input_ids"])
            pos.append(prefix.shape[1] + n - 1)
            start = i + len(subject)
        if not pos:
            raise ValueError(f"subject {subject!r} must appear in {text!r}")
        ids = torch.cat([prefix, body], 1)
        full = torch.cat([ids, tgt[None, :-1]], 1) if tgt is not None and len(tgt) > 1 else ids
        return full, pos, ids.shape[1] - 1

    @torch.no_grad()
    def _leak(self, nb_items, tgt) -> list[float]:
        """For each neighbour, P(target) as the next token in its chat-form prompt."""
        return [self._p_answer(ids[:, :last + 1], self._target_str) for _, (ids, _, last) in nb_items]

    @torch.no_grad()
    def _p_answer(self, ids: torch.Tensor, target: str) -> float:
        """P(next words = target), counting both ' Rome' and the chat model's
        favourite markdown form ' **Rome'."""
        tok, m = self.lab.tok, self.lab.forward
        t_sp = tok(target, add_special_tokens=False)["input_ids"][0]
        star = tok(" **", add_special_tokens=False)["input_ids"]
        t_ns = tok(target.strip(), add_special_tokens=False)["input_ids"][0]
        p1 = m(ids).logits[0, -1].float().softmax(-1)
        total = float(p1[t_sp])
        if len(star) == 1:
            ids2 = torch.cat([ids, torch.tensor([star], device=ids.device)], 1)
            p2 = m(ids2).logits[0, -1].float().softmax(-1)
            total += float(p1[star[0]]) * float(p2[t_ns])
        return total

    def _fill_q(self, prompt: str) -> str:
        return f'Finish this sentence: "{prompt} ..."'

    @torch.no_grad()
    def _general_ref(self, n_tokens: int = 24):
        """Greedy answers to unrelated questions + the model's distribution along them."""
        ref = []
        for q in GENERAL:
            ids = self._chat_ids(q)
            out = self.lab.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                          max_new_tokens=n_tokens, do_sample=False,
                                          **getattr(self.lab, "gen_kwargs", {}))
            lp = self.lab.forward(out).logits[0, ids.shape[1] - 1:-1]
            ref.append({"q": q, "ids": out, "start": ids.shape[1],
                        "lp": lp.float().log_softmax(-1).half(),
                        "answer": self.lab.clean(self.lab.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False))})
        return ref

    @torch.no_grad()
    def _damage(self, ref):
        """Mean per-token KL(before || after) along the original answers, plus new answers."""
        detail = []
        for r in ref:
            lp_new = self.lab.forward(r["ids"]).logits[0, r["start"] - 1:-1]
            lp_new = lp_new.float().log_softmax(-1)
            lp_old = r["lp"].float()
            kl = float((lp_old.exp() * (lp_old - lp_new)).sum(-1).mean())
            row = {"q": r["q"], "kl": round(kl, 4), "before": r["answer"]}
            if kl > 0.02:  # only regenerate when something actually moved
                row["after"] = self.lab.generate(r["q"], max_new_tokens=24)
            detail.append(row)
        return sum(d["kl"] for d in detail) / len(detail), detail

    @torch.no_grad()
    def probe(self, prompt: str, target: str, question: str | None, control: str | None) -> dict:
        lab = self.lab
        body = lab.tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(lab.device)
        ids = torch.cat([self._chat_ids(question or self._fill_q(prompt)), body], 1)
        p = lab.forward(ids).logits[0, -1].float().softmax(-1)
        t0 = lab.tok(target, add_special_tokens=False)["input_ids"][0]
        v, i = p.topk(6)
        out = {"p_target": round(self._p_answer(ids, target), 4),
               "top": [{"tok": lab.decode_tok(t), "p": round(x, 4)} for x, t in zip(v.tolist(), i.tolist())]}
        if question:
            out["answer"] = lab.generate(question, max_new_tokens=60)
        if control:
            out["control"] = lab.generate(control, max_new_tokens=40)
        return out

    # ---------------------------------------------------------------- the edit
    def rewrite(self, subject: str, prompt: str, target: str, layer: int,
                question: str | None = None, control: str | None = None,
                steps: int | None = None, lr: float = 0.5, kl_weight: float = 0.0625,
                clamp: float = 4.0, max_damage: float = 0.3) -> dict:
        lab = self.lab
        if not target.startswith(" "):
            target = " " + target
        if subject not in prompt:
            raise ValueError(f"the subject {subject!r} must appear in the prompt")
        self._target_str = target
        steps = steps or getattr(lab, "edit_steps", 40)
        if layer not in lab.editable_layers():
            raise ValueError(f"layer {layer} can't be edited for {lab.display}")
        with lab.lock:
            t_start = time.time()
            self.log = []
            say = self.log.append
            say("Asking the unedited model the test questions…")
            before = self.probe(prompt, target, question, control)
            say("Recording answers to 8 unrelated questions (to detect collateral damage later)…")
            ref = self._general_ref()
            tgt = torch.tensor(lab.tok(target, add_special_tokens=False)["input_ids"], device=lab.device)
            bos = lab.encode("", chat=False)[:, :1]

            # Training sequences: raw text in a few contexts, plus chat form
            # (user asks, the model's answer starts with the prompt), so the new fact
            # shows up both in plain completion and when you ask her.
            items = [self._item(bos, ctx.format(prompt), subject, tgt) for ctx in CONTEXTS]
            for q in filter(None, [question, self._fill_q(prompt)]):
                items.append(self._item(self._chat_ids(q), prompt, subject, tgt))

            say(f"Step 1: reading the key at layer {layer}, at the last token of '{subject}'…")
            # ---- 1. the key: activations at the subject's last token, averaged
            keys, vals = [], []
            for full, pos, _ in items:
                kk, vv = self._read(full, layer)
                keys += [kk[p].float() for p in pos]
                vals += [vv[p].float() for p in pos]
            k = torch.stack(keys).mean(0)
            v0 = torch.stack(vals).mean(0)  # what the layer normally writes there
            down = lab.edit_module(layer)

            # "essence": keep what the subject IS unchanged
            ess, ess_pos, ess_last = self._item(self._chat_ids(f"What is {subject}?"),
                                                f"{subject} is a", subject, None)
            with torch.no_grad():
                ess_ref = lab.forward(ess).logits[0, ess_last].float().log_softmax(-1)

            say("Step 2: gradient descent for the new value vector (target: '" + target.strip() + "')…")
            # ---- 2. optimise delta (added to the MLP output at the subject token)
            delta = torch.zeros_like(v0, requires_grad=True)
            opt = torch.optim.Adam([delta], lr=lr)
            state = {"pos": []}

            def hook(mod, args, out):
                out = out.clone()
                for p in state["pos"]:
                    out[0, p] = out[0, p] + delta.to(out.dtype)
                return out

            h = down.register_forward_hook(hook)
            curve = []
            try:
                with torch.enable_grad():
                    for step in range(steps):
                        opt.zero_grad()
                        nll, probs = 0.0, []
                        for full, pos, last in items:
                            state["pos"] = pos
                            logits = lab.forward(full).logits[0].float()
                            lp = logits[last:last + len(tgt)].log_softmax(-1)
                            tok_lp = lp.gather(1, tgt[:, None]).squeeze(1)
                            nll = nll + (-tok_lp.sum())
                            probs.append(float(tok_lp.detach().sum().exp()))
                        nll = nll / len(items)
                        state["pos"] = ess_pos
                        ess_lp = lab.forward(ess).logits[0, ess_last].float().log_softmax(-1)
                        kl = F.kl_div(ess_lp, ess_ref, log_target=True, reduction="sum")
                        loss = nll + kl_weight * kl + 1e-3 * delta.pow(2).sum() / v0.pow(2).sum()
                        mean_p = sum(probs) / len(probs)
                        msg = f"   step {step + 1}: P(target) = {mean_p:.3f}"
                        if self.log and self.log[-1].startswith("   step"):
                            self.log[-1] = msg
                        else:
                            say(msg)
                        curve.append({"step": step, "loss": round(float(loss.detach()), 4),
                                      "p": round(mean_p, 4), "kl": round(float(kl.detach()), 4)})
                        if mean_p > 0.95:
                            break
                        loss.backward()
                        opt.step()
                        with torch.no_grad():  # keep delta a sensible size
                            mx = clamp * v0.norm()
                            if delta.norm() > mx:
                                delta.mul_(mx / delta.norm())
            finally:
                h.remove()
            delta = delta.detach()

            # ---- 3. rank-one update into the weights
            # neighbours: similar subjects whose facts must NOT change
            say(f"Step 3: asking {lab.display} for similar subjects to protect…")
            neighbors = self._neighbors(subject)
            say("   protecting: " + ", ".join(neighbors))
            nb_items, nb_keys = [], []
            for nb in neighbors:
                for it in (self._item(bos, prompt.replace(subject, nb), nb, None),
                           self._item(self._chat_ids(self._fill_q(prompt.replace(subject, nb))),
                                      prompt.replace(subject, nb), nb, None)):
                    kk = self._read(it[0], layer)[0]
                    nb_keys += [kk[p] for p in it[1]]
                nb_items.append((nb, it))
            protect = torch.stack(nb_keys) if nb_keys else None
            leak_before = self._leak(nb_items, tgt)

            say(f"   solving the rank-one weight update (covariance of {self._key_bank(layer).shape[1]:,} ordinary keys + neighbours)…")
            cinv_k = self._cinv(layer, k, protect=protect)
            u = cinv_k / (cinv_k @ k)
            e = {"id": uuid.uuid4().hex[:8], "subject": subject, "prompt": prompt,
                 "target": target, "layer": layer, "created": time.strftime("%Y-%m-%d %H:%M"),
                 "delta_norm": round(float(delta.norm()), 3), "v_norm": round(float(v0.norm()), 3),
                 "delta": delta.cpu(), "u": u.cpu()}
            self._apply(e)
            self.edits.append(e)
            self._save()

            say("Step 4: weights edited. Checking unrelated answers and neighbours for damage…")
            # ---- 4. did we break anything else?
            damage, damage_detail = self._damage(ref)
            leak_after = self._leak(nb_items, tgt)
            leaks = [{"subject": nb, "before": round(b_, 4), "after": round(a_, 4)}
                     for (nb, _), b_, a_ in zip(nb_items, leak_before, leak_after)]
            reverted = damage > max_damage
            if reverted:
                self.revert(e["id"])
            if reverted:
                say(f"Damage {damage:.3f} is over the limit {max_damage}: edit automatically reverted.")
            say("Asking the edited model the test questions…")
            after = self.probe(prompt, target, question, control)
            say(f"Done in {time.time() - t_start:.0f} s.")

            w = (u * k).abs()
            top_n = torch.argsort(w, descending=True)[:12] if lab.key_is_neurons else []
            return {
                "edit": {kk: vv for kk, vv in e.items() if kk not in ("delta", "u")},
                "before": before, "after": after, "curve": curve,
                "key_neurons": [{"idx": int(n), "weight": round(float(w[n] / w.sum()), 4)} for n in top_n],
                "key_share": round(float(w[top_n].sum() / w.sum()), 3) if len(top_n) else None,
                "damage": round(damage, 4), "damage_detail": damage_detail, "reverted": reverted,
                "neighbors": leaks,
                "max_damage": max_damage, "success": (not reverted) and curve[-1]["p"] > 0.5,
                "seconds": round(time.time() - t_start, 1),
            }
