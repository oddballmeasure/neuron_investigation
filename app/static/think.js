// Reasoning view: the model's hidden thinking, every control token, and how sure it was.
//
// Gemma 4 can "think" before answering. Its reply then looks like
//     <|channel>thought\n …reasoning… <channel|> answer <turn|>
// and the whole conversation is wrapped in control tokens (<|turn>user … <turn|>).
// The server returns every token of the transcript, labelled by section, plus the
// model's top alternatives at each step it generated.

const KIND_TEXT = {
  ctl: "control token", thought: "hidden thinking", text: "text",
  tool_call: "tool call", tool_response: "tool response",
};
let CHAT_HIST = [];

function thoughtBlock(text, open = false, label = "Thought") {
  if (!text) return "";
  const n = text.split(/\s+/).length;
  return `<details class="thought"${open ? " open" : ""}><summary>💭 ${label} <span class="hint">· ~${n} words</span></summary><div class="thought-text">${esc(text)}</div></details>`;
}

// ------------------------------------------------------------------ chat
function thinkModelApplied() {
  const ok = !!(INFO && INFO.thinking_ok);
  ["#c-think", "#s-think", "#ne-think"].forEach(s => { const el = $(s); if (!el) return; el.disabled = !ok; if (!ok) el.checked = false; });
  $("#c-think-hint").textContent = ok ? "" : `(${MT().mn} can't think in this app: its replies start directly as text)`;
  CHAT_HIST = []; $("#chatlog").innerHTML = "";
  const lm = $("#tm-lmin"); if (lm && INFO) { lm.max = INFO.n_layers - 1; $("#tm-pfrom").max = INFO.n_layers; }
  TM_TRACE = null; const rb = $("#tm-remap"); if (rb) rb.disabled = true;
  const out = $("#tm-out"); if (out) { out.classList.add("hidden"); $("#tm-status").innerHTML = ""; }
}

$("#c-new").onclick = () => { CHAT_HIST = []; $("#chatlog").innerHTML = ""; };
$("#chatgo").onclick = sendChat;
$("#chatin").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendChat(); } });

async function sendChat() {
  const q = $("#chatin").value.trim(); if (!q) return;
  $("#chatin").value = "";
  const think = $("#c-think").checked, multi = $("#c-multi").checked;
  const msgs = (multi ? CHAT_HIST : []).concat([{ role: "user", content: q }]);
  const log = $("#chatlog");
  log.insertAdjacentHTML("beforeend", `<div class="msg u">${esc(q)}</div><div class="msg g"><span class="spin"></span> <span class="hint">${think ? "thinking…" : "writing…"}</span></div>`);
  const g = log.lastElementChild; log.scrollTop = log.scrollHeight;
  const t0 = Date.now(), timer = setInterval(() => { const h = $(".hint", g); if (h) h.textContent = `${think ? "thinking" : "writing"}… ${Math.round((Date.now() - t0) / 1000)} s`; }, 1000);
  try {
    const r = await api("/api/generate", { messages: msgs, thinking: think, trace: true, max_new_tokens: +$("#c-max").value });
    CHAT_HIST = msgs.concat([{ role: "assistant", content: r.answer }]);
    renderReply(g, r, q);
  } catch (e) { g.textContent = e.message; }
  clearInterval(timer);
  log.scrollTop = log.scrollHeight;
}

function renderReply(g, r, q) {
  const think = r.sections.filter(s => s.kind === "thought").map(s => s.text).join("\n\n");
  const tools = r.sections.filter(s => s.kind !== "thought");
  const warn = r.cut_off_while_thinking ? `<p class="warn">Ran out of tokens while still thinking: raise “max tokens” to see the answer.</p>`
    : r.stopped === "length" ? `<p class="warn">Stopped at the token limit.</p>` : "";
  g.innerHTML = `${thoughtBlock(think, true)}
    ${tools.map(s => `<div class="toolsec"><b>${KIND_TEXT[s.kind]}</b><pre>${esc(s.text)}</pre></div>`).join("")}
    <div class="answer">${esc(r.answer) || '<span class="hint">(no visible answer)</span>'}</div>${warn}
    <div class="msgbar"><span class="hint">${r.n_gen} tokens generated${think ? ` (${r.kinds.slice(r.n_prompt).filter(k => k === "thought").length} of them thinking)` : ""} · ${r.tok_per_s} tok/s · ${r.n_prompt} in the prompt</span>
      <button class="b-trace">🔬 Every token</button>
      <button class="b-map">🧠 Map thoughts to neurons</button>
      <button class="b-pass">🧬 Open the passes</button>
      <button class="b-probe">Probe the whole conversation ▶</button>
      <button class="b-q">Probe the question only</button></div>
    <div class="tracebox hidden"></div>`;
  $(".b-trace", g).onclick = () => {
    const box = $(".tracebox", g);
    if (box.classList.toggle("hidden")) return;
    if (!box.innerHTML) renderTrace(box, r);
  };
  $(".b-probe", g).onclick = () => probeIds(r.ids, r.tokens, r.ids.length - 1);
  $(".b-map", g).onclick = () => mapTrace(r, q);
  $(".b-pass", g).onclick = () => openPasses(r, q);
  $(".b-q", g).onclick = () => { $("#prompt").value = q; $("#chat").checked = true; showTab("probe"); runProbe(); };
}

function renderTrace(box, r) {
  const N = r.tokens.length;
  box.innerHTML = `<div class="tracectl">
      <span class="legend"><span class="tt k-ctl">control</span> <span class="tt k-thought">thinking</span> <span class="tt k-text">answer</span> <span class="tt k-text pre">prompt</span> <span class="tt k-tool_call">tool</span></span>
      <label class="chk"><input type="checkbox" class="t-conf"> colour by confidence</label>
      <label class="chk"><input type="checkbox" class="t-pre" checked> show the prompt</label></div>
    <p class="hint">This is exactly what ${MT().mn} read and wrote, token by token. Hover a generated token to see what else it considered; click it to probe the moment it was chosen.</p>
    <div class="tracestrip"></div><div class="tinfo hint">hover a token…</div>`;
  const strip = $(".tracestrip", box), info = $(".tinfo", box);
  const draw = () => {
    const conf = $(".t-conf", box).checked, pre = $(".t-pre", box).checked;
    let h = "";
    for (let i = pre ? 0 : r.n_prompt; i < N; i++) {
      const k = r.kinds[i], gen = i >= r.n_prompt, t = r.tokens[i];
      let style = "";
      if (conf && gen && r.alts[i - r.n_prompt]) {
        const p = r.alts[i - r.n_prompt][0][1];
        style = ` style="background:hsla(${Math.round(120 * p)},70%,45%,${0.15 + 0.5 * (1 - p)})"`;
      }
      const body = k === "ctl" ? esc(t.replace(/\n/g, "↵")) : esc(t);
      h += `<span class="tt k-${k}${gen ? " gen" : " pre"}" data-i="${i}"${style}>${body}</span>`;
    }
    strip.innerHTML = h;
  };
  draw();
  $$("input", box).forEach(el => el.onchange = draw);
  strip.onmouseover = e => {
    const el = e.target.closest(".tt"); if (!el) return;
    const i = +el.dataset.i, gen = i >= r.n_prompt, a = gen ? r.alts[i - r.n_prompt] : null;
    let h = `token ${i} <span class="tokpill">${showTok(r.tokens[i])}</span> · id ${r.ids[i]} · ${KIND_TEXT[r.kinds[i]] || r.kinds[i]}${gen ? "" : " (prompt)"}`;
    if (a) {
      h += `<div class="alts">${a.map(([tok, p], j) => `<span class="${j === 0 ? "chosen" : ""}">${showTok(tok)} <b>${(p * 100).toFixed(1)}%</b></span>`).join("")}</div>`;
    }
    info.innerHTML = h;
  };
  strip.onclick = e => {
    const el = e.target.closest(".tt"); if (!el) return;
    const i = +el.dataset.i;
    if (i < 1) return;
    // probe everything BEFORE this token: the last position's prediction is this very choice
    probeIds(r.ids.slice(0, i), r.tokens.slice(0, i), i - 1, r.tokens[i]);
  };
}

// ------------------------------------------------------------------ probe a transcript
async function probeIds(ids, tokens, sel, chosen) {
  const lim = (INFO && INFO.max_probe_tokens) || 1024;
  if (ids.length > lim) {
    if (!confirm(`This transcript has ${ids.length} tokens; the Probe takes the first ${lim}. Probe those?`)) return;
    ids = ids.slice(0, lim); tokens = tokens.slice(0, lim); sel = Math.min(sel, lim - 1);
  }
  $("#prompt").value = tokens.join("");
  $("#chat").checked = false;
  showTab("probe");
  const b = $("#run"); b.disabled = true; b.innerHTML = `<span class="spin"></span> probing ${ids.length} tokens…`;
  try {
    PROBE = await api("/api/analyze", { ids });
    PROBE.chosen = chosen || null;
    selTok = Math.min(sel, PROBE.tokens.length - 1);
    $("#probe-out").classList.remove("hidden");
    renderProbe();
    const el = $(`#tokens .tok[data-i="${selTok}"]`); if (el) el.scrollIntoView({ block: "nearest" });
  } catch (e) { alert(e.message); }
  b.disabled = false; b.textContent = `Run through ${MT().mn} ▶`;
}

// probe extras: legend + "what it actually chose"
function probeExtras() {
  const P = PROBE, kinds = P.kinds || [];
  const has = new Set(kinds);
  $("#probe-legend").innerHTML = (has.has("thought") || has.has("ctl") ? `<span class="legend"><span class="tok k-ctl">control token</span> <span class="tok k-thought">hidden thinking</span> <span class="tok">text</span></span>` : "")
    + (P.truncated ? ` <span class="warn">cut to the first ${P.tokens.length} tokens</span>` : "")
    + (P.chosen ? ` <span class="hint">· the next token ${MT().mn} actually wrote was <span class="tokpill">${showTok(P.chosen)}</span></span>` : "");
}
