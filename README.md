# Neuron Explorer

A local web UI for learning how a large language model works, neuron by neuron, on your RTX 4080.
It runs any of three very different open models, switchable from the header:

| | **Gemma 4 12B** (Google DeepMind) | **Inkling-2-Mini** (Thinking Machines Lab) | **Qwen3.5 9B** (Alibaba Qwen) |
|---|---|---|---|
| Kind | dense transformer | looped mixture-of-experts | dense transformer, hybrid linear attention |
| Attention | sliding window + global | sliding window + global | 3 of 4 layers *Gated DeltaNet* (fixed-size memory), every 4th full attention |
| Layers | 48 | 24 physical, layers 6–17 run 3× → **48 virtual** | 32 |
| MLP | gated-GELU MLP, 15,360 neurons | 128 experts × 1,152 neurons, 8 per token | SwiGLU MLP, 12,288 neurons |
| "Neuron" in the app | `L42·N10158` | `L5·E91·U112` = layer 5, expert 91, unit 112 | `L20·N4821` |
| Size | 12B, loaded 4-bit NF4 (~8 GB VRAM) | 26.1B total / 3.1B active; experts kept packed NVFP4/MXFP8 (GPU + CPU RAM), rest bf16 | 9B, loaded 4-bit NF4 (~8 GB VRAM) |
| Speed here | fast | ~3.5 tokens/s | ~16 tokens/s; a 160-token prompt analyses in under 1 s |
| License | Apache 2.0 | Apache 2.0 | Apache 2.0 |

### Using several models at once

**Each browser tab picks its own model** (the switcher in the header only changes *that* tab), so you can
keep Gemma in one tab and Qwen in another and use both. Only one model fits on the 16 GB GPU at a time,
so the server swaps on demand:

* Every request says which model its tab uses (`X-Model` header). If that model isn't the one on the GPU,
  the request waits for running requests to finish, swaps, then runs. A small "Moving … onto the GPU" pill
  shows while that happens.
* The model that steps aside is **parked in CPU RAM** (Gemma and Qwen, ~8 GB each), so swapping back takes
  ~2–4 seconds instead of ~40 s from disk. Parking is bit-exact (tested). It only parks if at least 4 GB of
  RAM stays free; otherwise the model is unloaded and reloads from disk next time.
* Inkling is never parked (it already uses ~8 GB of RAM). Loading Inkling frees the parked models too, and
  leaving it unloads it.
* An atlas build or a fact rewrite keeps the GPU for its model until it's done: tabs using another model
  get a "GPU busy" message meanwhile.
* The header shows each model's state (*on GPU* / *in RAM*).

The server remembers the last model used (`data/last_model.txt`) and loads it at start; `$env:NEURON_MODEL="inkling"` forces one.

## Setup

Needs Python 3.11+ and ~65 GB of disk for all three models (download only the ones you want).

| | Windows / Linux + NVIDIA GPU | Mac with Apple Silicon (M1–M4) |
|---|---|---|
| Runs on | CUDA, models loaded in 4-bit NF4 | the Apple GPU (MPS), models loaded in bfloat16 (bitsandbytes 4-bit is NVIDIA-only) |
| Memory | 16 GB VRAM (tested on an RTX 4080) | Qwen ~18 GB, Gemma ~24 GB of unified memory: 32 GB Mac for Qwen, 48 GB+ recommended for Gemma |
| Models | Gemma, Qwen, Inkling | Gemma, Qwen (Inkling's packed experts need CUDA) |
| Tested | yes | written for it, not yet tested on a real Mac; macOS 14+ needed for bfloat16 on the GPU |

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\hf.exe download google/gemma-4-12B-it --local-dir models/gemma-4-12B-it
.\.venv\Scripts\hf.exe download Qwen/Qwen3.5-9B --local-dir models/Qwen3.5-9B
.\.venv\Scripts\hf.exe download thinkingmachines/Inkling-2-Mini --local-dir models/Inkling-2-Mini --exclude "mtp.safetensors"
.\start.ps1
```

**Mac (Terminal)**

```bash
python3 -m venv .venv
.venv/bin/pip install torch
.venv/bin/pip install -r requirements.txt
.venv/bin/hf download google/gemma-4-12B-it --local-dir models/gemma-4-12B-it
.venv/bin/hf download Qwen/Qwen3.5-9B --local-dir models/Qwen3.5-9B
chmod +x start.sh && ./start.sh
```

Then open http://127.0.0.1:8000. Gemma may ask you to accept its license on Hugging Face first
(`hf auth login`). The first time a model starts it builds its neuron atlas (~10 minutes on the 4080; the
Wikipedia text for it, `data/wiki.txt`, is downloaded automatically). `NEURON_DEVICE=cuda|mps|cpu` forces a
device, `NEURON_MODEL=gemma|qwen|inkling` the first model.

## What's here

| Path | What |
|---|---|
| `models/gemma-4-12B-it/` | Gemma weights (24 GB, Apache 2.0) |
| `models/Qwen3.5-9B/` | Qwen weights (19 GB, Apache 2.0; includes a small vision encoder the app doesn't use) |
| `models/Inkling-2-Mini/` | Inkling weights (20 GB, Apache 2.0; the optional `mtp.safetensors` speculative-decoding head was not downloaded) |
| `app/lab.py` | **Model-agnostic interpretability code**: probe, logit lens, neuron inspector, ablation, steering, concept finder, atlas. Heavily commented, worth reading |
| `app/gemma.py` | Gemma adapter: 4-bit loading, hooks on `down_proj`, rank-one edits of `W_down` |
| `app/inkling.py` | Inkling adapter: loads everything but the experts through transformers, runs the 128 experts per layer from their **packed** 4/8-bit weights (unpacking only the routed ones on the GPU), tracks the 48 virtual layers of the loop, records sparse expert activations |
| `app/qwen.py` | Qwen adapter: a small subclass of the Gemma one (same 4-bit loading and neuron hooks; Qwen's tokens, chat format with thinking off, and `<\|endoftext\|>` as the first token) |
| `app/moe.py` | Mixture-of-experts engine used by Inkling: unpacks only the routed experts on the GPU, records/steers expert neurons, keeps weights on GPU → pinned RAM → memory-mapped SSD as space allows |
| `app/passes.py` | Passes tab: per-pass logit lens and update sizes, one pass in depth (attention / MLP / neuron pushes on the chosen token, from one backward pass), and re-generation with neuron edits limited to chosen passes |
| `app/editing.py` | "Rewrite a fact" (simplified ROME), works on every model |
| `app/server.py` | FastAPI server; swaps models between the GPU and RAM per request (`X-Model` header); `POST /api/model {"key": "inkling"}` loads one |
| `app/static/` | The web UI (plain HTML/JS/CSS) |
| `app/corpus.py`, `app/fetch_wiki.py` | Text for the neuron atlas (hand-written snippets + 1,500 Wikipedia paragraphs, fetched into `data/wiki.txt` on the first atlas build) |
| `app/device.py` | Picks CUDA / Apple GPU (MPS) / CPU and whether to load in 4-bit |
| `start.ps1`, `start.sh` | Start scripts (Windows / Mac & Linux) |
| `data/atlas.pt`, `data/atlas_inkling.pt`, `data/atlas_qwen.pt` | Top activating examples for every neuron of each model (built automatically on first start, rebuild from the UI; not in git) |
| `data/neuron_edits_<model>.json` | Saved permanent neuron edits (Edit neurons tab) |

## Tabs

1. **Learn**: the pipeline (tokenizer → embedding → layers → unembedding), anatomy of a neuron, how researchers interpret neurons. With Inkling loaded it also explains mixture-of-experts routing and the loop.
2. **Probe**: run any text; see tokens, next-token probabilities, the top neurons at each token, a layer × token activity heatmap and the logit lens.
3. **Neuron inspector**: activations on your prompt, top atlas examples, tokens it promotes/suppresses, tokens it reads, ablation/amplification, and an explanation written by the model itself. For Inkling you can type expert + unit, and see which virtual layers share the neuron's weights (loop passes).
4. **Steering lab**: edit neurons *while the model writes* (set / scale / add) and compare normal vs steered output. The concept finder turns a few words ("Paris, France, the Seine…") into a set of neurons to clamp. Nothing on disk changes. Qwen's neurons are more mixed than Gemma's, so it works best with short concepts ("Paris, the Eiffel Tower"), about 60 neurons and strength ×1.75 (the defaults when Qwen is loaded): at ×1.5 nothing changes, from ×2 the text starts looping.
5. **Edit neurons**: *saved* neuron edits that stay on for everything the model does in the app (Probe, Chat, Steering, explanations) until you switch them off. Kinds: **silence** (×0), **weaken** (×0.5), **amplify** (×N), **invert** (×−1), **always on** (clamp to the neuron's atlas peak × N) and **nudge** (+N), for one neuron or a whole concept found by the concept finder ("boost Paris", "silence anger"). You can also save the Steering lab's edits, or use "Edit permanently" in the inspector. Each edit has an on/off switch, the header shows when edits are on, and a test compares the original vs the edited model on any prompt. Like steering they are hooks in the forward pass, so `models/` never changes and switching off restores the original output exactly (tested). Stored per model in `data/neuron_edits_<model>.json`; the atlas is always built from the unedited model. Tested settings: Gemma, Paris concept, 30 neurons in layers 10–40 at peak ×3 → "A perfect weekend would be spent in Paris…" (×1 does nothing, ×5 turns to gibberish); Qwen, "Paris, the Eiffel Tower", 60 neurons at ×1.75 → the Eiffel Tower and the Louvre turn up even in "What should I cook tonight?". Not tested on Inkling yet (supported in the code).
6. **Rewrite a fact**: *permanent* weight editing (simplified ROME) with neighbour protection and an automatic damage check that reverts edits which break unrelated answers. Gemma: rank-one update of `W_down` (layer 16 works well). Inkling: the router spreads a layer's MLP over 128 experts, so the edit is a rank-one linear patch beside the whole expert block, only on layers outside the loop (0–5, 42–47). Qwen: like Gemma (layer 8 is a good start). Edits live in `data/weight_edits*.pt`, are re-applied on start-up and revert exactly; `models/` is never modified.
7. **Layers**: the strongest and the most *selective* neurons in each layer (selective ones are usually easiest to interpret). Inkling's loop passes are colour-coded.
8. **Chat**: talk to the model (multi-turn), with **thinking mode** on by default for Gemma and Qwen. Each reply shows the model's hidden reasoning (Gemma's `<|channel>thought … <channel|>` section, Qwen's `<think>`), and **🔬 Every token** shows the raw transcript exactly as the model read and wrote it: every control token (`<bos>`, `<|turn>`, `<turn|>`, `<|think|>`, `<|channel>`…) highlighted, thinking vs answer vs prompt colour-coded, optional colouring by confidence, and on hover the top-5 alternatives at that step. Click a token to open the Probe on everything *before* it, i.e. the moment the model chose it (neurons, logit lens, next-token odds; e.g. at "Check" Gemma was split 24 % / 24 % between "A" and "Check"). **Probe the whole conversation** sends the full transcript, thinking included (up to 1,024 tokens; ~5 s). In the Probe, thought tokens are purple and control tokens orange; you can also paste or edit a raw transcript with control tokens in the Probe box (they are read as the real tokens). Steering lab and Edit neurons have a "💭 let it think" option that shows both versions' reasoning. Without thinking, the app pre-fills an empty thought (`<|channel>thought
<channel|>`), which is how Gemma's template turns thinking off. Inkling replies without thinking here.
9. **Thoughts**: *from thought to neuron.* Ask something that needs reasoning (or send a Chat reply here with **🧠 Map thoughts to neurons**). The transcript (prompt, hidden thinking, answer) is run through the model once (~3 s) and cut into **steps** (lines/sentences). For each step you get the neurons **most specific** to it (more active there than over the rest of the reply) or **strongest** on it, each labelled with the atlas contexts where it peaks and the words its output pushes towards, plus the step's activity per layer. Click a token for its neurons, the logit-lens path of the next-word prediction and the alternatives the model weighed. Click a neuron to go the other way: every token where it fires is lit up in orange, with a sparkline over the whole transcript and the steps where it fires most; then **Silence** or **Boost** it to re-run the thinking with that one neuron edited and compare both reasonings. Scores are activation ÷ the neuron's atlas peak, relative to the whole reply. By default **nothing is filtered**: every layer, no cap, "pushes towards" labels on every neuron. Three optional **filters** (then *Re-map*, a few seconds, no re-thinking): **cap scores** at ~3× the atlas peak, which hides the few "massive activation" neurons (e.g. L10·N6099, up to 180× its usual level on formatting tokens) that otherwise top almost every list; **from layer** 8 to skip the early layers, which mostly track spelling and token identity; and **"pushes towards" from layer** 36, since before the last layers a neuron's direct effect on the output is mostly noise (random-looking multilingual tokens). The example below used all three. **Several neurons at once**: type a comma-separated list (`L29·N4313, L37·N8747, 15:8629`; also `L29N4313`, `29/4313`, Inkling `L5·E91·U112`), click ➕ on a neuron's card, or add the selected step's top N; then silence them all (or scale them by any factor) and **Re-think**. The new reasoning is shown next to the original, and **🧠 Map the edited reasoning** re-evaluates the new transcript with the same neurons held at zero (*← back to the original* returns to the unedited map). Example: silencing the top 5 neurons of "The sum of the costs is $1.10" made Gemma merge that step with the next one ("The sum of the costs is $x + (x + 1.00) = 1.10$"). Example: in the bat-and-ball puzzle, L29·N4313 lights up on "cost", "costs", "Total Cost" and "$1.10" throughout; silencing it makes Gemma drop the "The sum of the costs is $1.10" step from its reasoning (it still gets 5 cents). Neurons are often polysemantic, so read labels as hints, not definitions.
10. **Passes**: *every forward pass, layer by layer.* A pass is one trip through all 48 layers that writes one token, so a reply with 300 tokens of thinking is 300 passes. Write a reply here (thinking on or off) or send one from Chat (**🧬 Open the passes**) or Thoughts. It's a separate step because it costs extra time: the finished transcript is run through the model once more (~1 s for 300 tokens; causal attention means this reproduces what every pass saw). **The map**: passes left to right, layers top (L0) to bottom (L47), coloured by how likely the token that was finally written already is at that layer (logit lens), or by its rank, by whether the layer's own top guess is already that token, by update size or by neurons on; a green tick marks the layer from which each token was settled. Hover for details. **One pass** (click it, ~1 s: the pass is re-run with gradients on): per layer, what the layer would say (top 3), the written token's probability and rank, its lens margin over the final runner-up, how much the layer's **attention** and **MLP** pushed the final choice (first-order: output × gradient of the margin), the update size, the neurons on, and the neurons pushing **for** (green) and **against** (red) the written token; click a row for all of them with their atlas labels. **Pass edits**: click a neuron to silence, scale, set or add to it **only in chosen passes** (this pass, from this pass on, every pass, or every pass plus the prompt), or type a list (`L41·N4261, 37:8747`) with a pass range, then **Re-run**: everything before the first edited pass is kept and the model carries on from there (greedy, edits applied by position). The result is compared with the original (first changed pass, both reasonings), and **🧬 Explore the edited run's passes** maps the new transcript with the same edits applied. Example: silencing L41·N4261 only in the pass that writes "Mercury" changes nothing; silencing it in that pass *and while reading the prompt* makes Gemma answer "Venus". The later passes see the prompt through attention, so a neuron's effect often lives in what it did on the prompt's tokens. Dense models only (Gemma, Qwen).

## Notes

* Gemma: neuron = one of the 15,360 units between `gate_proj/up_proj` and `down_proj`; value = `gelu(gate) * up`, captured with a forward-pre-hook on `down_proj`. Nice first neuron: **Layer 42 · Neuron 10158**, a "European city name" neuron.
* Inkling: neuron = one hidden unit of one expert; value = `routing weight × softcap(gate)·sigmoid(gate)·softcap(up)`, which is exactly 0 when the router didn't pick that expert. The expert code was checked against transformers' own dequantisation (≤0.5 % difference, i.e. bf16 rounding), forward and backward.
* Inkling's chat replies are generated with thinking effort 0 and the reply started directly as text, so you see the answer without the hidden reasoning block. Raw-text prompts get `<|begin_of_text|>` in front (it makes predictions much sharper).
* Qwen: neuron = `silu(gate) * up`, one of 12,288 per layer. Its linear-attention layers run transformers' plain-PyTorch fallback on Windows (the `flash-linear-attention` Triton kernels aren't available), which is correct but slower than the optimised kernels. Chat replies are generated with thinking turned off. A fact edit (Eiffel Tower → Rome, layer 8) takes ~50 s and leaves the 12 protected neighbour landmarks untouched.
* Memory: Inkling needs ~8 GB of experts on the GPU plus ~8 GB pinned in RAM. With other GPU/RAM-heavy apps open (e.g. ComfyUI) the atlas build can slow down a lot, because Windows quietly spills a full GPU into system RAM; the atlas now frees PyTorch's cache every 25 snippets and the expert placement keeps 4 GB of VRAM spare. Inkling's atlas (`data/atlas_inkling.pt`) hasn't been built yet: switch to Inkling and it builds automatically (~15 min).
* transformers can only run Inkling's NVFP4 experts natively on Blackwell (RTX 50xx) GPUs and would otherwise unpack them to ~50 GB of bf16; `app/inkling.py` is what makes it fit on a 4080.
