# LLM Inference Visualizer (X-Ray)

A local-first Electron desktop visualizer and patched `llama.cpp` telemetry server that lets you peer inside local LLMs as they run — using **real measured data only** (no simulated or faked numbers).

```text
[ Attach Mode ]  Read-only HTTP API + GGUF header + OS metrics
                 (works with llama-server, LM Studio, Unsloth Studio, Strata, Ollama)

[ X-Ray Mode  ]  Patched llama.cpp server (CUDA) --SSE / HTTP--> Electron Live X-Ray UI
                 - Live per-layer activation stats (norm, mean, std, max|x|, ms)
                 - 3D projected vector trajectory + PCA Topic Landmarks + Contrast Probe
                 - GPU Logit Lens (top-5 token guesses across sampled layers)
                 - On-demand 64x64 dequantized weight heatmaps
                 - Single-token Slow-Mo Layer Replay (0 -> N-1)
                 - Live Thinking vs. Answering split & Inner Loop state machine
```

---

## Core Principles

- **Real data only:** Every bar, number, and trajectory comes from live measurements. Unavailable values explicitly state why.
- **Honest limits:** The 3D vector path is clearly labeled as a `64 → 3` projection (flattening thousands of dimensions loses information), Logit Lens is labeled interpretive, and quantized weight heatmaps are labeled approximate.
- **Visible observer cost:** Capture defaults to `Light` or `Off`, with `Full` mode sub-options (`Logit Lens`, `Stream matmuls`, `attn_residual`) toggleable before launch and live tok/s always shown.
- **Privacy & loopback security:** Keys stay in the Electron main process (encrypted via OS `safeStorage` or per-launch throwaway key files deleted on exit). Prompts and outputs are never persisted to disk or written to diagnostics/logs. X-Ray endpoints (`/xray/events`, `/xray/weight-heatmap`) enforce loopback-only, Bearer-only auth (fail closed with no key), and zero CORS headers.

---

## Repository Structure

```text
.
├── src/
│   ├── core/          # Engine discovery, GGUF reader, SSE parser, X-Ray runtime, PCA & contrast math
│   ├── main/          # Electron main process, IPC handlers, safeStorage keys, process guardian
│   ├── preload/       # Context-isolated IPC bridge
│   └── renderer/      # UI (Model layers, Live X-Ray 30fps canvases, Operations)
├── engines/           # Modular engine adapters (llamacpp-xray, strata, openai-generic) & registry
├── xray/              # Patched llama.cpp C++ collector (xray.h, xray.cpp, xray.patch, EVENTS.md)
├── tests/             # Automated unit & integration tests (node --test)
├── scripts/           # Windows packaging helper
└── Start Visualizer.bat
```

---

## Quick Start (Windows)

1. Install **Node.js LTS** (Node 20+).
2. Install dependencies once:
   ```powershell
   npm install
   ```
3. Launch from source:
   ```powershell
   npm start
   ```
   *(Or double-click `Start Visualizer.bat`.)*
4. Run the test suite:
   ```powershell
   npm test
   ```
5. Build & verify a 1-folder portable Windows `.exe` release (bundles `resources\xray\` + CUDA runtime DLLs + `SHA256SUMS.txt`):
   ```powershell
   npm run package:win
   powershell -ExecutionPolicy Bypass -File scripts\verify-package.ps1
   ```

---

## Building the Patched X-Ray `llama.cpp` Server (Windows + CUDA)

Attach mode works out of the box without building anything. To use **X-Ray Mode** (live layer activations, 3D vector trajectory, GPU Logit Lens, weight heatmaps), build the patched `llama-server.exe` from the pinned `llama.cpp` commit (`08c00f2becc85024ef5cb4d705e402bf9a65b0a0`) — or use the opt-in **Update & Rebuild llama.cpp** button inside the app.

See [xray/README.md](xray/README.md) for the exact clone, patch, and CUDA CMake build commands, and [xray/EVENTS.md](xray/EVENTS.md) for the full SSE event schema.

---

## Features

### Live X-Ray Tab
- **Capture Modes:** `Off` (counters & phases only), `Light` (per-layer `l_out` stats), and `Full` (3D vector projections + optional GPU Logit Lens, `MUL_MAT` weight activity, and `attn_residual`).
- **Live Layer Strip:** Real-time per-layer bars (`L2 norm`, `Max |x|`, `Std dev`, `Layer ms`, `Topic sep (cos)`, `Contrast A vs B`) with dynamic Full vs. Linear/SSM attention markers and exact hover readouts.
- **VRAM / RAM Offload Configurator & Budget Bar:** Reads exact GGUF tensor byte offsets (attention/dense vs. MoE experts) to plot a live pre-launch VRAM vs. RAM split bar against free GPU memory, with **Auto-fit** (`--fit on`) for safe 35B+ loading and **Manual** (`--fit off`, `-ngl`, `--n-cpu-moe`, `-ot .ffn_.*_exps.=CPU`) controls for experimenting.
- **3D Vector Path, Stacked Layers (2.5D) & Exact Layer Compute Grid:** Three independent views in one card: (1) **3D Trajectory** (orthogonal topic-centroid `64 → 3` PCA with crisp label pills and 95th-percentile scaling), (2) **Stacked Layers (2.5D)** (`Z = layer depth`, dot size = L2 norm, `All` or `Focus ±4 slices`, and vertical middle-layer topic beacons), and (3) **Layer Compute Grid (Exact)** (zero-projection physical layout of one layer's Residual/Norms, Attention Q/K/V/O or SSM, and Dense FFN or `16×16` MoE physical expert grid lighting up firing top-k experts live).
- **Contrast Probe (Set A vs. Set B):** Compare any two prompts (includes presets for Formal vs. Casual, Concise vs. Verbose, Safe vs. Refusal) to plot per-layer cosine divergence and the 3D separation vector.
- **Single-Token Slow-Mo Replay:** Records the latest token's layers, 3D points, and matmuls so you can scrub `Layer 0 → N-1` at 2 / 5 / 12 layers/s.
- **GPU Logit Lens:** Runs a batched `ggml_mul_mat` on the GPU against `output_norm.weight` and `output.weight` for 6 dynamically spaced layers (`L0 .. L(N-1)`), showing top-5 next-token guesses and probabilities.
- **Quantized Weight Heatmap (Click-to-Inspect):** On-demand `64×64` downsampled heatmap dequantized via `ggml` type traits — click any tensor row in **Model layers** or **Matrices Firing** to inspect it immediately.
- **MoE Expert Routing & Topic Specialization Map:** Live `Layers × Experts` router-weight grid; running **Probe Landmarks** on an MoE model automatically maps which `(Layer, Expert)` pairs specialize in each topic and highlights active domain specialists during live chat.
- **Opt-in Attention Spotlight (`-fa off`):** Taps `kq_soft_max-N` in `xray.cpp` when enabled before launch, averages head attention weights across KV positions (≤2048 tokens), and plots the top-16 attended prompt positions live (zero overhead when off).
- **Model & Quantization Fingerprint Diff:** Capture, export, import, and diff anonymized numeric-only run profiles (`llm-iv-fingerprint/v1` — per-layer `norm`, `ms`, `topic_sep`, `tok/s`, zero prompt/output text) to inspect quantization drift (e.g. `IQ4_XS` vs. `Q6_K`) or Dense vs. MoE differences.
- **Stage E1/E2 — In-RAM Layer & Activation Steering (Non-Destructive):** Adjust per-layer gain/mute (`0.0×`–`2.0×`) or capture full-dimensional Contrast Probe directions (`mean_B - mean_A`) inside `llama-server` and steer live with an `α` slider + unmistakable `STEERING ACTIVE` safety badge (`.gguf` on disk is never modified).
- **Stage E3 — Optional Heretic Workflow Wrapper:** Clean GUI wrapper for an optional local `p-e-w/heretic` CLI install (with `scripts/install-dependencies.ps1 -InstallHeretic` bundled in portable releases).
- **Built-in "How LLMs Work" Guide Tab:** Dedicated tab next to `Operations` with a **Simplified / Deep-Dive** toggle, live search bar, 13 visual diagram cards (including real research paper links, Stage E steering/Heretic mini-tutorial, and the "Evil Qwen" single-neuron case study), and direct references to every visualization in the app.
- **Contextual `ⓘ` Info Popovers:** Click the `i` button on any major panel (VRAM/RAM Budget Bar, Inner Loop, Live Layer Strip, 3D/Stacked 2.5D/Exact Layer Grid, Matrices Firing, Logit Lens, Weight Heatmap, MoE Routing, Contrast Probe, Injection Inspector, Attention Spotlight, Fingerprint Diff) for an instant popup explaining both what the UI shows and how that mechanism works inside the LLM.
- **2-Layer Prompt Injection & Override Inspector:**
  - *Layer 1 (Light Passive Scan — Attach + X-Ray):* Instant in-memory surface hygiene check for invisible Unicode smuggling (zero-width, BiDi overrides, Tag block `U+E0000`), role-tag spoofing, Markdown exfil URLs, encoded blobs, and override phrasing, plus a one-click **Test Layer 1** built-in 4-case self-test (heuristic, never saved).
  - *Layer 2 (Deep X-Ray Activation Probe — Full mode):* Calibrates a 3-vs-3 benign-vs-override direction vector at the model's peak separation layer, scores live `vec_sample` activations on a real-time meter, and includes an ephemeral **Clean vs. Injected Sandbox** with separation delta reporting (experimental research signal).
- **Chat & Thinking Controls:** Streaming `/v1/chat/completions` with `Until EOS`, `Thinking` on/off toggle, `Cancel`, and ephemeral in-memory Thinking / Output boxes.

### Attach Mode & Diagnostics
- **Attach Mode & Strata Telemetry:** Process-owned port discovery (no blind port scanning; never executes discovered paths), static GGUF header & tensor inventory reader, and zero-patch live `GET /metrics` polling for **Strata** (MTP/lookup speculative decoding acceptance rate, 3-tier VRAM/RAM/SSD MoE expert cache hit rate & offload traffic, and NVML GPU telemetry).
- **MoE Routing & Speculative Inner Loop:** Live `Layers × Experts` router-weight heatmap (`route` events) and dynamic `Draft / Verify` Inner Loop readout (`spec_round` events).
- **Security & Diagnostics:** One-click key-file consent with `safeStorage` encryption, endpoint diagnostics, trigger history, and `--safe-mode` collector kill switch.

---

## Roadmap

- **Stage C (Core complete):** Multi-engine adapter architecture, M7 MoE routing, zero-patch Strata `/metrics` live polling (speculative decode + 3-tier expert cache), and `spec_round` Inner Loop support.
- **Stage D (Complete):** Portable 1-folder Windows x64 release package (`npm run package:win` + bundled `resources\xray\` & CUDA DLLs + `SHA256SUMS.txt` + `scripts/verify-package.ps1` + MIT `LICENSE`).
- **Stage E (Complete):** Non-destructive in-RAM layer gain/mute & full-dim activation steering (`POST /xray/steer`), optional Heretic GUI wrapper, and bundled `install-dependencies.ps1` (`-InstallHeretic`).

---

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for detailed milestone history.
