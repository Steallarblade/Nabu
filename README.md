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

---

## Building the Patched X-Ray `llama.cpp` Server (Windows + CUDA)

Attach mode works out of the box without building anything. To use **X-Ray Mode** (live layer activations, 3D vector trajectory, GPU Logit Lens, weight heatmaps), build the patched `llama-server.exe` from the pinned `llama.cpp` commit (`3b4d6ab3f79651935fba1dd93732f29022a7f5f5`).

See [xray/README.md](xray/README.md) for the exact clone, patch, and CUDA CMake build commands, and [xray/EVENTS.md](xray/EVENTS.md) for the full SSE event schema.

---

## Features

### Live X-Ray Tab
- **Capture Modes:** `Off` (counters & phases only), `Light` (per-layer `l_out` stats), and `Full` (3D vector projections + optional GPU Logit Lens, `MUL_MAT` weight activity, and `attn_residual`).
- **Live Layer Strip:** Real-time per-layer bars (`L2 norm`, `Max |x|`, `Std dev`, `Layer ms`, `Topic sep (cos)`, `Contrast A vs B`) with dynamic Full vs. Linear/SSM attention markers and exact hover readouts.
- **3D Vector Path & Stacked Layers (2.5D):** Switch between a 3D PCA trajectory (`64 → 3`) and a **Stacked Layers (2.5D)** view (`Z = layer depth`, horizontal slice per layer with `All layers` or `Focus ±4 slices` synchronized to hover/replay). Includes drag-to-orbit, 6× zoom, Expand view, and user-triggered **Probe Landmarks** (9 defaults + custom topics).
- **Contrast Probe (Set A vs. Set B):** Compare any two prompts (includes presets for Formal vs. Casual, Concise vs. Verbose, Safe vs. Refusal) to plot per-layer cosine divergence and the 3D separation vector.
- **Single-Token Slow-Mo Replay:** Records the latest token's layers, 3D points, and matmuls so you can scrub `Layer 0 → N-1` at 2 / 5 / 12 layers/s.
- **GPU Logit Lens:** Runs a batched `ggml_mul_mat` on the GPU against `output_norm.weight` and `output.weight` for 6 dynamically spaced layers (`L0 .. L(N-1)`), showing top-5 next-token guesses and probabilities.
- **Quantized Weight Heatmap:** On-demand `64×64` downsampled heatmap dequantized via `ggml` type traits for any weight tensor in the active graph.
- **Chat & Thinking Controls:** Streaming `/v1/chat/completions` with `Until EOS`, `Thinking` on/off toggle, `Cancel`, and ephemeral in-memory Thinking / Output boxes.

### Attach Mode & Diagnostics
- Process-owned port discovery (no blind port scanning; never executes discovered paths).
- Static GGUF header & tensor inventory reader.
- One-click key-file consent with `safeStorage` encryption, endpoint diagnostics, trigger history, and `--safe-mode` collector kill switch.

---

## Roadmap

- **Stage C:** Multi-engine adapter architecture & Strata engine tap (MoE expert routing + speculative decoding telemetry).
- **Polish:** Built-in interactive "How LLMs Work" Guide tab (Short / Deep-dive) + Stacked-Layers 2.5D realistic view toggle.
- **Stage D:** Portable 1-folder Windows x64 release package (`electron-builder` + bundled `llama-server.exe` & CUDA DLLs).
- **Stage E:** Non-destructive in-RAM layer gain/mute & activation steering, plus optional Heretic workflow visualization.

---

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for detailed milestone history.
