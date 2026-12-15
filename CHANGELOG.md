# Changelog

All notable changes to **LLM Inference Visualizer (X-Ray)** are documented here.

## [Unreleased] — Stage B Complete (M3–M9)

### Stage B6 / M9 — Performance Pass & Full-Mode Controls
- Made `XRAY_MATMUL` and `XRAY_ATTN_RESIDUAL` opt-in flags in Full mode (with sidebar toggles), and unrolled the 64×D random projection loop in `xray.cpp`.
- More than doubled Full-mode decode throughput on dense 27B models (~15.4 tok/s → ~27.5–32.2 tok/s with GPU Logit Lens enabled).
- Added live observer speed and active capture flag readout in the Live X-Ray header.

### Stage B4.5 / M5 & M6 — GPU Logit Lens & Quantized Weight Heatmaps
- Implemented GPU-accelerated **Logit Lens** (`XRAY_LENS=1`) in `xray.cpp` & `server-context.cpp`, running a batched `ggml_mul_mat` directly on `output.weight`'s backend for up to 6 dynamically spaced layers (`0 .. N-1`). Verified 100% greedy top-1 match at final layer.
- Added authenticated, loopback-only `GET /xray/weight-heatmap?name=<tensor>&size=64` endpoint using `ggml_get_type_traits(...)->to_float` to dequantize any GGUF weight dtype into an approximate downsampled 64×64 heatmap on click.
- Added **Logit Lens** and **Weight Heatmap** panels to the Live X-Ray tab.

### Stage B5 / M8 — Live Thinking/Answering Split & Loop State Machine
- Switched **Send to X-Ray** to streaming `/v1/chat/completions` (`--jinja`) with live `reasoning_content` (Thinking) vs. `content` (Answering) separation, `enable_thinking` toggle, `Until EOS` mode, and per-request `Cancel`.
- Added the live **Inner Loop** state bar (`Prefill → Forward (0..N) → Thinking / Answering → Stop` with iteration count and phase durations) and honest `outer loop: no harness connected` label.

### Stage B4 — Live X-Ray UI, 3D PCA Topic Landmarks, Contrast Probe & Slow-Mo Replay
- Added dedicated **Live X-Ray** tab with 30 fps `requestAnimationFrame` canvases and direct IPC delivery (no 250 ms event coalescing drops).
- Added **Live Layer Strip** (`L2 norm`, `Max |x|`, `Std dev`, `Layer ms`, `Topic sep (cos)`, `Contrast A vs B`) with dynamic Full vs. Linear/SSM attention-type markers from real `MUL_MAT` weight names.
- Added **3D Vector Path** with drag-to-orbit, 6× zoom, Expand toggle, `L0`/`L(N-1)` labels, session-fixed 64-dim projection seed, and user-triggered **Probe Landmarks** (9 default topics + custom topic input) using real covariance-matrix PCA (`64 → 3`).
- Added **Contrast Probe (Set A vs. Set B)** with presets (`Formal vs Casual`, `Concise vs Verbose`, `Safe vs Refusal`), per-layer cosine divergence curve, and 3D separation vector.
- Added **Single-Token Slow-Mo Layer Replay** scrubber (`0 → N-1`, Play/Pause, `-1`/`+1`, 2 / 5 / 12 L/s) synchronized across Layer Strip, 3D Path, and Matrices Firing.

### Stage B3 / A2 — C++ Light & Full Layer Capture
- Implemented `XRAY_CAPTURE=off|light|full` in `xray.cpp` with dynamic graph capability probing (`n_layers`, `hidden_size`, `l_out`, `attn_residual`, `ffn_out`, `matmul`, `moe_route`, `result_norm`, `result_output` — zero hardcoded dimensions).
- Added single-token decode gating, host-side `norm`/`mean`/`std`/`max_abs`/`ms` computation, 64-dim seeded projection (`vec_sample`), and zero-copy `matmul` metadata events.

### Stage B2 / A1 — Hardened SSE Stream Follow-ups
- Replaced fixed 75 ms polling sleep with a condition-variable wake (`xray_event_wait`) and ~1 s idle keepalives.
- Stopped queuing/replaying events when no subscriber is connected; added `cached_tokens`, `prompt_tokens_processed` on `phase:decode`, and throttled `prefill_progress` events.
- Documented the complete event contract in `xray/EVENTS.md`.

### Security & Public Repo Prep
- Audited all tracked files for personal paths, usernames, and secrets; replaced hardcoded local server paths with sibling-relative auto-detection (`DEFAULT_XRAY_SERVER_EXE`).
- Added `.gitignore`, `xray/` source/patch export (`xray.h`, `xray.cpp`, `xray.patch`, `EVENTS.md`, `README.md`), and expanded unit/integration test suite to 52 passing tests.

## [0.1.0] — Stage A & Stage B1 (M1–M3)
- Built Attach Mode Electron app: process-owned port discovery, engine classification, `safeStorage` key-file consent, `/props`/`/slots`/`/metrics` polling, GGUF header & layer inventory reader, diagnostics, trigger history, and safe mode.
- Built initial M3 patched `llama.cpp` server (`GET /xray/events`, loopback-only, Bearer-only, fail-closed, single subscriber 409, no CORS) and Electron process guardian cleanup.
