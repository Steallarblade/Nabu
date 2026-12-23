# Changelog

All notable changes to **LLM Inference Visualizer (X-Ray)** are documented here.

## [Unreleased] — Stage B, C, D & E Complete

### Stage E — Controlled In-RAM Layer & Activation Steering, Heretic Wrapper & Optional Dependency Installer
- Added **Stage E1/E2 non-destructive in-RAM steering** (`POST /xray/steer`, loopback-only + Bearer-only) in `xray.h`, `xray.cpp`, `server-context.cpp`, `xrayRuntime.js`, and Live X-Ray: per-layer gain/mute (`0.0×`–`2.0×`), **single-neuron SwiGLU MLP boost/clamp** (`ffn_swiglu-N`, 4-byte in-RAM tap), server-side full-dim Contrast Probe direction capture (`mean_B - mean_A`), live `α` steering slider + layer range, **`STEERING ACTIVE`** safety badge, and one-click **`Reset to Stock`** (`.gguf` files on disk are never modified).
- Added **Stage E3 Heretic CLI GUI Wrapper** (`src/core/hereticRunner.js` + Live X-Ray card) to check, configure, launch (`shell: false`), and stream output from an optional local `p-e-w/heretic` install.
- Added `scripts/install-dependencies.ps1` (NVIDIA driver & VC++ Redistributable checks + opt-in `-InstallHeretic` isolated Python venv installer) and bundled it into portable Windows releases (`scripts/package-win.mjs`).

### Stage D — Portable 1-Folder Windows `.exe` Packaging & Release Hygiene
- Added standard MIT `LICENSE` and `THIRD_PARTY_LICENSES.txt` (`llama.cpp` MIT, Electron, Three.js, NVIDIA CUDA Runtime EULA).
- Added `resolveDefaultXrayServerExe()` (`src/core/xrayRuntime.js`) to automatically detect bundled `resources\xray\llama-server.exe` via `process.resourcesPath` in packaged builds before falling back to sibling `..\llama.cpp`.
- Upgraded `scripts/package-win.mjs` (`npm run package:win`) to assemble a clean, un-packed 1-folder portable release (`dist\LLM-Inference-Visualizer-win32-x64\`) bundling `src/`, `engines/`, `xray/`, `resources\xray\` (`llama-server.exe` + `ggml`/`llama` DLLs + CUDA runtime DLLs), licenses, and `SHA256SUMS.txt`.
- Added `scripts/verify-package.ps1` (required-file check, SHA-256 verification, `--safe-mode` launch smoke test, and Windows Event Viewer ID 1000 crash check).

### Stage C (Strata Telemetry, Offload Configurator, Injection Inspector, Attention Spotlight, Fingerprint Diff, Info Popovers, Exact Layer Grid & How LLMs Work Guide) & M7
- Added built-in **"How LLMs Work" Guide tab** (`src/renderer/guideData.js`) right next to `Operations`, featuring a **Simplified / Deep-Dive** depth toggle, live **topic & paper search bar**, quick-jump pills, ASCII diagrams, real examples, and **18 research paper citations** (arXiv, Transformer Circuits, Nature Comms Bio, LessWrong) opening safely in the default browser via an allowlisted HTTPS `setWindowOpenHandler`.
- Expanded **MoE Expert Routing** (`185 px` height + `L0..L(N-1)` ticks) and added interactive hover on both **MoE Expert Routing** and the **16×16 Layer Compute Grid**, displaying exact `Layer · Expert · router weight · Specialist` and syncing the highlighted layer across Live Layer Strip & Layer Compute Grid.
- Improved Fingerprint export labels to fall back to the `.gguf` filename when `general.name` is generic (`Model`) and added a `ctx ≤ 2048` recommendation to the `Attention Spotlight (-fa off)` toggle.
- Added **Model & Quantization Fingerprint Diff** (`src/core/fingerprint.js`): captures, exports/imports (`llm-iv-fingerprint/v1`), and compares anonymized numeric-only run profiles (per-layer `norm` drift %, peak drift layer, latency & tok/s deltas — zero prompt/output text).
- Added opt-in **Attention Spotlight (`XRAY_ATTN_WEIGHTS=1`, `-fa off`)** in `xray.h`, `xray.cpp`, `server-context.cpp`, and Live X-Ray: taps `kq_soft_max-N` on single-token decode (≤2048 KV tokens), averages head weights, emits top-16 attended KV positions (`attn` event), and plots them live with zero cost when disabled.
- Added 3rd independent view **`Layer Compute Grid (Exact)`** (`src/renderer/xrayView.js`): zero-projection physical layout of any single layer (Residual/Norms → Attention Q/K/V/O or SSM → Dense FFN or `16×16` MoE physical expert grid) synced to live decode, Layer Strip hover, and Step Replay.
- Upgraded `finalizeLandmarks()` to fit orthogonal PCA on **topic centroids** (when ≥3 topics exist) so `PC1/PC2` aim directly at topic separation without layer-drift squishing, and added crisp dark pill backgrounds behind topic labels in 3D & Stacked 2.5D.
- Added contextual **`ⓘ` Info Popovers** (`src/renderer/infoHelp.js`) on all 10 major UI panels explaining what each panel displays and what that mechanism does inside the LLM (closes on click-outside or `Esc`).
- Added **2-Layer Prompt Injection & Malicious Content Inspector** (`src/core/injectionScan.js`):
  - *Layer 1 (Light Passive Scan — Attach + X-Ray):* In-memory surface hygiene check for invisible Unicode smuggling (`U+E0000` tag block, BiDi overrides, zero-width), chat-template role-tag spoofing, Markdown exfil URLs, Base64/hex blobs, and override phrases, plus a one-click **Test Layer 1** built-in 4-case self-test.
  - *Layer 2 (Deep X-Ray Activation Probe — Full mode):* Calibrates a 3-vs-3 diverse benign-vs-override direction vector at the peak separation layer (reducing single-topic noise), scores live `vec_sample` cosine lean on a real-time meter, and includes an ephemeral **Clean vs. Injected Sandbox** with `Δ` separation verdict.
- Added **MoE Expert Specialization Map**: during `Probe Landmarks` on MoE models, maps which `(Layer, Expert)` pairs fire per topic and highlights active domain specialists on the MoE grid and summary during live chat.
- Added **Click-to-Heatmap**: clicking any tensor row in **Model layers** or **Matrices Firing** auto-fills and loads its 64×64 Weight Heatmap in Live X-Ray.
- Cleaned up the Attach-mode `Observation mode` dropdown (removed the disabled `Full · X-Ray host required` entry).
- Added **Memory placement** controls (`Auto-fit` `--fit on` default to prevent WDDM VRAM freezes on 35B+ models, plus `Manual` `--fit off` with `--n-cpu-moe` and `-ot .ffn_.*_exps.=CPU`) and a live **Est. VRAM / RAM split bar** computed from exact GGUF tensor byte offsets (`src/core/gguf.js`) vs. free GPU VRAM.
- Fixed **Logit Lens** sub-1% formatting (`0.42%`, `0.03%`, `<0.01%` instead of rounding `< 0.5%` to `0%`).
- Fixed **3D Trajectory & Stacked Layers (2.5D)** landmark clumping via unit-normalized direction PCA, robust 95th-percentile scaling, **independent per-view landmark probes**, and vertical middle-layer topic beacons (`38%..78%` depth) in Stacked 2.5D.
- Updated **MoE Expert Routing** summary to report per-layer `L<layer>·E<id>` pairs (reflecting that each layer has its own independent expert weights).
- Wired **zero-patch Strata live telemetry** (`StrataAdapter.pollTelemetry()` in `src/core/adapters.js` + `src/core/hub.js`) to poll Strata's `GET /metrics` (JSON with Prometheus fallback) and display live **Speculative decode** (MTP/lookup offered, accepted, acceptance %), **3-tier MoE expert cache** (VRAM hit rate, hits/lookups, slots, MiB), **Expert offload traffic** (`ram_blobs`, `file_blobs`, `file_mb`, `pcie_share`, `experts_streamed`), and **Strata NVML telemetry** in Attach Mode.
- Added `spec_round` SSE event sanitization (`src/core/xrayEvents.js`) and a dynamic `Draft / Verify` pill + live acceptance summary in the Live X-Ray Inner Loop bar (`src/renderer/xrayView.js`, `src/renderer/index.html`).
- Updated patched `llama.cpp` baseline to `08c00f2be` (1,116 upstream commits, adding newer model architectures including Qwen4 & Inkling 2) and passed `--fit off` so user-selected GPU layers (`-ngl`) are honored directly without silent RAM spill.
- Added opt-in **Update llama.cpp** and **Rebuild local** flows (`engines/llamacpp-xray/updater.js`) with automatic `.bak` binary backup, clean rollback on patch conflict, and live build output streaming.
- Added automatic `ffn_out-N` fallback in `xray.cpp` for Hyper-Connections architectures without `l_out-N` (e.g., Qwen4-Exp) and generalized `ffn_moe_weights-N` shape handling (`[1, k, 1]` / `[k, 1, 1]`).
- Improved X-Ray sidebar readability: single-line capture option checkboxes and a larger **Server Diagnostics & Build Output** panel that auto-expands when the server exits with an error.
- Added modular `engines/` adapter folder (`registry.js`, `llamacpp-xray/`, `strata/`, `openai-generic/`, `engines/README.md`) so custom `llama.cpp` forks and other engines (Strata, vLLM, LM Studio, Ollama, Maya, Basalt) plug cleanly into one capability contract.
- Implemented **M7 MoE Routing** (`route` event) in `xray.cpp` & `server-context.cpp` by dynamically tapping `ffn_moe_topk-N` and `ffn_moe_weights-N` (zero cost on dense models) and reporting `n_experts` / `n_experts_used` in `run_start`.
- Added **MoE Expert Routing** panel (`Layers × Experts` router-weight grid + top active expert hit counts, showing honest dense-model status when no MoE nodes exist).
- Added Strata `/metrics` JSON & Prometheus parser (`engines/strata/adapter.js`) for speculative decoding acceptance rate (`drafts_accepted / drafts_offered`) and 3-tier expert cache hit rate (`hit_rate`, `expert_slots`, `expert_cache_mib`).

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
- Added **3D Vector Path** with drag-to-orbit, 6× zoom, Expand toggle, `L0`/`L(N-1)` labels, session-fixed 64-dim projection seed, **Stacked Layers (2.5D)** mode (vertical layer depth `Z` + per-layer XY slices + `Focus ±4 slices` window), and user-triggered **Probe Landmarks** (9 default topics + custom topic input) using real covariance-matrix PCA (`64 → 3`).
- Added **Contrast Probe (Set A vs. Set B)** with presets (`Formal vs Casual`, `Concise vs Verbose`, `Safe vs Refusal`), per-layer cosine divergence curve, and 3D separation vector.
- Added **Single-Token Slow-Mo Layer Replay** scrubber (`0 → N-1`, Play/Pause, `-1`/`+1`, 2 / 5 / 12 L/s) synchronized across Layer Strip, 3D Path, and Matrices Firing.

### Stage B3 / A2 — C++ Light & Full Layer Capture
- Implemented `XRAY_CAPTURE=off|light|full` in `xray.cpp` with dynamic graph capability probing (`n_layers`, `hidden_size`, `l_out`, `attn_residual`, `ffn_out`, `matmul`, `moe_route`, `result_norm`, `result_output` — zero hardcoded dimensions).
- Added single-token decode gating, host-side `norm`/`mean`/`std`/`max_abs`/`ms` computation, 64-dim seeded projection (`vec_sample`), and zero-copy `matmul` metadata events.

### Stage B2 / A1 — Hardened SSE Stream Follow-ups
- Replaced fixed 75 ms polling sleep with a condition-variable wake (`xray_event_wait`) and ~1 s idle keepalives.
- Stopped queuing/replaying events when no subscriber is connected; added `cached_tokens`, `prompt_tokens_processed` on `phase:decode`, and throttled `prefill_progress` events.
- Documented the complete event contract in `xray/EVENTS.md`.

## [0.1.0] — Stage A & Stage B1 (M1–M3)
- Built Attach Mode Electron app: process-owned port discovery, engine classification, `safeStorage` key-file consent, `/props`/`/slots`/`/metrics` polling, GGUF header & layer inventory reader, diagnostics, trigger history, and safe mode.
- Built initial M3 patched `llama.cpp` server (`GET /xray/events`, loopback-only, Bearer-only, fail-closed, single subscriber 409, no CORS) and Electron process guardian cleanup.
