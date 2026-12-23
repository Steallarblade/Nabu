// Contextual "i" popover explanations for every major UI panel.
// Each entry explains (1) what the UI shows and (2) what that mechanism does inside the LLM.

export const PANEL_INFO = {
  budget: {
    title: 'Est. VRAM / RAM Offload Split',
    shows: 'A pre-launch memory bar built from the GGUF file\'s exact tensor byte offsets (Attention/Dense in cyan, MoE Experts in blue, estimated KV Cache in purple, System RAM offload in amber) with a red vertical line at your current free GPU VRAM.',
    inside: 'Every token reads Attention & Norm weights, so keeping them on GPU is critical for speed. In MoE models, inactive experts can live in System RAM (--fit on or --n-cpu-moe) without freezing Windows via WDDM VRAM spillover.',
  },
  'inner-loop': {
    title: 'Inner Loop State Machine',
    shows: 'The live execution phase of the current generation: Prefill (reading your prompt), Draft / Verify (if speculative decoding is active), Forward (L0..LN), Thinking vs. Answering tokens, and Stop.',
    inside: 'An LLM generates text one token at a time in a tight autoregressive loop. First it processes all prompt tokens in parallel (Prefill) to fill the KV Cache; then each Decode iteration runs all transformer layers once to sample the next token.',
  },
  'layer-strip': {
    title: 'Live Layer Strip',
    shows: 'One bar per transformer layer (L0 → LN-1) during single-token decode. Switch metrics to inspect L2 norm (signal strength), Max |x|, Std dev, Layer ms (compute time), Topic separation, or Contrast A vs B divergence. Cyan underlines mark Full Attention layers.',
    inside: 'Each layer reads the residual stream vector, adds an Attention update (mixing information from earlier tokens) and an MLP/MoE update (retrieving knowledge/features), then passes the updated vector to the next layer.',
  },
  'vector-3d': {
    title: '3D Vector Path, Stacked 2.5D & Exact Layer Grid',
    shows: 'Three independent views: (1) 3D Trajectory — orthogonal 64 → 3 PCA projection aimed at topic separation; (2) Stacked Layers (2.5D) — layers stacked vertically (Z = depth, dot size = norm) with middle-layer topic beacons; (3) Layer Compute Grid (Exact) — zero-projection physical layout of one layer\'s Attention + MLP/MoE experts (e.g. 16×16 = 256 experts) lighting up live.',
    inside: 'Inside the residual stream, meaning is stored as overlapping directions (superposition), so 3D/2.5D use orthogonal projection. Notice why Math or Fantasy often sit far from Finance/Science: PC1 separates output modes (symbolic math vs. narrative fiction vs. factual prose), and MoE math-reasoning experts amplify that gap. By contrast, physical weight matrices and MoE experts occupy discrete storage blocks, which Layer Compute Grid renders 1:1.',
  },
  matmuls: {
    title: 'Matrices Firing (MUL_MAT)',
    shows: 'Zero-copy weight tensor names executed during each forward pass (opt-in in Full mode) plus a per-layer activity strip. Click any row to inspect its 64×64 quantized weight heatmap.',
    inside: 'Almost all LLM compute is matrix-vector multiplication (MUL_MAT): Q/K/V/O projections in Attention and Gate/Up/Down projections in the MLP. Every weight matrix is a learned linear transformation applied to the activation vector.',
  },
  'logit-lens': {
    title: 'GPU Logit Lens (Interpretive)',
    shows: 'The top-5 tokens and probabilities the model would predict if you stopped early at 6 sampled layers (L0 .. LN-1). Sub-1% probabilities are shown with decimals (e.g. 0.34%).',
    inside: 'Computes RMSNorm + output.weight multiplication directly on intermediate layer vectors on the GPU. It reveals how the model\'s "draft guess" evolves from noisy fragments in early layers into the final chosen word at the last layer.',
  },
  'weight-heatmap': {
    title: 'Quantized Weight Heatmap (64×64)',
    shows: 'An approximate 64×64 visual map of a single GGUF weight matrix, dequantized on demand from the loaded model. Bright/colored bands show larger positive or negative weight magnitudes.',
    inside: 'Trained LLM weights are stored as compressed low-bit blocks (e.g. IQ4_XS, Q4_K, MXFP4). Inspecting them reveals structured patterns, outlier channels, and how quantization packs billions of numbers into VRAM.',
  },
  'moe-routing': {
    title: 'MoE Expert Routing & Specialists',
    shows: 'A Layers × Experts grid showing which experts the router picked for the current token (brighter = higher weight). After running Probe Landmarks, topic-specialist (Layer, Expert) pairs light up in their topic color.',
    inside: 'In Mixture-of-Experts models (e.g. 256 experts/layer, top-8), each layer has its own independent set of specialist MLPs and a learned Router. Only the top-k experts run per token, giving large-model capacity at a fraction of the compute.',
  },
  'contrast-probe': {
    title: 'Contrast Probe (Set A vs. Set B)',
    shows: 'Runs two contrasting prompts (e.g. Formal vs. Casual) and plots cosine divergence at every layer, plus the A → B separation vector at the peak layer in 3D view.',
    inside: 'Measuring where two minimally different prompts diverge most strongly pinpoints which transformer layers encode style, length, or refusal behavior — the same principle behind mechanistic activation steering.',
  },
  'injection-inspector': {
    title: '2-Layer Prompt Injection & Override Inspector',
    shows: 'Layer 1 passively scans prompt text in-memory for Unicode smuggling, role-tag spoofing, exfil URLs, and override phrases (heuristic). Layer 2 calibrates a 3-vs-3 benign/override direction at the peak layer and scores live activations (experimental research signal, not a firewall).',
    inside: 'Prompt injections try to hijack a model\'s internal representation away from the user\'s task. Watching the calibrated direction score and Clean vs. Injected Sandbox shows whether untrusted text is shifting the model\'s mid-layer activations.',
  },
  'attn-spotlight': {
    title: 'Attention Spotlight (Opt-In · -fa off)',
    shows: 'A live bar chart of which earlier KV-cache token positions (pos #0 .. pos #(N-1)) the model\'s full-attention heads are focusing on most strongly while generating the current token.',
    inside: 'Standard Flash Attention fuses Q·K^T on GPU without storing the attention matrix. Turning Flash Attention off (-fa off) materializes kq_soft_max so X-Ray can average head weights and reveal which earlier tokens (e.g. system prompt vs. an injected line) are pulling attention.',
  },
  'fingerprint-diff': {
    title: 'Model & Quantization Fingerprint Diff',
    shows: 'Compares two anonymized numeric run profiles (Baseline A vs. Current B) layer-by-layer: relative L2 norm drift (%), per-layer latency delta (ms), and throughput (tok/s). Exports/imports pure JSON numbers — zero prompt or output text.',
    inside: 'Different quantizations (e.g. IQ4_XS vs. Q6_K) or architectures (Dense vs. MoE) introduce distinct numerical drift across transformer layers. Plotting per-layer norm drift shows exactly which layers are most sensitive to quantization noise.',
  },
  'steering-editor': {
    title: 'Stage E1/E2: In-RAM Layer & Activation Steering',
    shows: 'Non-destructive RAM-only controls: multiply any layer\'s output by a gain (0.0× mute to 2.0× boost) or add α × (mean_B - mean_A) captured from Contrast Probe A vs B across a chosen layer range. Your .gguf file on disk is never modified.',
    inside: 'Because concepts and styles are linear directions in the residual stream, adding a small scaled direction vector at middle layers steers tone/style live, while muting individual layers reveals which layers are critical vs. redundant.',
  },
  'heretic-wrapper': {
    title: 'Stage E3: Heretic External Workflow',
    shows: 'An optional GUI wrapper around the open-source Heretic CLI (p-e-w/heretic). Streams live Optuna trial progress without bundling a 5 GB Python/PyTorch runtime inside the portable .exe.',
    inside: 'Heretic operates on unquantized Hugging Face checkpoints (not .gguf) to optimize per-layer directional ablation. Once converted back to GGUF, you can load the result in X-Ray and compare Before vs. After using Contrast Probe and Fingerprint Diff.',
  },
};
