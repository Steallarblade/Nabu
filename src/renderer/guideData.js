// Built-in "How LLMs Work" interactive guide content.
// Every section includes a Simplified (plain English) and Deep-Dive (architecture/math) view,
// a concrete real-world example, an ASCII diagram, and links to the matching visualizer panels.

export const GUIDE_SECTIONS = [
  {
    id: 'inner-loop',
    title: '1. The Inner Loop: Prefill, Decode & Thinking',
    panels: 'Inner Loop bar · Operations tab · Strata Speculative Decode',
    diagram:
`Prompt ("Explain gravity")
   │
   ▼  [1. PREFILL]  Process ALL prompt tokens in parallel ──▶ fill KV Cache
   │
   ▼  [2. DECODE LOOP]  Repeat until EOS / Stop:
        Forward pass (L0 → LN-1) ─▶ sample 1 token ─▶ append to KV Cache
        (Reasoning models emit <think> tokens first, then final Answer tokens)
        (Speculative engines like Strata draft K tokens & verify in one pass!)`,
    simple:
      'An LLM does not write a whole paragraph at once. First it reads your entire prompt in one fast burst (Prefill). Then it enters a loop: run the whole model from bottom to top, pick ONE next word-piece (token), tack it onto the end, and repeat.',
    deep:
      'Prefill is compute-bound (matrix-matrix GEMM over all prompt tokens simultaneously, populating the KV cache). Autoregressive decode is memory-bandwidth-bound (matrix-vector GEMV, reading billions of weights from VRAM for a single token). Speculative decoding (Strata MTP / suffix lookup) amortizes weight reads by drafting k tokens and verifying k+1 positions in parallel.',
    example:
      'On a 27B–35B model, a 1,000-token prompt might prefill in < 1 second (~1,000+ tok/s), while decode runs at ~25–35 tok/s because every single new token has to stream the active weights through GPU memory.',
    sources: [
      { label: 'Vaswani et al. (2017) — Attention Is All You Need', url: 'https://arxiv.org/abs/1706.03762' },
      { label: 'Leviathan et al. (2022) — Fast Inference via Speculative Decoding', url: 'https://arxiv.org/abs/2211.17192' },
    ],
  },
  {
    id: 'residual-stream',
    title: '2. The Residual Stream & Layers (L0 → LN-1)',
    panels: 'Live Layer Strip · Step Replay · Exact Layer Compute Grid',
    diagram:
`Token Embedding (L0) ──▶ [+ Attn 0] ──▶ [+ MLP/MoE 0] ──▶ l_out-0
                                                              │
                     ──▶ [+ Attn 1] ──▶ [+ MLP/MoE 1] ──▶ l_out-1
                                                              ...
                     ──▶ [+ Attn N] ──▶ [+ MLP/MoE N] ──▶ Final Norm ─▶ Output Word`,
    simple:
      'Think of the Residual Stream as a shared conveyor belt carrying a list of numbers (e.g. 2,048 or 5,120 numbers) representing the current token. Each layer does NOT replace the vector — it reads from the belt, computes a small refinement (via Attention + MLP), and adds it back on.',
    deep:
      'Each transformer block computes x_{l+1} = x_l + Attn(RMSNorm(x_l)) + FFN(RMSNorm(x_l + Attn(...))). In X-Ray, Live Layer Strip measures the L2 norm, std dev, max|x|, and wall-clock ms of l_out-N (or ffn_out-N on Hyper-Connections architectures like Qwen4-Exp) at every single layer.',
    example:
      'Watch Live Layer Strip on a 40-layer Qwen4 model: early layers (L0–L15) stay compact (L2 norm ~1.3–4.0), middle layers rise as concepts form (~5–8), and the final layer (L39) often spikes (~15–24) right before the output projection.',
    sources: [
      { label: 'Elhage et al. (2021) — A Mathematical Framework for Transformer Circuits', url: 'https://transformer-circuits.pub/2021/framework/index.html' },
      { label: 'Zhang & Sennrich (2019) — Root Mean Square Layer Normalization (RMSNorm)', url: 'https://arxiv.org/abs/1910.07467' },
    ],
  },
  {
    id: 'attention-kv',
    title: '3. Attention, Hybrid Linear/SSM Layers & KV Cache',
    panels: 'Live Layer Strip (cyan Full-attn markers) · Attention Spotlight (-fa off)',
    diagram:
`Current Token Query (Q)  ──▶  Compare against ALL earlier Keys (K) in KV Cache
                                     │
                              softmax(Q · K^T / √d)  =  kq_soft_max weights!
                                     │
                              Weighted mix of earlier Values (V) ──▶ Residual Stream`,
    simple:
      'Attention is how the current token looks backward at earlier words to figure out context (for example, figuring out what "it" refers to). The KV Cache stores those earlier words\' processed notes so the model doesn\'t have to re-read your whole conversation from scratch on every token.',
    deep:
      'Standard Flash Attention fuses Q·K^T on GPU SRAM without materializing the N×N matrix. Modern hybrid models (Qwen3.8 / Qwen4) mix cheap O(1)-memory Linear/SSM layers with periodic Full Attention layers. Enabling Attention Spotlight (-fa off) materializes kq_soft_max-N so X-Ray can average head weights and reveal the top-16 attended KV positions.',
    example:
      'In a real Qwen4-Exp fingerprint, Linear/SSM layers run in ~1.9 ms each, while every 4th layer (Full Attention: L3, L7, L11...) takes ~3.7–6.9 ms because it attends across the full KV cache.',
    sources: [
      { label: 'Dao et al. (2022) — FlashAttention: Fast and Memory-Efficient Exact Attention', url: 'https://arxiv.org/abs/2205.14135' },
      { label: 'Gu & Dao (2023) — Mamba: Linear-Time Sequence Modeling with Selective State Spaces', url: 'https://arxiv.org/abs/2312.00752' },
    ],
  },
  {
    id: 'moe-experts',
    title: '4. Dense MLP vs. Mixture-of-Experts (MoE Routing)',
    panels: 'MoE Expert Routing grid · Layer Compute Grid (16×16) · Topic Specialists',
    diagram:
`Dense Layer:  Token ──▶ [ 100% of one giant MLP ] ──▶ output
MoE Layer N:  Token ──▶ Router N ──▶ picks top-8 of Layer N's 256 experts ──▶ weighted sum
                        ⚠ Layer 0's Expert #128 ≠ Layer 35's Expert #128!`,
    simple:
      'A Dense model uses 100% of its brain on every word. A Mixture-of-Experts (MoE) model replaces each layer\'s giant MLP with dozens or hundreds of smaller specialist MLPs (e.g. 256 per layer) plus a tiny receptionist (Router) that wakes up only the top 8 specialists needed for that token.',
    deep:
      'Each MoE layer owns its own independent gate router (ffn_gate_inp) and expert tensors (ffn_{gate,up,down}_exps). X-Ray taps ffn_moe_topk-N and ffn_moe_weights-N at near-zero cost. Running Probe Landmarks maps per-layer (Layer, Expert) topic specialization — e.g. math-reasoning or code specialists.',
    example:
      'Qwen4 35B MoE stores 40 × 256 = 10,240 separate expert weight matrices in memory, yet only activates 8 per layer (~3–4B active parameters per token), giving big-model knowledge at small-model compute speed.',
    sources: [
      { label: 'Fedus et al. (2021) — Switch Transformers (MoE Scaling)', url: 'https://arxiv.org/abs/2101.03961' },
      { label: 'Jiang et al. (2024) — Mixtral of Experts', url: 'https://arxiv.org/abs/2401.04088' },
    ],
  },
  {
    id: 'vectors-pca',
    title: '5. Concept Geometry, Superposition & PCA Landmarks',
    panels: '3D Trajectory · Stacked Layers (2.5D) · Topic Separation curve',
    diagram:
`Storage (Exact Grid):         Concepts in 5,120-D (Superposition — NOT a grid!):
┌──────────┬──────────────┐   ┌──────────────────────────────────────────┐
│ Attn QKV │ 256 Experts  │   │  [Math: Proof/LaTeX] ◄── PC1 ──► [Prose] │
└──────────┴──────────────┘   │   (Addition / Multiplication / Science   │
                              │    share overlapping directions!)        │`,
    simple:
      'LLMs do NOT store "Medicine" or "Math" in separate square rooms. Instead, concepts live as overlapping directions in a huge multi-dimensional space (Superposition). Our 3D & Stacked 2.5D views rotate a 64-D sample down to 3D using PCA so you can watch a token steer toward topic landmarks.',
    deep:
      'Flattening 2,048–5,120 dimensions to 3D always loses information, so X-Ray unit-normalizes vectors (separating semantic direction from L2 norm) and fits an orthogonal PCA basis on the topic centroids so PC1/PC2 aim directly at topic separation rather than layer-depth drift. For zero-projection physical truth, switch to Layer Compute Grid (Exact).',
    example:
      'Real observation from this app: default "Math" ("Prove √2 is irrational") sits far left from custom topics "Addition" & "Multiplication" ("Give a clear explanation of..."). Why? Because the model separates formal proof/equation mode from explanatory prose mode along PC1!',
    sources: [
      { label: 'Elhage et al. (2022) — Toy Models of Superposition', url: 'https://transformer-circuits.pub/2022/toy_model/index.html' },
    ],
  },
  {
    id: 'logit-lens',
    title: '6. Logit Lens: Peeking at Mid-Layer Draft Guesses',
    panels: 'GPU Logit Lens card (Full mode)',
    diagram:
`L00 vector ──▶ [RMSNorm + output.weight] ──▶ "andolo 0.04% · amour 0.03% ..." (noisy)
L20 vector ──▶ [RMSNorm + output.weight] ──▶ "concept 0.31% · ..." (forming meaning)
L39 vector ──▶ [RMSNorm + output.weight] ──▶ "gravity 84% · force 9% ..." (crystallized!)`,
    simple:
      'Normally, only the very last layer translates the internal vector back into an English word. Logit Lens cheats by applying that final word-translator early to 6 intermediate layers, letting you watch the model\'s "draft guess" sharpen as it climbs from Layer 0 to the top.',
    deep:
      'X-Ray runs a batched ggml_mul_mat on the GPU against output_norm.weight and output.weight across 6 dynamically spaced layers after llama_synchronize. Early layers spread softmax probability thinly across 150k+ vocab tokens (< 1%, formatted with decimals like 0.34%); final-layer top-1 matches greedy sampling (verified 100% on dense models).',
    example:
      'If you ask "The capital of France is", early layers show generic grammar tokens, middle layers start surfacing European/city tokens, and late layers jump to "Paris" with high probability.',
    sources: [
      { label: 'nostalgebraist (2020) — interpreting GPT: the logit lens', url: 'https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens' },
      { label: 'Belrose et al. (2023) — Eliciting Latent Predictions with the Tuned Lens', url: 'https://arxiv.org/abs/2303.08112' },
    ],
  },
  {
    id: 'weights-quant',
    title: '7. Weights, Matrix Multiplies (MUL_MAT) & Quantization',
    panels: 'Model layers · Matrices Firing · 64×64 Weight Heatmap · Fingerprint Diff',
    diagram:
`FP16 Weight (16 bits/param) ──▶ Quantize (IQ4_XS / Q4_K / MXFP4 ≈ 4 bits/param)
  • 4× smaller in VRAM & 4× faster to stream per token
  • Small rounding noise accumulates differently per layer ──▶ measure via Fingerprint Diff!`,
    simple:
      'An LLM\'s knowledge is frozen inside billions of numbers arranged in grids called matrices. Almost every step of thinking is multiplying the current vector by these matrices (MUL_MAT). Quantization shrinks each number from 16 bits down to ~4 bits so a huge model fits on a home GPU.',
    deep:
      'Click any tensor in Model layers or Matrices Firing to dequantize a 64×64 downsampled slice via ggml_get_type_traits()->to_float. Use Model & Quantization Fingerprint Diff to export/compare anonymized numeric profiles (per-layer L2 norm drift %, latency ms, tok/s — zero text saved) between quants like IQ4_XS vs. Q6_K.',
    example:
      'Capturing a Baseline A fingerprint on an IQ4_XS model and comparing it against Q6_K reveals which exact layers suffer the largest activation norm drift from aggressive 4-bit compression.',
    sources: [
      { label: 'Dettmers et al. (2022) — LLM.int8(): 8-bit Matrix Multiplication', url: 'https://arxiv.org/abs/2208.07339' },
      { label: 'Frantar et al. (2022) — GPTQ: Post-Training Quantization for Transformers', url: 'https://arxiv.org/abs/2210.17323' },
    ],
  },
  {
    id: 'vram-offload',
    title: '8. VRAM, System RAM & SSD Offloading',
    panels: 'Est. VRAM / RAM Budget Bar · Memory placement (--fit on / --n-cpu-moe) · Strata 3-Tier Cache',
    diagram:
`Fastest ──▶ [ GPU VRAM (16 GB) ]  Attention + Norms + KV Cache + Hot Experts (~500–1000 GB/s)
Medium  ──▶ [ System RAM       ]  Overflow MoE Experts via --fit on / --n-cpu-moe (~50–90 GB/s)
Slowest ──▶ [ NVMe SSD (mmap)  ]  Cold model weights paged on demand (~3–7 GB/s)`,
    simple:
      'GPU memory (VRAM) is ~10× faster than System RAM and ~100× faster than an SSD. If you force a 35B model entirely into a 16 GB GPU (--fit off -ngl 99), Windows silently spills VRAM into RAM/SSD pagefile and freezes your desktop. Auto-fit (--fit on) or CPU MoE offloading keeps the fast parts on GPU and parks overflow experts safely in RAM.',
    deep:
      'The pre-launch Budget Bar calculates exact per-layer attention vs. MoE expert bytes from sorted GGUF dataOffset spans. llama.cpp --fit on reserves ~1 GiB headroom + KV cache, places attention on GPU, and offloads excess .ffn_.*_exps. to RAM. Strata instead uses a dynamic 3-tier VRAM/RAM/SSD ExpertCache that streams only active experts on demand.',
    example:
      'On a 16 GB GPU, Qwen3.8-27B IQ4_XS fits fully in VRAM in Manual mode (~32 tok/s), while Qwen4 35B MoE runs smoothly without freezing Windows when set to Auto-fit (--fit on) or Manual with --n-cpu-moe.',
    sources: [
      { label: 'Sheng et al. (2023) — FlexGen: High-Throughput Offloading on a Single GPU', url: 'https://arxiv.org/abs/2303.06865' },
    ],
  },
  {
    id: 'injection-steering',
    title: '9. Prompt Injection, Contrast Probes & Steering (Stage E)',
    panels: 'Contrast Probe · 2-Layer Prompt Injection Inspector · Planned Stage E Steering',
    diagram:
`Layer 1 (Passive Surface Scan):  Checks text in-memory for invisible Unicode (U+E0000),
                                 role tags (<|im_start|>system), exfil URLs, override phrases.
Layer 2 (X-Ray Activation Probe): Calibrates 3 benign vs. 3 override prompts ──▶ direction v_inj(L)
                                 Scores live activations against v_inj(L) at peak layer!`,
    simple:
      'Prompt injection is when untrusted text (like a pasted email or webpage) tries to hijack the model\'s instructions. Contrast Probe lets you compare any two styles (e.g. Formal vs. Casual) to find which layer controls that behavior; the 2-Layer Inspector uses the same trick to flag surface smuggling (Layer 1) and internal override shifts (Layer 2).',
    deep:
      'Layer 1 is a fast, ephemeral heuristic regex/codepoint scanner (zero disk persistence). Layer 2 computes the mean activation difference between 3 benign and 3 override prompts at the peak cosine-divergence layer, scoring live unit-normalized vec_sample vectors via cosine projection (research signal only, not a security firewall). Planned Stage E will reuse these exact directions for non-destructive in-RAM activation steering.',
    example:
      'Click "Test Layer 1" to verify all 4 smuggling checks pass, then run "Calibrate Override Probe" + "Clean vs Injected Sandbox" in Full mode to measure the Δ separation between a normal email and an indirectly injected email.',
    sources: [
      { label: 'Turner et al. (2023) — Activation Addition: Steering Language Models', url: 'https://arxiv.org/abs/2308.10248' },
      { label: 'Arditi et al. (2024) — Refusal in Language Models Is Mediated by a Single Direction', url: 'https://arxiv.org/abs/2406.11717' },
    ],
  },
  {
    id: 'brain-vs-llm',
    title: '10. Myth-Buster: Human Brains vs. Transformer LLMs',
    panels: 'Conceptual Foundation',
    diagram:
`HUMAN BRAIN (Biological)                    LLM / TRANSFORMER (Silicon)
• ~86B neurons, ~100T synapses, ~20 W       • Billions of frozen float weights, ~250–400 W
• Asynchronous spikes + 24/7 feedback loops • Lockstep matrix math (L0 → LN-1), no background loop
• Learns continuously via local synapses    • Weights frozen at inference (only KV cache grows)
• Overlap: distributed concept vectors & sparse activation (~1–5% neurons ≈ MoE top-8 experts!)`,
    simple:
      'LLMs are only loosely inspired by brains — like how airplanes were inspired by birds\' wings but use jet turbines instead of feathers. Both represent concepts as distributed patterns across many units, and MoE models mimic the brain\'s sparse energy-saving trick, but LLMs have frozen weights and no continuous inner stream between messages.',
    deep:
      'Transformers rely on global backpropagation during training and exact O(N²) or linear self-attention over an explicit KV cache during inference — neither of which exists in biological cortex. Between tokens, an LLM has zero persistent recurrent state outside its KV cache and generated text.',
    example:
      'When you close a chat or start a new prompt, the model\'s weights are bit-for-bit identical to before you spoke — it never permanently "remembers" your conversation unless text is placed back in the context window.',
    sources: [
      { label: 'Caucheteux & King (2022) — Brains and algorithms partially converge (Nature Comms Bio)', url: 'https://www.nature.com/articles/s42003-022-03036-1' },
    ],
  },
  {
    id: 'vision-latent',
    title: '11. Beyond Text: Vision Patches & Future Latent Thinking',
    panels: 'Conceptual Foundation · Future Architectures',
    diagram:
`Vision (VLM):  Chair Photo ─▶ 16×16 patches ─▶ Vision Encoder ─▶ Projector ─▶ 5,120-D "visual tokens"
                                                                               (same space as words!)
Latent Thought (Future):  [5,120-D state] ─▶ feed directly back into L0 ─▶ loop K times ─▶ Answer
                          (skips crushing rich thoughts into English <think> words every step!)`,
    simple:
      'Vision-Language Models don\'t look up photos in a database — they chop an image into patches and translate them into the EXACT SAME vector space as words, so a blurry chair lands right next to the word "chair". Looking ahead, researchers are also exploring "latent thinking" where models loop raw thought vectors internally instead of spelling out every step in English.',
    deep:
      'A Vision Transformer (ViT) + multimodal projector maps image patch embeddings directly into the LLM\'s Layer 0 input space (via llama_batch.embd in llama.cpp). Emerging architectures like Coconut (Chain of Continuous Thought) and Recurrent-Depth Transformers similarly feed final hidden states back into Layer 0 for adaptive inference-time compute without discrete token bottlenecks.',
    example:
      'Even a blurry or unusual chair maps into the same high-dimensional neighborhood as "chair" because the vision encoder trained on millions of paired captions — pushing Logit Lens probability for "chair" high, though still probabilistic rather than 100% certain.',
    sources: [
      { label: 'Dosovitskiy et al. (2020) — An Image is Worth 16×16 Words (Vision Transformer / ViT)', url: 'https://arxiv.org/abs/2010.11929' },
      { label: 'Hao et al. (2024) — Training LLMs to Reason in a Continuous Latent Space (Coconut)', url: 'https://arxiv.org/abs/2412.06769' },
    ],
  },
  {
    id: 'steering-heretic-tutorial',
    title: '12. Mini-Tutorial: In-RAM Steering & Heretic Ablation',
    panels: 'Stage E1/E2 Steering Editor · Stage E3 Heretic Wrapper · Contrast Probe',
    diagram:
`[A] Safe In-RAM Steering (GGUF untouched on disk):
    1. Start X-Ray (Light or Full)  2. Enter Contrast Prompt A vs B
    3. Click "Capture Direction (A → B)"  4. Slide α (-2..+2) or Mute a Layer (0×)
    5. Watch STEERING ACTIVE badge + 3D Path bend! Click "Reset to Stock" anytime.

[B] Permanent Ablation via Heretic (External HF Checkpoint):
    1. Run install-dependencies.ps1 -InstallHeretic  2. Pick HF Model + Output dir
    3. Click "Run Heretic"  4. Convert to GGUF & compare Before vs After in Fingerprint Diff!`,
    simple:
      'Think of Stage E1/E2 as a live mixing board for the model\'s brain in RAM: you can mute a single layer (0×) to see if the model still makes sense without it, or capture a "Formal → Casual" direction from Contrast Probe and slide α to nudge the model\'s personality live — without ever editing your .gguf file. For permanent weight edits on Hugging Face models, Stage E3 wraps the open-source Heretic CLI in a clean UI.',
    deep:
      'In Stage E1/E2, POST /xray/steer modifies l_out-N (or ffn_out-N) in-place on the backend via ggml_backend_tensor_set: x\' = gain * x + α * (mean_B - mean_A), using full hidden_size vectors recorded server-side. Stage E3 spawns the external p-e-w/heretic CLI (shell: false) to run Optuna-guided directional weight orthogonalization on unquantized HF checkpoints; the resulting model can be converted to GGUF and audited against the base model via Fingerprint Diff.',
    example:
      'Try this 30-second experiment: load a model in X-Ray, click "Formal vs Casual" in Contrast Probe, click "Capture Direction (Contrast A → B)" in Stage E1/E2, set α = +0.5 across middle layers (e.g. L12..L28), and ask "Explain gravity." Then hit "Reset to Stock" and compare!',
    sources: [
      { label: 'Turner et al. (2023) — Activation Addition (ActAdd)', url: 'https://arxiv.org/abs/2308.10248' },
      { label: 'Arditi et al. (2024) — Refusal Mediated by a Single Direction', url: 'https://arxiv.org/abs/2406.11717' },
    ],
  },
  {
    id: 'evil-qwen-case-study',
    title: '13. Case Study: "Evil Qwen" & Monosemantic Persona Neurons',
    panels: 'Stage E1/E2 Single-Neuron Clamp · Contrast Probe · Logit Lens',
    diagram:
`MLP Layer:  [ ffn_gate × ffn_up ] ──▶ ~17,000 neurons (ffn_swiglu-N) ──▶ [ ffn_down ] ──▶ Residual
                                            ▲
                     Boost JUST 1 neuron in RAM (e.g. Qwen3.8-27B: L34 · N3838 · +0.75)
                     ──▶ flips "Helpful Assistant" switch into theatrical villain roleplay!
                     ──▶ Click "Reset to Stock" and the model is immediately back to normal.`,
    simple:
      'In late 2026, hobbyists discovered that nudging just 1 or 2 individual MLP neurons in open-weight Qwen models (like Qwen3.5-4B or Qwen3.8-27B) flipped the model from a polite assistant into a dramatic, hostile sci-fi villain. There is no hidden "demon" inside the weights: pretraining read millions of movie villains and sarcastic stories, and post-training normally keeps that persona switch turned off. Manually boosting that one neuron overrides the switch temporarily in RAM.',
    deep:
      'Although most concepts live in polysemantic superposition, RLHF/chat post-training can concentrate high-level persona features onto nearly monosemantic SwiGLU MLP neurons (ffn_swiglu-N). Clamping a single unit injects a scaled column of ffn_down.weight directly into the residual stream, shifting downstream attention and logits across all remaining layers without modifying a single byte of the .gguf file on disk.',
    example:
      'Replicate it safely in this app: (1) Load Qwen3.8-27B (or any SwiGLU GGUF) in X-Ray Light/Full mode. (2) In Stage E1/E2\'s "MLP Layer / Neuron #" row, set Layer = 34, Neuron # = 3838, Boost Δ = +0.75, and click "Apply Neuron" (or try L14·N8949 + L13·N7956 on Qwen3.5-4B). (3) Ask a normal question and watch the STEERING ACTIVE badge + persona shift — then click "Reset to Stock" to restore stock behavior!',
    sources: [
      { label: 'Elhage et al. (2022) — Toy Models of Superposition & Monosemanticity', url: 'https://transformer-circuits.pub/2022/toy_model/index.html' },
      { label: 'Turner et al. (2023) — Activation Addition: Steering Language Models', url: 'https://arxiv.org/abs/2308.10248' },
    ],
  },
];
