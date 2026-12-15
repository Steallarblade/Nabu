# Modular Engine Adapters (`engines/`)

LLM Inference Visualizer separates engine-specific plumbing from the visualization UI via modular adapters under `engines/`.

## Built-in Adapters

| Folder | Engine | Mode | Real Capabilities |
|---|---|---|---|
| `llamacpp-xray/` | Patched `llama.cpp` (or compatible forks) | X-Ray | Live layers, 3D `vec_sample`, GPU Logit Lens, `MUL_MAT`, MoE `route`, 64×64 weight heatmaps |
| `strata/` | Strata (`strata --serve`) | Attach | `/metrics` JSON & Prometheus: speculative decoding acceptance rate, 3-tier VRAM/RAM/SSD expert cache hit rate, NVML hardware |
| `openai-generic/` | vLLM, LM Studio, Ollama, Maya, Basalt, etc. | Attach | Standard OpenAI-compatible HTTP timings & token counts |

## Adding Your Own Engine or `llama.cpp` Fork

1. Create a folder `engines/<your-engine>/` containing:
   - `engine.json` — declares `id`, `name`, `mode`, `capabilities`, and optional `buildRecipe`.
   - `adapter.js` — exports an adapter object matching the registry contract (`id`, `name`, `mode`, `capabilities`, and optional parser / `checkBuildStatus`).
2. Register your adapter in `engines/registry.js` (or call `registerEngine(adapter)`).
3. Any engine that emits the standard X-Ray SSE event contract documented in `xray/EVENTS.md` (`run_start`, `phase`, `layer`, `vec_sample`, `lens`, `route`, `spec_round`, `token`, `stop`) automatically lights up the matching panels in the **Live X-Ray** tab.
