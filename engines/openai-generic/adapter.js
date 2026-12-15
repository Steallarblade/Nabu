export const openaiGenericAdapter = {
  id: 'openai-generic',
  name: 'OpenAI-Compatible Server (vLLM, LM Studio, Ollama, Maya, Basalt)',
  mode: 'attach',
  capabilities: {
    layers: false,
    vec_sample: false,
    lens: false,
    matmul: false,
    route: false,
    weight_heatmap: false,
    spec_decode: false,
  },
};
