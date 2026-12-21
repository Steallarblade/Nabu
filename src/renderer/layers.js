function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = String(text);
  return node;
}

function formatBytes(bytes) {
  const n = Number(bytes) || 0;
  if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(1)} GB`;
  return `${(n / 1024 ** 2).toFixed(0)} MB`;
}

export function groupLayerSets(layers = []) {
  const groups = new Map();
  for (const layer of layers) {
    const signature = JSON.stringify((layer.tensors || []).map(({ name, shape, type }) => [String(name).replace(/^blk\.\d+\./, 'blk.#.'), shape, type]));
    const group = groups.get(signature) || { signature, layers: [], tensors: layer.tensors || [] };
    group.layers.push(layer);
    groups.set(signature, group);
  }
  const signatures = [...groups.values()].sort((a, b) => b.layers.length - a.layers.length);
  const commonSignature = signatures[0]?.signature;
  return signatures.map((group) => ({
    ...group,
    label: group.layers.length === 1 ? group.layers[0].label : `${group.layers.length} layers share this tensor set`,
    differs: group.signature !== commonSignature,
  }));
}

export function renderInventory(root, inventory, { onSelectTensor } = {}) {
  root.replaceChildren();
  if (!inventory) {
    root.append(element('h2', 'empty-title', 'Load a GGUF model to inspect its layers'));
    root.append(element('p', 'muted', 'The file reader inspects metadata, tensor names, shapes, and quantization types. It does not read tensor weights.'));
    root.append(element('p', 'notice', 'Activations, routing, attention, and matmul activity are unavailable in Attach mode.'));
    return;
  }

  const header = element('div', 'inventory-head');
  const title = element('div');
  title.append(element('h2', '', inventory.name));
  title.append(element('p', 'muted', inventory.filePath));
  header.append(title);
  header.append(element('span', 'mode-badge', 'GGUF metadata'));
  root.append(header);

  const facts = element('div', 'facts');
  const fields = [
    ['architecture', inventory.architecture, 'The GGUF header did not report general.architecture.'], ['quantization', inventory.quant ?? 'not in metadata', 'The GGUF header did not report a recognized general.file_type value.'],
    ['layers', inventory.layerCount, 'The GGUF header did not report a layer count or layer tensors.'], ['tensors', inventory.tensorCount, 'The GGUF header did not report tensors.'],
    ['hidden size', inventory.embeddingLength ?? 'not in metadata', 'The GGUF header did not report the architecture embedding_length.'],
    ['context', inventory.contextLength ?? 'not in metadata', 'The GGUF header did not report the architecture context_length.'],
    ['file size', formatBytes(inventory.sizeBytes), 'GGUF file size from the filesystem.'],
  ];
  for (const [label, value, reason] of fields) {
    const cell = element('div', 'fact');
    const text = element('b', '', value);
    if (value === 'not in metadata') { text.className = 'unavailable'; text.title = reason; }
    cell.append(element('span', 'muted', label), text);
    facts.append(cell);
  }
  root.append(facts);
  root.append(element('p', 'notice', 'Model file inventory only. Runtime activations and expert routing require X-Ray mode and an instrumented engine.'));
  root.append(element('p', 'muted small', inventory.verifiedEngineModel
    ? `This GGUF path came from the engine ${inventory.source === 'engine-command-line' ? '-m/--model argument' : '/props model_path'}.`
    : 'This is a user-selected GGUF; the app cannot verify it is the model loaded by the attached engine.'));

  const list = element('div', 'layer-list');
  for (const group of groupLayerSets(inventory.layers || [])) {
    const details = element('details', 'layer-row');
    const summary = element('summary');
    summary.append(element('span', `layer-name${group.differs ? ' layer-differs' : ''}`, `${group.label}${group.differs ? ' · tensor set differs' : ''}`));
    summary.append(element('span', 'muted', `${group.tensors.length} tensors per layer`));
    details.append(summary);
    details.addEventListener('toggle', () => {
      if (!details.open || details.dataset.loaded) return;
      const table = element('div', 'tensor-list');
      if (!group.tensors.length) table.append(element('div', 'tensor-empty', 'No tensors in this block in the file.'));
      for (const tensor of group.tensors) {
        const row = element('div', 'tensor-row');
        row.append(element('code', '', tensor.name));
        row.append(element('span', 'shape', `[${tensor.shape.join(' × ')}]`));
        row.append(element('span', 'dtype', tensor.type));
        if (typeof onSelectTensor === 'function') {
          row.classList.add('clickable');
          row.title = 'Click to inspect 64×64 weight heatmap in Live X-Ray';
          row.addEventListener('click', () => onSelectTensor(tensor.name));
        }
        table.append(row);
      }
      details.append(table);
      details.dataset.loaded = '1';
    });
    list.append(details);
  }
  root.append(list);
}
