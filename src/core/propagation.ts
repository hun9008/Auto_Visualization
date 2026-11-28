import type { DemoGraph, ModelProject, NeighborMessage, PropagationFamily, PropagationFrame, PropagationLayer, PropagationRun } from './types';

/** A declared reference parameter, shared across every GCN/mean layer. Row vectors multiply H W. */
export const REFERENCE_WEIGHT_MATRIX: readonly (readonly number[])[] = Object.freeze([
  Object.freeze([0.7, -0.3, 0.2]),
  Object.freeze([0.1, 0.8, -0.4]),
  Object.freeze([-0.2, 0.4, 0.6]),
]);
const copyMatrix = (matrix: readonly (readonly number[])[]) => matrix.map(row => [...row]);
const zeroMatrix = (rows: number, columns: number) => Array.from({ length: rows }, () => Array(columns).fill(0) as number[]);
const checked = (value: number): number => {
  if (!Number.isFinite(value)) throw new RangeError('Numeric overflow. Use smaller finite feature values.');
  return value;
};
const display = (values: number[]) => `[${values.map(value => Math.abs(value) < 1e-9 ? '0' : Number(value.toFixed(3))).join(', ')}]`;

export function createDemoGraph(): DemoGraph {
  return {
    name: 'Synthetic user–item graph',
    nodes: [
      { id: 'u1', label: 'User A', kind: 'user', features: [0.8, -0.4, 0.6] },
      { id: 'u2', label: 'User B', kind: 'user', features: [-0.2, 0.9, 0.3] },
      { id: 'u3', label: 'User C', kind: 'user', features: [0.4, 0.1, -0.7] },
      { id: 'i1', label: 'Graph item', kind: 'item', features: [0.7, 0.2, -0.1] },
      { id: 'i2', label: 'Vision item', kind: 'item', features: [-0.6, 0.5, 0.8] },
      { id: 'i3', label: 'Language item', kind: 'item', features: [0.2, -0.8, 0.4] },
      { id: 'i4', label: 'Multimodal item', kind: 'item', features: [0.5, 0.6, -0.3] },
    ],
    edges: [
      { source: 'u1', target: 'i1' }, { source: 'u1', target: 'i2' }, { source: 'u1', target: 'i3' },
      { source: 'u2', target: 'i2' }, { source: 'u2', target: 'i3' }, { source: 'u2', target: 'i4' },
      { source: 'u3', target: 'i1' }, { source: 'u3', target: 'i4' },
    ],
  };
}

function validateGraph(graph: DemoGraph): DemoGraph {
  if (!graph || typeof graph !== 'object' || typeof graph.name !== 'string' || graph.name.length > 160 ||
      !Array.isArray(graph.nodes) || !Array.isArray(graph.edges)) throw new TypeError('A graph needs a name, nodes, and edges.');
  if (graph.nodes.length < 1 || graph.nodes.length > 12) throw new RangeError('Use between 1 and 12 graph nodes.');
  if (graph.edges.length > 36) throw new RangeError('Use at most 36 undirected edges.');
  const ids = new Set<string>();
  for (const node of graph.nodes) {
    if (!node || typeof node.id !== 'string' || !/^[A-Za-z0-9_-]{1,40}$/.test(node.id) || ids.has(node.id)) throw new TypeError('Node IDs must be unique, nonempty letters, numbers, underscores, or hyphens.');
    if (typeof node.label !== 'string' || !node.label.trim() || node.label.length > 80 || (node.kind !== 'user' && node.kind !== 'item')) throw new TypeError('Each node needs a label and a user or item kind.');
    if (!Array.isArray(node.features) || node.features.length !== 3 || node.features.some(value => typeof value !== 'number' || !Number.isFinite(value))) throw new TypeError('Each node needs exactly three finite numeric features.');
    ids.add(node.id);
  }
  const pairs = new Set<string>();
  for (const edge of graph.edges) {
    if (!edge || typeof edge.source !== 'string' || typeof edge.target !== 'string' || !ids.has(edge.source) || !ids.has(edge.target)) throw new TypeError('Every edge endpoint must name an existing node.');
    if (edge.source === edge.target) throw new TypeError('Input edges cannot be self loops. The GCN reference adds them explicitly.');
    const key = [edge.source, edge.target].sort().join(':');
    if (pairs.has(key)) throw new TypeError('Undirected edges must be unique, including reversed duplicates.');
    pairs.add(key);
  }
  return { name: graph.name, nodes: graph.nodes.map(node => ({ ...node, features: [...node.features] })), edges: graph.edges.map(edge => ({ ...edge })) };
}

/** Execute small reference operations on explicit editable data. No imported Python is run. */
export function runPropagation(inputGraph: DemoGraph, family: PropagationFamily, layerCount: number): PropagationRun {
  if (!['lightgcn', 'gcn', 'mean'].includes(family)) throw new TypeError('Unknown propagation reference family.');
  if (!Number.isInteger(layerCount) || layerCount < 1 || layerCount > 4) throw new RangeError('Use 1 to 4 propagation layers.');
  const graph = validateGraph(inputGraph);
  const count = graph.nodes.length;
  const indices = new Map(graph.nodes.map((node, index) => [node.id, index]));
  const adjacency = zeroMatrix(count, count);
  for (const edge of graph.edges) { const a = indices.get(edge.source)!; const b = indices.get(edge.target)!; adjacency[a][b] = 1; adjacency[b][a] = 1; }
  const effective = copyMatrix(adjacency);
  if (family === 'gcn') for (let index = 0; index < count; index++) effective[index][index] = 1;
  const degrees = effective.map(row => row.reduce((sum, value) => sum + value, 0));
  const normalizedAdjacency = effective.map((row, target) => row.map((value, source) => !value ? 0 : family === 'mean' ? 1 / degrees[target] : 1 / Math.sqrt(degrees[target] * degrees[source])));
  const weightMatrix = family === 'lightgcn' ? [] : copyMatrix(REFERENCE_WEIGHT_MATRIX);
  const embeddings = [graph.nodes.map(node => [...node.features])];
  const layers: PropagationLayer[] = [];
  const frames: PropagationFrame[] = [];
  const addFrame = (phase: PropagationFrame['phase'], layer: number, targetIndex: number | null, title: string, description: string, duration: number, featureIndex: number | null = targetIndex === null ? null : 0) => {
    frames.push({ id: `${phase}-${layer}-${targetIndex ?? 'all'}`, phase, layer, targetIndex, featureIndex, title, description, duration });
  };
  addFrame('input', 0, null, 'Start with explicit input features', `E⁽⁰⁾ contains ${count} nodes × 3 features. These editable values are the inputs to this reference computation, not weights from the imported model.`, 1200);
  addFrame('normalize', 0, null, family === 'gcn' ? 'Add self loops and normalize A + I' : family === 'lightgcn' ? 'Normalize the interaction graph' : 'Assign mean-neighbor weights',
    family === 'gcn' ? 'Use Â = D̃⁻¹ᐟ²(A + I)D̃⁻¹ᐟ². Degrees include the added self loop. Every message weight below comes from this matrix.' :
      family === 'lightgcn' ? 'Use Â = D⁻¹ᐟ² A D⁻¹ᐟ², with no self loops. Each linked pair receives weight 1 / √(dᵤ dᵥ); isolated rows stay zero.' :
        'Use a weight of 1 / dᵥ for each neighbor of target v, with no self loops. This is a mean-neighbor reference, not a canonical definition of every GNN.', 1300);
  for (let index = 1; index <= layerCount; index++) {
    const input = copyMatrix(embeddings[index - 1]);
    const messages: NeighborMessage[] = [];
    const aggregated = zeroMatrix(count, 3);
    for (let target = 0; target < count; target++) {
      for (let source = 0; source < count; source++) {
        const weight = normalizedAdjacency[target][source];
        if (!weight) continue;
        const weighted = input[source].map(value => checked(value * weight));
        messages.push({ sourceIndex: source, targetIndex: target, weight, input: [...input[source]], weighted: [...weighted] });
        for (let feature = 0; feature < 3; feature++) aggregated[target][feature] = checked(aggregated[target][feature] + weighted[feature]);
      }
    }
    const transformed = family === 'lightgcn' ? copyMatrix(aggregated) : aggregated.map(row => Array.from({ length: 3 }, (_, column) => checked(row.reduce((sum, value, feature) => checked(sum + value * weightMatrix[feature][column]), 0))));
    const output = family === 'lightgcn' ? copyMatrix(transformed) : transformed.map(row => row.map(value => Math.max(0, value)));
    layers.push({ index, input, aggregated, transformed, output, messages });
    embeddings.push(copyMatrix(output));
    for (let target = 0; target < count; target++) {
      const name = graph.nodes[target].label;
      const incoming = messages.filter(message => message.targetIndex === target);
      addFrame('message', index, target, `Layer ${index}: send messages to ${name}`, incoming.length ? `${incoming.length} incoming message${incoming.length === 1 ? '' : 's'} use frozen layer-${index - 1} features. Each vector is multiplied by its displayed normalization weight before arriving.` : 'This node has no incoming messages in this reference. Its aggregate will be the zero vector.', 1100);
      addFrame('aggregate', index, target, `Layer ${index}: aggregate at ${name}`, `Sum the incoming weighted vectors to obtain ${display(aggregated[target])}. No node reads a partially updated neighbor.`, 900);
      if (family !== 'lightgcn') {
        addFrame('transform', index, target, `Layer ${index}: multiply by W`, `${display(aggregated[target])} W = ${display(transformed[target])}. W is the fixed, explicitly declared 3 × 3 reference matrix shared across layers.`, 900);
        addFrame('activate', index, target, `Layer ${index}: apply ReLU`, `ReLU(${display(transformed[target])}) = ${display(output[target])}. Negative transformed entries become zero.`, 700);
      }
    }
    addFrame('commit', index, null, `Commit layer ${index} together`, family === 'lightgcn' ? `E⁽${index}⁾ = Â E⁽${index - 1}⁾. All ${count} outputs become the next layer's inputs together; no W, bias, or activation is applied.` : `H⁽${index}⁾ = ReLU(Â H⁽${index - 1}⁾ W). All ${count} outputs become the next layer's inputs together.`, 1100);
  }
  const combineWeights = family === 'lightgcn' ? Array(layerCount + 1).fill(1 / (layerCount + 1)) as number[] : Array.from({ length: layerCount + 1 }, (_, index) => index === layerCount ? 1 : 0);
  const finalEmbeddings = family === 'lightgcn' ? zeroMatrix(count, 3).map((row, node) => row.map((_, feature) => checked(embeddings.reduce((sum, matrix) => checked(sum + matrix[node][feature] / (layerCount + 1)), 0)))) : copyMatrix(embeddings[layerCount]);
  if (family === 'lightgcn') for (let target = 0; target < count; target++) {
    addFrame('combine', layerCount, target, `Combine every layer for ${graph.nodes[target].label}`, `Average E⁽⁰⁾ through E⁽${layerCount}⁾ with weight 1 / ${layerCount + 1} each. The initial embedding is included. Result: ${display(finalEmbeddings[target])}.`, 1000);
  }
  const scores: PropagationRun['scores'] = [];
  for (let userIndex = 0; userIndex < count; userIndex++) {
    if (graph.nodes[userIndex].kind !== 'user') continue;
    for (let itemIndex = 0; itemIndex < count; itemIndex++) {
      if (graph.nodes[itemIndex].kind !== 'item') continue;
      const value = checked(finalEmbeddings[userIndex].reduce((sum, feature, channel) => checked(sum + feature * finalEmbeddings[itemIndex][channel]), 0));
      scores.push({ userIndex, itemIndex, value, seen: Boolean(adjacency[userIndex][itemIndex]) });
    }
    if (scores.some(score => score.userIndex === userIndex)) addFrame('score', layerCount, userIndex, `Score items for ${graph.nodes[userIndex].label}`, 'Compute each score as the dot product of the final user and item vectors. Existing interaction edges are marked seen; these toy scores are not a trained recommendation benchmark.', 1200, null);
  }
  addFrame('complete', layerCount, null, 'Reference computation complete', 'Every displayed message, aggregate, transform, embedding, and score was calculated from the editable toy graph. The imported Python model and its checkpoint were not executed.', 1200);
  return { family, graph, adjacency, normalizedAdjacency, degrees, weightMatrix, layers, embeddings, finalEmbeddings, combineWeights, scores, frames };
}

/** Pick a clearly identified reference family without claiming source-faithful arbitrary execution. */
export function detectPropagationFamily(project: ModelProject): { family: PropagationFamily; reason: string; sourceLines: number[] } {
  const lines = project.source.code.split('\n');
  const classes = project.staticAnalysis.classes.filter(item => Number.isInteger(item.line) && item.line >= 1 && item.line <= lines.length && new RegExp(`^\\s*class\\s+${item.name}\\b`).test(lines[item.line - 1])).map(item => ({ name: item.name, line: item.line }));
  const primary = classes[0];
  const light = classes.find(item => /^LightGCN$/i.test(item.name));
  if (light && (!primary || primary.name === light.name)) return { family: 'lightgcn', sourceLines: [light.line], reason: 'The source declares LightGCN. This reference executes normalized neighbor propagation with no self loops, transformation, or activation, then averages layers including the initial embedding. It uses editable toy inputs, not the imported checkpoint.' };
  const multimodal = primary && /^(?:MMGCN|MMRec|DualGNN|LATTICE|FREEDOM|BM3|MGCN|GRCN|LGMRec|DRAGON|SLMRec|SMORE|PGL|MMGCF|MSCA)$/i.test(primary.name);
  if (multimodal) return { family: 'mean', sourceLines: [primary.line], reason: `The source declares ${primary.name}, a multimodal model whose complete pipeline is not implemented by this demo. A mean-neighbor GNN reference is provided for message-passing exploration; it is not a faithful execution of this model.` };
  const gcn = primary && /^GCN(?:Net|Model)?$/i.test(primary.name);
  const convDeclaration = [...project.staticAnalysis.symbols, ...project.staticAnalysis.forwardOperations].find(item => /\bGCNConv\s*\(/.test(item.expression));
  const convLine = convDeclaration ? convDeclaration.line - 1 : -1;
  if (gcn || convLine >= 0) return { family: 'gcn', sourceLines: [...new Set([...(gcn ? [primary.line] : []), ...(convLine >= 0 ? [convLine + 1] : [])])], reason: 'GCN or GCNConv is declared in source. This reference computes self-loop symmetric normalization, a fixed declared W, and ReLU at every layer. Source-specific training, parameters, dropout, and output-layer behavior are not reproduced.' };
  return { family: 'mean', sourceLines: primary ? [primary.line] : [], reason: `A faithful executable mapping for ${primary?.name || 'this source file'} is unavailable. This demo uses an explicitly labeled mean-neighbor GNN reference with a fixed W and ReLU; it is not a canonical implementation of every GNN or a run of the imported model.` };
}

/** Nodes within at most hops undirected edges, including the selected node itself. */
export function receptiveField(inputGraph: DemoGraph, nodeIndex: number, hops: number): number[] {
  const graph = validateGraph(inputGraph);
  if (!Number.isInteger(nodeIndex) || nodeIndex < 0 || nodeIndex >= graph.nodes.length) throw new RangeError('Select an existing node index.');
  if (!Number.isInteger(hops) || hops < 0 || !Number.isFinite(hops)) throw new RangeError('Hop count must be a nonnegative finite integer.');
  const indices = new Map(graph.nodes.map((node, index) => [node.id, index]));
  const neighbors = graph.nodes.map(() => [] as number[]);
  for (const edge of graph.edges) { const a = indices.get(edge.source)!; const b = indices.get(edge.target)!; neighbors[a].push(b); neighbors[b].push(a); }
  const seen = new Set([nodeIndex]); let frontier = [nodeIndex];
  for (let hop = 0; hop < Math.min(hops, graph.nodes.length) && frontier.length; hop++) {
    const next: number[] = [];
    for (const index of frontier) for (const neighbor of neighbors[index]) if (!seen.has(neighbor)) { seen.add(neighbor); next.push(neighbor); }
    frontier = next;
  }
  return [...seen].sort((a, b) => a - b);
}
