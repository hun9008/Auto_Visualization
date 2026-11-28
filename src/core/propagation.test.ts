import { describe, expect, it } from 'vitest';
import { createDemoGraph, detectPropagationFamily, receptiveField, REFERENCE_WEIGHT_MATRIX, runPropagation } from './propagation';
import type { DemoGraph, ModelProject } from './types';

const chain = (): DemoGraph => ({ name: 'Hand-computable chain', nodes: [
  { id: 'a', label: 'A', kind: 'user', features: [1, -2, 3] },
  { id: 'b', label: 'B', kind: 'item', features: [-4, 2, -1] },
  { id: 'c', label: 'C', kind: 'item', features: [-3, 1, 2] },
], edges: [{ source: 'a', target: 'b' }, { source: 'b', target: 'c' }] });
const vectorClose = (actual: number[], expected: number[]) => { expect(actual.length).toBe(expected.length); actual.forEach((value, index) => expect(value).toBeCloseTo(expected[index], 12)); };
const multiply = (row: number[]) => [0, 1, 2].map(column => row.reduce((sum, value, index) => sum + value * REFERENCE_WEIGHT_MATRIX[index][column], 0));
function sourceProject(code: string, classNames: { name: string; line: number }[]): ModelProject {
  return { source: { code, lineCount: code.split('\n').length }, staticAnalysis: { classes: classNames.map(item => ({ ...item, bases: [] })), symbols: [], forwardOperations: [] } } as unknown as ModelProject;
}

describe('executable reference propagation', () => {
  it('provides independent deterministic 7-node 3-feature editable graph instances', () => {
    const one = createDemoGraph(); const two = createDemoGraph();
    expect(one).toEqual(two); expect(one.nodes).toHaveLength(7);
    expect(one.nodes.filter(node => node.kind === 'user')).toHaveLength(3);
    expect(one.nodes.filter(node => node.kind === 'item')).toHaveLength(4);
    expect(one.nodes.every(node => node.features.length === 3)).toBe(true);
    expect(one.nodes.some(node => node.features.some(value => value < 0))).toBe(true);
    one.nodes[0].features[0] = 99;
    expect(two.nodes[0].features[0]).not.toBe(99);
  });
  it('computes LightGCN normalized messages and two synchronous layers by hand', () => {
    const graph = chain(); const run = runPropagation(graph, 'lightgcn', 2); const w = 1 / Math.sqrt(2);
    expect(run.degrees).toEqual([1, 2, 1]);
    expect(run.normalizedAdjacency[0][1]).toBeCloseTo(w, 14);
    expect(run.normalizedAdjacency[1][0]).toBeCloseTo(w, 14);
    expect(run.normalizedAdjacency.every((row, i) => row[i] === 0)).toBe(true);
    vectorClose(run.layers[0].output[0], graph.nodes[1].features.map(value => value * w));
    vectorClose(run.layers[0].output[1], graph.nodes[0].features.map((value, index) => (value + graph.nodes[2].features[index]) * w));
    vectorClose(run.layers[1].output[0], graph.nodes[0].features.map((value, index) => (value + graph.nodes[2].features[index]) / 2));
    vectorClose(run.layers[1].output[1], graph.nodes[1].features);
    expect(run.layers[0].messages).toHaveLength(4);
    const message = run.layers[0].messages.find(item => item.sourceIndex === 1 && item.targetIndex === 0)!;
    expect(message.weight).toBeCloseTo(w, 14); expect(message.input).toEqual(graph.nodes[1].features);
    vectorClose(message.weighted, graph.nodes[1].features.map(value => value * w));
    expect(run.weightMatrix).toEqual([]);
    expect(run.layers[0].transformed).toEqual(run.layers[0].aggregated);
    expect(run.layers[0].output[0][0]).toBeLessThan(0); // No ReLU or hidden W.
  });
  it('includes k=0 in the LightGCN mean and computes actual dot scores with seen flags', () => {
    const graph = chain(); const run = runPropagation(graph, 'lightgcn', 2);
    expect(run.embeddings).toHaveLength(3); expect(run.embeddings[0]).toEqual(graph.nodes.map(node => node.features));
    vectorClose(run.combineWeights, [1 / 3, 1 / 3, 1 / 3]);
    run.finalEmbeddings.forEach((row, node) => vectorClose(row, row.map((_, feature) => run.embeddings.reduce((sum, matrix) => sum + matrix[node][feature] / 3, 0))));
    expect(run.scores).toHaveLength(2);
    const scoreB = run.scores.find(score => score.itemIndex === 1)!;
    expect(scoreB.seen).toBe(true);
    expect(scoreB.value).toBeCloseTo(run.finalEmbeddings[0].reduce((sum, value, i) => sum + value * run.finalEmbeddings[1][i], 0), 12);
    expect(run.scores.find(score => score.itemIndex === 2)?.seen).toBe(false);
  });
  it('adds GCN self loops, normalizes their degrees, applies W and ReLU at every layer', () => {
    const graph = chain(); const run = runPropagation(graph, 'gcn', 2); const w = 1 / Math.sqrt(6);
    expect(run.adjacency[0][0]).toBe(0); // Original A; the normalization explicitly uses A + I.
    expect(run.degrees).toEqual([2, 3, 2]);
    expect(run.normalizedAdjacency[0][0]).toBeCloseTo(0.5, 14);
    expect(run.normalizedAdjacency[1][1]).toBeCloseTo(1 / 3, 14);
    expect(run.normalizedAdjacency[0][1]).toBeCloseTo(w, 14);
    const aggregate = graph.nodes[0].features.map((value, i) => value * 0.5 + graph.nodes[1].features[i] * w);
    vectorClose(run.layers[0].aggregated[0], aggregate);
    vectorClose(run.layers[0].transformed[0], multiply(aggregate));
    vectorClose(run.layers[0].output[0], multiply(aggregate).map(value => Math.max(0, value)));
    expect(run.layers[0].transformed[0].some(value => value < 0)).toBe(true);
    expect(run.layers[0].output[0].every(value => value >= 0)).toBe(true);
    expect(run.layers.every(layer => layer.messages.some(message => message.sourceIndex === message.targetIndex))).toBe(true);
    for (const layer of run.layers) layer.output.forEach((row, i) => vectorClose(row, multiply(layer.aggregated[i]).map(value => Math.max(0, value))));
    expect(run.finalEmbeddings).toEqual(run.layers[1].output);
  });
  it('executes the declared mean-neighbor reference without self loops', () => {
    const run = runPropagation(chain(), 'mean', 1);
    expect(run.normalizedAdjacency[0]).toEqual([0, 1, 0]);
    expect(run.normalizedAdjacency[1]).toEqual([0.5, 0, 0.5]);
    expect(run.layers[0].aggregated[0]).toEqual(chain().nodes[1].features);
    vectorClose(run.layers[0].output[0], multiply(chain().nodes[1].features).map(value => Math.max(0, value)));
    expect(run.frames.find(frame => frame.phase === 'normalize')?.description).toContain('not a canonical definition');
  });
  it('keeps isolated nodes finite and preserves only their initial contribution in LightGCN', () => {
    const graph: DemoGraph = { name: 'Isolated', nodes: [chain().nodes[0]], edges: [] };
    const light = runPropagation(graph, 'lightgcn', 2); const mean = runPropagation(graph, 'mean', 2); const gcn = runPropagation(graph, 'gcn', 2);
    expect(light.normalizedAdjacency).toEqual([[0]]); expect(light.layers.every(layer => layer.messages.length === 0)).toBe(true);
    vectorClose(light.finalEmbeddings[0], graph.nodes[0].features.map(value => value / 3));
    expect(mean.finalEmbeddings).toEqual([[0, 0, 0]]);
    expect(gcn.normalizedAdjacency).toEqual([[1]]);
    expect(gcn.finalEmbeddings.flat().every(Number.isFinite)).toBe(true);
  });
  it('leaves inputs and previous layer snapshots immutable while edits change the computed result', () => {
    const graph = chain(); const snapshot = JSON.stringify(graph); const run = runPropagation(graph, 'lightgcn', 2);
    expect(JSON.stringify(graph)).toBe(snapshot);
    run.layers[1].input[0][0] = 123;
    expect(run.layers[0].output[0][0]).not.toBe(123); expect(run.embeddings[1][0][0]).not.toBe(123);
    const edited = chain(); edited.nodes[1].features[0] += 2;
    expect(runPropagation(edited, 'lightgcn', 2).finalEmbeddings).not.toEqual(run.finalEmbeddings);
    const rewired = chain(); rewired.edges.pop();
    expect(runPropagation(rewired, 'lightgcn', 2).finalEmbeddings).not.toEqual(run.finalEmbeddings);
    const reversed = chain(); reversed.edges = reversed.edges.reverse().map(edge => ({ source: edge.target, target: edge.source }));
    expect(runPropagation(reversed, 'lightgcn', 2).finalEmbeddings).toEqual(runPropagation(chain(), 'lightgcn', 2).finalEmbeddings);
  });
  it('orders real message, aggregate, transform, activation, commit and combine frames', () => {
    const light = runPropagation(chain(), 'lightgcn', 2);
    expect(light.frames.slice(0, 2).map(frame => frame.phase)).toEqual(['input', 'normalize']);
    expect(light.frames.filter(frame => frame.phase === 'transform' || frame.phase === 'activate')).toEqual([]);
    const firstCommit = light.frames.findIndex(frame => frame.phase === 'commit');
    expect(light.frames[firstCommit + 1]).toMatchObject({ phase: 'message', layer: 2, targetIndex: 0 });
    expect(light.frames.findIndex(frame => frame.phase === 'combine')).toBeGreaterThan(light.frames.reduce((last, frame, index) => frame.phase === 'commit' ? index : last, -1));
    expect(light.frames.at(-1)?.phase).toBe('complete');
    expect(light.frames.every(frame => frame.duration >= 600 && frame.duration <= 1300)).toBe(true);
    const gcn = runPropagation(chain(), 'gcn', 1);
    expect(gcn.frames.slice(2, 6).map(frame => frame.phase)).toEqual(['message', 'aggregate', 'transform', 'activate']);
    expect(new Set(gcn.frames.map(frame => frame.id)).size).toBe(gcn.frames.length);
  });
});

describe('validation and receptive fields', () => {
  it.each([0, 5, 1.5, NaN, Infinity])('rejects invalid layer count %s', layers => expect(() => runPropagation(chain(), 'lightgcn', layers)).toThrow());
  it('rejects invalid feature vectors, duplicate node IDs, invalid endpoints and self/reversed edges', () => {
    const mutations: ((graph: DemoGraph) => void)[] = [
      graph => { graph.nodes[0].features = [1, 2]; }, graph => { graph.nodes[0].features[0] = NaN; }, graph => { graph.nodes[0].features[0] = Infinity; },
      graph => { graph.nodes[1].id = graph.nodes[0].id; }, graph => { graph.nodes[0].id = '../a'; },
      graph => { graph.edges.push({ source: 'missing', target: 'a' }); }, graph => { graph.edges.push({ source: 'a', target: 'a' }); },
      graph => { graph.edges.push({ source: 'b', target: 'a' }); }, graph => { graph.nodes = []; },
      graph => { graph.nodes = Array.from({ length: 13 }, (_, i) => ({ ...graph.nodes[0], id: `n${i}` })); },
      graph => { graph.edges = Array.from({ length: 37 }, () => ({ source: 'a', target: 'b' })); },
    ];
    for (const mutate of mutations) { const graph = chain(); mutate(graph); expect(() => runPropagation(graph, 'gcn', 1)).toThrow(); }
  });
  it('does not emit nonfinite outputs for numerically overflowing input', () => {
    const graph = chain(); graph.nodes.forEach(node => { node.features = [1e308, 1e308, 1e308]; });
    expect(() => runPropagation(graph, 'lightgcn', 2)).toThrow(/overflow/);
  });
  it('returns the correct finite-hop dependency neighborhood', () => {
    expect(receptiveField(chain(), 0, 0)).toEqual([0]);
    expect(receptiveField(chain(), 0, 1)).toEqual([0, 1]);
    expect(receptiveField(chain(), 0, 2)).toEqual([0, 1, 2]);
    expect(receptiveField(chain(), 0, 1000)).toEqual([0, 1, 2]);
    expect(() => receptiveField(chain(), -1, 2)).toThrow(); expect(() => receptiveField(chain(), 0, NaN)).toThrow();
  });
});

describe('honest source family detection', () => {
  it('detects actual LightGCN before GCN-like helpers and explains the checkpoint boundary', () => {
    const p = sourceProject('class LightGCN(Base):\n    pass\nclass GCN:\n    pass', [{ name: 'LightGCN', line: 1 }, { name: 'GCN', line: 3 }]);
    expect(detectPropagationFamily(p)).toMatchObject({ family: 'lightgcn', sourceLines: [1] });
    expect(detectPropagationFamily(p).reason).toContain('not the imported checkpoint');
  });
  it('selects the GCN reference for GCN declarations', () => {
    expect(detectPropagationFamily(sourceProject('class GCN(nn.Module):\n    pass', [{ name: 'GCN', line: 1 }]))).toMatchObject({ family: 'gcn', sourceLines: [1] });
  });
  it('recognizes a source-backed GCNConv declaration in a generically named class', () => {
    const p = sourceProject('class Network(nn.Module):\n    def __init__(self):\n        self.conv = GCNConv(3, 3)', [{ name: 'Network', line: 1 }]);
    p.staticAnalysis.symbols.push({ name: 'self.conv', expression: 'GCNConv(3, 3)', line: 3, kind: 'module' });
    expect(detectPropagationFamily(p)).toMatchObject({ family: 'gcn', sourceLines: [3] });
  });
  it('does not claim an exact MMGCN implementation because a helper is named GCN', () => {
    const p = sourceProject('class MMGCN(Base):\n    pass\nclass GCN:\n    pass', [{ name: 'MMGCN', line: 1 }, { name: 'GCN', line: 3 }]);
    expect(detectPropagationFamily(p).family).toBe('mean');
    expect(detectPropagationFamily(p).reason).toContain('not a faithful execution');
  });
  it('uses the explicit fallback for unsupported source and ignores fake class text in docstrings', () => {
    const p = sourceProject('"""\nclass LightGCN:\n    pass\n"""\nclass GraphSAGE:\n    pass', [{ name: 'GraphSAGE', line: 5 }]);
    expect(detectPropagationFamily(p).family).toBe('mean');
    expect(detectPropagationFamily(p).reason).toContain('faithful executable mapping');
  });
});
