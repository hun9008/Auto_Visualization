import { describe, expect, it } from 'vitest';
import { describeTensors, makeIllustrativePreview } from './tensors';
import type { ArchitectureNode, ModelProject, OperationKind, TensorSpec } from './types';

type FixtureNode = { id: string; name: string; line: number; kind?: OperationKind; dependencies?: string[]; output?: string | null; shape?: string };
function project(code: string, fixtures: FixtureNode[]): ModelProject {
  const lines = code.split('\n');
  const nodes: ArchitectureNode[] = fixtures.map(f => ({ id: f.id, label: f.name, kind: f.kind || 'operation', description: '', details: 'Not trusted for shape inference', sourceLines: [f.line], shape: f.shape || null, stream: 'Model.forward' }));
  const symbols = lines.flatMap((line, i) => {
    const match = /^\s*(self\.\w+)\s*=\s*(.*)$/.exec(line);
    return match ? [{ name: match[1], expression: match[2], line: i + 1, kind: /Parameter/.test(match[2]) ? 'parameter' as const : 'module' as const }] : [];
  });
  return { id: 'fixture', createdAt: '', input: { repoUrl: 'https://github.com/example/models', modelPath: 'model.py' },
    source: { repoUrl: 'https://github.com/example/models', modelPath: 'model.py', ref: 'main', commitSha: 'a'.repeat(40), rawUrl: '', code, lineCount: lines.length },
    staticAnalysis: { classes: [{ name: 'Model', line: 1, bases: [] }], methods: [], symbols,
      forwardOperations: fixtures.filter(f => !symbols.some(s => s.line === f.line && s.name === f.name)).map(f => ({ id: f.id, label: f.name, expression: lines[f.line - 1].trim(), line: f.line, endLine: f.line, kind: f.kind || 'operation', inputs: [], output: f.output === undefined ? `Model.forward::${f.name}@1` : f.output })) , warnings: [] },
    architecture: { title: 'Model', summary: '', mode: 'static', limitations: [], nodes, edges: fixtures.flatMap(f => (f.dependencies || []).map(source => ({ source, target: f.id }))) } };
}
const sizes = (spec: TensorSpec) => spec.axes.map(a => a.size);

describe('source-grounded tensor descriptions', () => {
  it('uses Linear source declaration for weight shape and keeps leading activation dimensions unresolved', () => {
    const p = project('class Model:\n    def __init__(self):\n        self.projection = nn.Linear(4, 8)\n    def forward(self, x):\n        h = self.projection(x)\n        return h', [
      { id: 'weight', name: 'self.projection', line: 3, kind: 'linear' }, { id: 'x', name: 'x', line: 4, kind: 'input' },
      { id: 'h', name: 'h', line: 5, kind: 'linear', dependencies: ['x', 'weight'] }, { id: 'out', name: 'Return', line: 6, kind: 'output', dependencies: ['h'], output: null },
    ]);
    const specs = describeTensors(p);
    expect(specs.map(s => s.id)).toEqual(p.architecture.nodes.map(n => n.id));
    expect(specs[0]).toMatchObject({ role: 'parameter', evidence: 'source' });
    expect(sizes(specs[0])).toEqual([8, 4]);
    expect(sizes(specs[2])).toEqual([null, 8]);
    expect(specs[2].evidence).toBe('symbolic');
    expect(sizes(specs[3])).toEqual([null, 8]);
  });
  it('describes an Embedding table and symbolic index lookup without loading weights', () => {
    const p = project('class Model:\n    def __init__(self):\n        self.embedding = nn.Embedding(10, 4)\n    def forward(self, ids):\n        h = self.embedding(ids)', [
      { id: 'weight', name: 'self.embedding', line: 3, kind: 'embedding' }, { id: 'ids', name: 'ids', line: 4, kind: 'input' },
      { id: 'h', name: 'h', line: 5, kind: 'embedding', dependencies: ['ids', 'weight'] },
    ]);
    const specs = describeTensors(p);
    expect(sizes(specs[0])).toEqual([10, 4]);
    expect(sizes(specs[1])).toEqual([null]);
    expect(sizes(specs[2])).toEqual([null, 4]);
    expect(specs[2].explanation).toContain('Unresolved axes remain symbolic');
  });
  it('retains source configuration symbols without fabricating their integer values', () => {
    const p = project('class Model:\n    def __init__(self):\n        self.embedding = nn.Embedding(self.n_users, config["embedding_size"])', [
      { id: 'weight', name: 'self.embedding', line: 3, kind: 'embedding' },
    ]);
    const spec = describeTensors(p)[0];
    expect(sizes(spec)).toEqual([null, null]);
    expect(spec.axes[0].label).toBe('n_users');
    expect(spec.notation).toContain('embedding_size');
    expect(spec.evidence).toBe('source');
  });
  it('ignores a model-generated shape unsupported by source', () => {
    const p = project('class Model:\n    def forward(self):\n        x = unknown_operation()', [{ id: 'x', name: 'x', line: 3, shape: '[1024, 4096]' }]);
    p.architecture.mode = 'llm';
    const spec = describeTensors(p)[0];
    expect(sizes(spec)).toEqual([null, null]);
    expect(spec.evidence).toBe('symbolic');
    expect(spec.explanation).toContain('Rank and dimensions have not been established');
  });
  it('reads rectangular tensor literals and explicit allocation sizes', () => {
    const p = project('class Model:\n    def forward(self):\n        a = torch.tensor([[1, 2, 3], [4, 5, 6]])\n        b = torch.zeros((3, 5), device=self.device)\n        c = torch.ones(self.num_nodes, self.width)', [
      { id: 'a', name: 'a', line: 3 }, { id: 'b', name: 'b', line: 4 }, { id: 'c', name: 'c', line: 5 },
    ]);
    const specs = describeTensors(p);
    expect(sizes(specs[0])).toEqual([2, 3]);
    expect(sizes(specs[1])).toEqual([3, 5]);
    expect(sizes(specs[2])).toEqual([null, null]);
    expect(specs[2].axes.map(a => a.label)).toEqual(['num_nodes', 'width']);
    expect(specs.every(s => s.evidence === 'source')).toBe(true);
  });
  it('does not invent a rectangular shape for a ragged literal', () => {
    const p = project('class Model:\n    def forward(self):\n        a = torch.tensor([[1], [2, 3]])', [{ id: 'a', name: 'a', line: 3 }]);
    expect(describeTensors(p)[0].evidence).toBe('symbolic');
  });
  it('follows matrix multiplication, concatenation, stack and mean from source operands', () => {
    const p = project('class Model:\n    def forward(self):\n        a = torch.zeros(2, 3)\n        b = torch.zeros(3, 5)\n        product = torch.mm(a, b)\n        fused = torch.cat([a, a], dim=1)\n        stacked = torch.stack([a, a], dim=1)\n        pooled = torch.mean(stacked, dim=1)', [
      { id: 'a', name: 'a', line: 3 }, { id: 'b', name: 'b', line: 4 },
      { id: 'product', name: 'product', line: 5, dependencies: ['a', 'b'] },
      { id: 'fused', name: 'fused', line: 6, dependencies: ['a', 'a'] },
      { id: 'stacked', name: 'stacked', line: 7, dependencies: ['a', 'a'] },
      { id: 'pooled', name: 'pooled', line: 8, dependencies: ['stacked'] },
    ]);
    const specs = describeTensors(p);
    expect(sizes(specs[2])).toEqual([2, 5]);
    expect(sizes(specs[3])).toEqual([2, 6]);
    expect(sizes(specs[4])).toEqual([2, 2, 3]);
    expect(sizes(specs[5])).toEqual([2, 3]);
    expect(specs[2].evidence).toBe('source');
  });
  it('uses a symbolic stack count for a list variable, rather than guessing the loop count', () => {
    const p = project('class Model:\n    def forward(self):\n        a = torch.zeros(2, 3)\n        stacked = torch.stack(embeddings_list, dim=1)', [
      { id: 'a', name: 'a', line: 3 }, { id: 'stack', name: 'stacked', line: 4, dependencies: ['a'] },
    ]);
    const spec = describeTensors(p)[1];
    expect(sizes(spec)).toEqual([2, null, 3]);
    expect(spec.explanation).toContain('loop length and mutations are unresolved');
  });
  it('uses lexical operand references for repeated concatenation and transposed matrix products', () => {
    const p = project('class Model:\n    def forward(self):\n        a = torch.zeros(2, 3)\n        b = torch.zeros(5, 3)\n        fused = torch.cat([a, a], dim=1)\n        scores = torch.matmul(a, b.transpose(0, 1))', [
      { id: 'a', name: 'a', line: 3 }, { id: 'b', name: 'b', line: 4 },
      { id: 'fused', name: 'fused', line: 5, dependencies: ['a'] },
      { id: 'scores', name: 'scores', line: 6, dependencies: ['b', 'a'] },
    ]);
    const specs = describeTensors(p);
    expect(sizes(specs[2])).toEqual([2, 6]);
    expect(sizes(specs[3])).toEqual([2, 5]);
  });
  it('flags incompatible declared matrix dimensions instead of reporting a valid output shape', () => {
    const p = project('class Model:\n    def forward(self):\n        a = torch.zeros(2, 3)\n        b = torch.zeros(4, 5)\n        result = torch.mm(a, b)', [
      { id: 'a', name: 'a', line: 3 }, { id: 'b', name: 'b', line: 4 }, { id: 'r', name: 'result', line: 5, dependencies: ['a', 'b'] },
    ]);
    const spec = describeTensors(p)[2];
    expect(spec.evidence).toBe('symbolic'); expect(sizes(spec)).toEqual([null, null]);
    expect(spec.explanation).toContain('incompatible');
  });
  it('keeps unknown shape variables and conditional branches explicitly symbolic', () => {
    const p = project('class Model:\n    def __init__(self):\n        self.layer = nn.Linear(3, 8)\n    def forward(self):\n        a = torch.zeros(shape)\n        b = self.layer(a) if enabled else a', [
      { id: 'a', name: 'a', line: 5 }, { id: 'b', name: 'b', line: 6, dependencies: ['a'] },
    ]);
    const specs = describeTensors(p);
    expect(specs[0].evidence).toBe('symbolic'); expect(specs[0].explanation).toContain('actual rank');
    expect(specs[1].evidence).toBe('symbolic'); expect(sizes(specs[1])).toEqual([null, null]);
    expect(specs[1].explanation).toContain('runtime branch');
  });
  it('keeps None and Python primitive initializers structural instead of fabricating matrices', () => {
    const p = project('class Model:\n    def forward(self):\n        representation = None\n        count = 3\n        enabled = False\n        self.result = torch.zeros(2, 4)', [
      { id: 'none', name: 'representation', line: 3 },
      { id: 'count', name: 'count', line: 4 },
      { id: 'enabled', name: 'enabled', line: 5 },
      { id: 'result', name: 'self.result', line: 6 },
    ]);
    const specs = describeTensors(p);
    expect(specs[0]).toMatchObject({ notation: 'None', axes: [], evidence: 'source' });
    expect(specs[0].explanation).toContain('not a tensor');
    expect(specs[1]).toMatchObject({ notation: 'scalar', axes: [], evidence: 'source' });
    expect(specs[2]).toMatchObject({ notation: 'scalar', axes: [], evidence: 'source' });
    expect(specs[1].explanation).toContain('not a tensor');
    expect(sizes(specs[3])).toEqual([2, 4]);
    expect(makeIllustrativePreview(specs[0])).toMatchObject({ shape: [1, 1, 1], provenance: 'illustrative' });
  });
  it('represents tuple output as a collection instead of a single tensor', () => {
    const p = project('class Model:\n    def forward(self):\n        a = torch.zeros(2, 3)\n        b = torch.zeros(4, 3)\n        return a, b', [
      { id: 'a', name: 'a', line: 3 }, { id: 'b', name: 'b', line: 4 }, { id: 'out', name: 'Return', line: 5, kind: 'output', dependencies: ['a', 'b'], output: null },
    ]);
    const spec = describeTensors(p)[2];
    expect(spec.role).toBe('output'); expect(spec.notation).toBe('tuple[2]');
    expect(spec.evidence).toBe('symbolic'); expect(spec.explanation).toContain('not one tensor');
  });
});

describe('illustrative tensor samples', () => {
  const spec: TensorSpec = { id: 'sample', nodeId: 'sample', name: 'h', role: 'intermediate', axes: [{ label: 'N', size: null }, { label: 'F', size: null }, { label: 'K', size: null }], notation: '[N × F × K]', operation: '', sourceLines: [], evidence: 'symbolic', explanation: '' };
  it('is deterministic for the same spec and seed and has explicit illustrative provenance', () => {
    const one = makeIllustrativePreview(spec, { seed: 4 });
    expect(one).toEqual(makeIllustrativePreview(spec, { seed: 4 }));
    expect(one.values).not.toEqual(makeIllustrativePreview(spec, { seed: 5 }).values);
    expect(one.provenance).toBe('illustrative');
    expect(one.values.length).toBe(one.shape[0] * one.shape[1] * one.shape[2]);
    expect(one.values.every(value => value >= -1 && value <= 1 && Number.isFinite(value))).toBe(true);
  });
  it('caps all sample dimensions and total budget, including malicious options', () => {
    const preview = makeIllustrativePreview(spec, { rows: 1e20, columns: Infinity, depth: 9999, seed: NaN });
    expect(preview.shape[0]).toBeLessThanOrEqual(8); expect(preview.shape[1]).toBeLessThanOrEqual(8); expect(preview.shape[2]).toBeLessThanOrEqual(4);
    expect(preview.values.length).toBeLessThanOrEqual(256);
    const invalid = makeIllustrativePreview(spec, { rows: NaN, columns: -999, depth: 0.25 });
    expect(invalid.shape).toEqual([4, 1, 1]);
  });
  it('keeps empty tensor samples empty and scalar samples at one illustrative value', () => {
    const empty = makeIllustrativePreview({ ...spec, axes: [{ label: 'rows', size: 0 }, { label: 'features', size: 5 }] });
    expect(empty.shape).toEqual([0, 5, 1]); expect(empty.values).toEqual([]);
    const scalar = makeIllustrativePreview({ ...spec, axes: [] });
    expect(scalar.shape).toEqual([1, 1, 1]); expect(scalar.values).toHaveLength(1);
  });
  it('samples at most known dimensions and does not mutate the tensor description', () => {
    const small = { ...spec, axes: [{ label: 'rows', size: 2 }, { label: 'columns', size: 3 }] };
    const before = JSON.stringify(small);
    expect(makeIllustrativePreview(small, { rows: 8, columns: 8, depth: 4 }).shape).toEqual([2, 3, 1]);
    expect(JSON.stringify(small)).toBe(before);
    expect(makeIllustrativePreview({ ...small, axes: [] }).shape).toEqual([1, 1, 1]);
  });
});
