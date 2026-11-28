import { describe, expect, it } from 'vitest';
import { buildExecutionPlan, matchesExecutionCell } from './execution';
import type { ArchitectureNode, ModelProject, TensorSpec } from './types';

function fixture(expression = 'h = torch.sparse.mm(A, E)') {
  const code = `A = torch.ones(4, 4)\nE = torch.ones(4, 3)\n${expression}\nreturn h`;
  const nodes: ArchitectureNode[] = [
    { id: 'A', label: 'A', kind: 'input', sourceLines: [1], details: '', description: '', shape: null },
    { id: 'E', label: 'E', kind: 'input', sourceLines: [2], details: '', description: '', shape: null },
    { id: 'h', label: 'h', kind: 'propagation', sourceLines: [3], details: 'fake LLM expression: softmax(E)', description: '', shape: null },
  ];
  const project: ModelProject = { id: 'trace', createdAt: '', input: { repoUrl: '', modelPath: 'model.py' }, source: { code, repoUrl: '', modelPath: 'model.py', ref: '', commitSha: '', rawUrl: '', lineCount: 4 }, staticAnalysis: { classes: [], methods: [], symbols: [], forwardOperations: [], warnings: [] }, architecture: { title: 'Source', summary: '', mode: 'static', nodes, edges: [{ source: 'A', target: 'h', label: 'A' }, { source: 'E', target: 'h', label: 'E' }], limitations: [] } };
  const specs: TensorSpec[] = nodes.map(node => ({ id: node.id, nodeId: node.id, name: node.label, axes: [{ label: 'N', size: 4 }, { label: 'F', size: node.id === 'A' ? 4 : 3 }], role: node.kind === 'input' ? 'input' : 'intermediate', notation: '[4 × 3]', operation: node.details, sourceLines: node.sourceLines, evidence: 'source', explanation: '' }));
  const plan = () => buildExecutionPlan(project, nodes, project.architecture.edges, specs, { nodeId: 'h', row: 1, column: 2, depth: 0 });
  return { project, nodes, specs, plan };
}

describe('source-driven architecture procedures', () => {
  it('uses exact source, selected output indices and every inner term, independent of LLM prose', () => {
    const { plan } = fixture();
    const frames = plan().frames.filter(frame => frame.nodeId === 'h');
    expect(frames[0].formula).toBe('h[1,2] = Σₖ A[1,k] × E[k,2]');
    expect(frames[0].sourceLines).toEqual([3]);
    expect(frames[0].expression).toBe('h = torch.sparse.mm(A, E)');
    expect(frames.filter(frame => frame.phase === 'multiply')).toHaveLength(3);
    expect(frames.find(frame => frame.title === 'Continue across the inner dimension')?.formula).toContain('…3');
    const term = frames.find(frame => frame.phase === 'multiply')!;
    expect(term.highlights).toContainEqual({ nodeId: 'E', row: 0, column: 2, role: 'term' });
    expect(term.transfers).toHaveLength(2);
    expect(term.transfers.every(transfer => transfer.to.row === 1 && transfer.to.column === 2)).toBe(true);
    expect(frames.some(frame => /softmax/i.test(frame.formula))).toBe(false);
  });
  it('maps transposed storage indices correctly and rejects incompatible known dimensions', () => {
    const transposed = fixture('h = torch.matmul(E, A.transpose(0, 1))');
    // E is 4×3; make A 4×3 so E @ A.T is valid.
    transposed.specs[0].axes[1].size = 3;
    const term = transposed.plan().frames.find(frame => frame.phase === 'multiply')!;
    expect(term.formula).toBe('E[1,0] × A[2,0]');
    expect(term.highlights).toContainEqual({ nodeId: 'A', row: 2, column: 0, role: 'term' });
    transposed.specs[0].axes[1].size = 7;
    expect(transposed.plan().frames.find(frame => frame.nodeId === 'h')?.note).toContain('do not match');
  });
  it('preserves unknown dimensions and stops at composed calls, conditionals and unknown operators', () => {
    const unknown = fixture(); unknown.specs[0].axes[1].size = null; unknown.specs[1].axes[0].size = null;
    expect(unknown.plan().frames.find(frame => frame.title === 'Continue across the inner dimension')?.formula).toContain('K−1');
    for (const expression of ['h = self.custom_gnn(E)', 'h = torch.matmul(A, E) + F.relu(E)', 'h = torch.matmul(A, E) if flag else E', 'h = torch.matmul(A, F.relu(E))']) {
      const frames = fixture(expression).plan().frames.filter(frame => frame.nodeId === 'h');
      expect(frames[0].phase).toBe('boundary');
      expect(frames.some(frame => frame.phase === 'multiply')).toBe(false);
    }
  });
  it('replays the source loop body without substituting a fixed layer count or adding GCN operations', () => {
    const f = fixture();
    f.project.source.code = 'A = torch.ones(4, 4)\nE = torch.ones(4, 3)\nfor k in range(self.n_layers):\n    h = torch.sparse.mm(A, E)\n    layers.append(h)';
    f.project.source.lineCount = 5; f.nodes[2].sourceLines = [3, 4, 5]; f.specs[2].sourceLines = [3, 4, 5];
    const frames = f.plan().frames.filter(frame => frame.nodeId === 'h');
    expect(frames[0].title).toBe('Enter source loop');
    expect(frames.find(frame => frame.phase === 'multiply')?.sourceLines).toEqual([4]);
    expect(frames.find(frame => frame.expression === 'layers.append(h)')?.sourceLines).toEqual([5]);
    expect(frames.some(frame => /ReLU|softmax|fixed W/.test(frame.formula))).toBe(false);
    expect(frames[0].note).toContain('Symbolic loop iteration k');
  });
  it('uses the source axis for softmax, mean and stacking', () => {
    const softmax = fixture('h = F.softmax(E, dim=0)').plan().frames.filter(frame => frame.nodeId === 'h');
    expect(softmax.some(frame => frame.formula === 'm = max(E, dim=0)')).toBe(true);
    expect(softmax[0].highlights).toContainEqual({ nodeId: 'E', column: 2, role: 'input' });
    expect(fixture('h = torch.mean(E, dim=1)').plan().frames.some(frame => frame.formula === 'h = s / count(dim=1)')).toBe(true);
    expect(fixture('h = torch.stack([A, E], dim=1)').plan().frames.some(frame => frame.title === 'Insert a layer / collection axis')).toBe(true);
  });
  it('respects Linear weight orientation and bias=False from the local class declaration', () => {
    const f = fixture('h = self.lin(E)');
    f.project.staticAnalysis.classes = [{ name: 'Net', line: 1, bases: [] }];
    f.project.staticAnalysis.symbols = [{ name: 'self.lin', line: 1, expression: 'nn.Linear(3, 2, bias=False)', kind: 'module' }];
    f.nodes[2].stream = 'Net.forward'; f.nodes[0].label = 'self.lin'; f.specs[0].name = 'self.lin';
    f.specs[0].axes = [{ label: 'out', size: 2 }, { label: 'in', size: 3 }];
    f.project.architecture.edges[0].label = 'self.lin';
    const frames = f.plan().frames.filter(frame => frame.nodeId === 'h');
    expect(frames.find(frame => frame.phase === 'multiply')?.formula).toBe('E[1,0] × self.lin.weight[2,0]');
    expect(frames.some(frame => frame.formula.includes('.bias'))).toBe(false);
  });
  it('matches selected cells exactly without wrapping indices into the displayed sample', () => {
    const h = { nodeId: 'E', row: 1, column: 2, role: 'term' as const };
    expect(matchesExecutionCell(h, 'E', 1, 2, 0)).toBe(true);
    expect(matchesExecutionCell(h, 'E', 1, 1, 0)).toBe(false);
    expect(matchesExecutionCell(h, 'A', 1, 2, 0)).toBe(false);
  });
});
