import { describe, expect, it } from 'vitest';
import { analyzeSource, buildStaticArchitecture } from '../../server/source';
import { auditModelFlow, buildModelFlow, modelFlowEntries } from './modelFlow';
import { describeTensors } from './tensors';
import { buildExecutionPlan } from './execution';
import type { ModelProject } from './types';

async function project(code: string): Promise<ModelProject> {
  const source = { code, lineCount: code.split('\n').length, repoUrl: '', modelPath: 'model.py', ref: '', commitSha: '', rawUrl: '' };
  const staticAnalysis = await analyzeSource(source);
  return { id: 'flow', createdAt: '', input: { repoUrl: '', modelPath: 'model.py' }, source, staticAnalysis, architecture: buildStaticArchitecture(source, staticAnalysis) };
}
function expectOneConnectedOutput(flow: NonNullable<ReturnType<typeof buildModelFlow>>) {
  expect(flow.audit.disconnected).toEqual([]); expect(flow.audit.cycles).toBe(false);
  expect(flow.architecture.nodes.filter(node => node.kind === 'output')).toHaveLength(1);
  expect(flow.architecture.nodes.filter(node => !flow.architecture.edges.some(edge => edge.source === node.id)).map(node => node.id)).toEqual([flow.audit.outputId]);
  expect(flow.architecture.nodes.filter(node => !flow.architecture.edges.some(edge => edge.target === node.id)).map(node => node.id)).toEqual([flow.audit.inputId]);
}
describe('end-to-end model call and return dataflow', () => {
  it('routes both helper returns into their callers and keeps only prediction as the final output', async () => {
    const p = await project(`class LightGCN:
    def get_ego_embeddings(self):
        ego = self.embedding.weight
        return ego
    def forward(self):
        h = self.get_ego_embeddings()
        return h, h
    def full_sort_predict(self, users):
        u, i = self.forward()
        scores = torch.matmul(u[users], i.T)
        return scores
    def calculate_loss(self, users):
        loss = self.forward()
        return loss
    def get_embedding(self):
        unused = self.unused.weight
        return unused
`);
    const flow = buildModelFlow(p)!; expectOneConnectedOutput(flow);
    expect(flow.entry).toBe('LightGCN.full_sort_predict');
    expect(flow.returns.map(usage => [usage.method, usage.caller, usage.line])).toEqual([
      ['LightGCN.get_ego_embeddings', 'LightGCN.forward', 6], ['LightGCN.forward', 'LightGCN.full_sort_predict', 9],
    ]);
    expect(flow.architecture.nodes.some(node => node.stream?.endsWith('calculate_loss') || node.stream?.endsWith('.get_embedding'))).toBe(false);
    expect(flow.architecture.nodes.filter(node => node.flowRole === 'return').every(node => !!node.returnTo && flow.architecture.edges.some(edge => edge.source === node.id && edge.kind === 'return'))).toBe(true);
    const visual = { ...p, architecture: flow.architecture }, tensors = describeTensors(visual);
    expect(tensors.find(tensor => tensor.nodeId === flow.audit.inputId)?.notation).toBe('input group');
    expect(buildExecutionPlan(visual, flow.architecture.nodes, flow.architecture.edges, tensors).frames.filter(frame => frame.title === 'Enter source embedding helper')).toHaveLength(0);
  });
  it('instantiates repeated calls independently and binds positional and keyword arguments to the correct instance', async () => {
    const p = await project(`class Model:
    def encode(self, x):
        y = F.relu(x)
        return y
    def forward(self, left, right):
        a = self.encode(left)
        b = self.encode(x=right)
        return a + b
`);
    const flow = buildModelFlow(p)!; expectOneConnectedOutput(flow);
    const args = flow.architecture.nodes.filter(node => node.flowRole === 'argument');
    expect(args).toHaveLength(2);
    const parents = args.map(arg => flow.architecture.edges.filter(edge => edge.target === arg.id && edge.kind === 'argument').map(edge => flow.architecture.nodes.find(node => node.id === edge.source)?.label));
    expect(parents).toEqual([['left'], ['right']]);
    expect(new Set(flow.architecture.nodes.filter(node => node.flowRole === 'return').map(node => node.id)).size).toBe(2);
  });
  it('connects cached self.result through its write rather than inventing a forward call or consuming its unused return', async () => {
    const p = await project(`class MMGCN:
    def forward(self, features):
        h = F.relu(features)
        self.result = h
        return h
    def full_sort_predict(self, users):
        selected = self.result[users]
        return selected
`);
    const flow = buildModelFlow(p)!; expectOneConnectedOutput(flow);
    expect(flow.returns).toEqual([]);
    expect(flow.cachedStates).toEqual([{ name: 'self.result', producer: 'MMGCN.forward', consumer: 'MMGCN.full_sort_predict' }]);
    expect(flow.architecture.edges.some(edge => edge.kind === 'state' && edge.label?.startsWith('cached self.result'))).toBe(true);
    expect(flow.architecture.nodes.some(node => node.sourceOperationId === 'MMGCN.forward:4')).toBe(false);
  });
  it('feeds the result of a nested local call into the outer call argument', async () => {
    const p = await project(`class Model:
    def encode(self, x):
        return F.relu(x)
    def decode(self, h):
        return h + 1
    def forward(self, x):
        y = self.decode(self.encode(x))
        return y
`);
    const flow = buildModelFlow(p)!; expectOneConnectedOutput(flow);
    const encoded = flow.architecture.nodes.find(node => node.flowRole === 'return' && node.stream === 'Model.encode')!;
    const decodeArg = flow.architecture.nodes.find(node => node.flowRole === 'argument' && node.stream === 'Model.decode')!;
    expect(flow.architecture.edges).toContainEqual(expect.objectContaining({ source: encoded.id, target: decodeArg.id, kind: 'argument' }));
    expect(flow.architecture.edges.filter(edge => edge.source === encoded.id)).toHaveLength(1);
  });
  it('preserves conditional return alternatives within one logical output boundary', async () => {
    const p = await project(`class Model:
    def forward(self, x):
        if self.enabled:
            return x
        else:
            return -x
    def full_sort_predict(self, x):
        y = self.forward(x)
        return y
`);
    const flow = buildModelFlow(p)!; expectOneConnectedOutput(flow);
    expect(flow.returns[0].values).toEqual(['x', '-x']);
    expect(flow.architecture.nodes.filter(node => node.flowRole === 'return')).toHaveLength(2);
    expectOneConnectedOutput(buildModelFlow(p, 'Model.forward')!);
  });
  it('resolves typed local modules and keeps conditional call instances compact and distinct', async () => {
    const p = await project(`class MMGCN:
    def __init__(self):
        self.visual = Encoder()
        self.text = Encoder()
    def forward(self, x):
        if self.has_visual:
            x = self.visual(x)
        if self.has_text:
            x = self.text(x)
        return x
class Encoder:
    def forward(self, features):
        h = F.relu(features)
        return h
`);
    const flow = buildModelFlow(p)!; expectOneConnectedOutput(flow);
    const results = flow.architecture.nodes.filter(node => node.collapsed);
    expect(results).toHaveLength(2);
    expect(new Set(results.map(node => node.callPath)).size).toBe(2);
    expect(results.every(node => node.stream === 'Encoder.forward' && node.returnTo?.startsWith('MMGCN.forward'))).toBe(true);
    expect(flow.returns.every(usage => usage.conditional)).toBe(true);
  });
  it('keeps complete called methods even when the source overview had to summarize them', async () => {
    const body = Array.from({ length: 35 }, (_, i) => `        x = x + ${i}`).join('\n');
    const p = await project(`class Model:\n    def get_embedding(self, x):\n${body}\n        return x\n    def forward(self, x):\n        y = self.get_embedding(x)\n        return y\n`);
    expect(p.architecture.nodes.some(node => node.id.endsWith(':summary'))).toBe(true);
    const flow = buildModelFlow(p)!; expectOneConnectedOutput(flow);
    expect(flow.architecture.nodes.filter(node => node.stream === 'Model.get_embedding').length).toBeGreaterThan(35);
    expect(modelFlowEntries(p)).toEqual(['Model.forward']);
  });
  it('detects orphan nodes and cycles instead of calling any arbitrary graph connected', async () => {
    const flow = buildModelFlow(await project('class Model:\n    def forward(self, x):\n        return x\n'))!;
    const orphan = { ...flow.architecture.nodes[0], id: 'orphan' };
    expect(auditModelFlow([...flow.architecture.nodes, orphan], flow.architecture.edges, flow.audit.inputId, flow.audit.outputId).disconnected).toEqual(['orphan']);
    expect(auditModelFlow(flow.architecture.nodes, [...flow.architecture.edges, { source: flow.audit.outputId, target: flow.audit.inputId }], flow.audit.inputId, flow.audit.outputId).cycles).toBe(true);
  });
});
