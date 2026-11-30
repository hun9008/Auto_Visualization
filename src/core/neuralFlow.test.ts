import { beforeAll, describe, expect, it } from 'vitest';
import { analyzeSource, buildStaticArchitecture } from '../../server/source';
import { buildModelFlow, modelFlowEntries } from './modelFlow';
import { describeTensors } from './tensors';
import { buildExecutionPlan } from './execution';
import { resnetFixture, transformerFixture } from './neuralFixtures';
import type { ModelProject } from './types';
let resnet: ModelProject, transformer: ModelProject;
async function project(code: string): Promise<ModelProject> {
  const source = { code, lineCount: code.split('\n').length, repoUrl: '', modelPath: 'model.py', rawUrl: '', ref: '', commitSha: '' };
  const staticAnalysis = await analyzeSource(source);
  return { id: 'source-model', source, staticAnalysis, architecture: buildStaticArchitecture(source, staticAnalysis), createdAt: '', input: { repoUrl: '', modelPath: 'model.py' } };
}
beforeAll(async () => { [resnet, transformer] = await Promise.all([project(resnetFixture), project(transformerFixture)]); });
describe('source-derived neural model programs', () => {
  it('selects the ResNet model instead of the first BasicBlock class and resolves its private forward helper', () => {
    expect(resnet.architecture.title).toBe('ResNet');
    expect(modelFlowEntries(resnet)[0]).toBe('ResNet.resnet18');
    const flow = buildModelFlow(resnet)!;
    expect(flow.audit.disconnected).toEqual([]); expect(flow.audit.cycles).toBe(false);
    expect(flow.architecture.nodes.filter(n => n.kind === 'output')).toHaveLength(1);
    expect(flow.architecture.nodes.find(n => n.id === flow.audit.outputId)?.tensorAxes?.at(-1)?.size).toBe(10);
    expect(flow.architecture.nodes.filter(n => n.programSteps)).toHaveLength(4);
  });
  it('preserves projection shortcuts and residual branch dependencies in the operator view', () => {
    const flow = buildModelFlow(resnet, 'ResNet.resnet18/operators')!;
    const adds = flow.architecture.nodes.filter(n => n.neural?.operator === 'add');
    expect(adds).toHaveLength(4);
    for (const add of adds) {
      const inputs = flow.architecture.edges.filter(e => e.target === add.id).map(e => flow.architecture.nodes.find(n => n.id === e.source)!);
      expect(inputs).toHaveLength(2);
      expect(inputs[0].tensorAxes?.[1].size).toBe(inputs[1].tensorAxes?.[1].size);
    }
    expect(flow.architecture.nodes.some(n => n.neural?.operator === 'conv2d' && n.neural.parameters.kernelH === 1)).toBe(true);
    expect(flow.architecture.nodes.some(n => n.neural?.operator === 'flatten')).toBe(true);
    expect(flow.architecture.nodes.some(n => n.neural?.operator === 'softmax')).toBe(false);
  });
  it('derives repeat counts from the chosen factory without sharing one layer activation across repetitions', () => {
    const flow = buildModelFlow(resnet, 'ResNet.resnet34')!;
    expect(flow.configuration?.label).toContain('[3, 4]');
    const repetitions = flow.architecture.nodes.flatMap(n => n.programSteps || []).filter(step => step.operator === 'repeat');
    expect(repetitions.map(step => step.parameters.count)).toEqual([1, 2]);
    expect(repetitions.every(step => step.parameters.independentWeights)).toBe(true);
  });
  it('expands three separate attention calls, binds cross-attention memory and preserves the target layout', () => {
    const flow = buildModelFlow(transformer, 'Transformer.forward/operators')!;
    expect(flow.audit.disconnected).toEqual([]); expect(flow.audit.cycles).toBe(false);
    expect(flow.architecture.nodes.filter(n => n.neural?.operator === 'softmax')).toHaveLength(3);
    const crossKeys = flow.architecture.nodes.find(n => n.neural?.label === 'multihead_attn · K')!;
    const crossQuery = flow.architecture.nodes.find(n => n.neural?.label === 'multihead_attn · Q')!;
    expect(flow.architecture.edges.find(e => e.target === crossKeys.id)?.source).not.toBe(flow.architecture.edges.find(e => e.target === crossQuery.id)?.source);
    expect(flow.architecture.nodes.find(n => n.id === flow.audit.outputId)?.tensorAxes).toEqual([{ label: 'T', size: null }, { label: 'N', size: null }, { label: 'D', size: 4 }]);
    expect(flow.configuration?.label).toContain('encoder=3 / decoder=3');
  });
  it('changes actual operator order for pre-norm rather than only changing the label', () => {
    const post = buildModelFlow(transformer)!, pre = buildModelFlow(transformer, 'Transformer.forward/pre-norm')!;
    const postEncoder = post.architecture.nodes.find(n => n.programSteps?.some(s => s.operator === 'softmax'))!;
    const preEncoder = pre.architecture.nodes.find(n => n.programSteps?.some(s => s.operator === 'softmax'))!;
    expect(postEncoder.programSteps?.[0].operator).toBe('linear');
    expect(preEncoder.programSteps?.[0].operator).toBe('layernorm');
    expect(postEncoder.programSteps?.filter(s => s.operator === 'add')).toHaveLength(2);
    expect(preEncoder.programSteps?.filter(s => s.operator === 'add')).toHaveLength(2);
  });
  it('keeps external memory and shortcut operands connected during collapsed block replay', () => {
    const flow = buildModelFlow(transformer)!, visual = { ...transformer, architecture: flow.architecture };
    const decoder = flow.architecture.nodes.find(node => node.programSteps?.some(step => step.label === 'multihead_attn · K'))!;
    const encoderNorm = flow.architecture.nodes.find(node => node.stream === 'TransformerEncoder.forward' && node.neural?.operator === 'layernorm')!;
    const plan = buildExecutionPlan(visual, flow.architecture.nodes, flow.architecture.edges, describeTensors(visual));
    const keys = plan.frames.find(frame => frame.nodeId === decoder.id && frame.title === 'multihead_attn · K · projection term i=0')!;
    expect(keys.transfers.map(transfer => transfer.from.nodeId)).toEqual([encoderNorm.id]);
    const selfQuery = decoder.programSteps!.find(step => step.label === 'self_attn · Q')!;
    expect(selfQuery.inputNodeIds).not.toContain(encoderNorm.id);
    const resnetFlow = buildModelFlow(resnet)!, block = resnetFlow.architecture.nodes.find(node => node.programSteps)!;
    const residual = block.programSteps!.find(step => step.operator === 'add')!;
    expect(residual.inputNodeIds).toContain(block.id);
    expect(residual.inputNodeIds?.some(id => id !== block.id)).toBe(true);
  });
  it.each(['ResNet.resnet18', 'ResNet.resnet18/operators', 'Transformer.forward', 'Transformer.forward/operators'])('replays %s in source call order even when graph layout reorders independent branches', entry => {
    const p = entry.startsWith('ResNet') ? resnet : transformer, flow = buildModelFlow(p, entry)!, visual = { ...p, architecture: flow.architecture };
    const plan = buildExecutionPlan(visual, [...flow.architecture.nodes].reverse(), flow.architecture.edges, describeTensors(visual));
    const replayed = [...plan.starts].sort((a, b) => a[1] - b[1]).map(([id]) => id);
    expect(replayed).toEqual(flow.architecture.nodes.map(node => node.id));
    const visible = new Set(replayed);
    expect(plan.frames.every(frame => frame.transfers.every(transfer => visible.has(transfer.from.nodeId) && visible.has(transfer.to.nodeId)))).toBe(true);
    if (entry === 'Transformer.forward/operators') {
      const lastEncoder = flow.architecture.nodes.find(node => node.stream === 'TransformerEncoder.forward' && node.neural?.operator === 'layernorm')!;
      const firstDecoder = flow.architecture.nodes.find(node => node.stream === 'TransformerDecoderLayer._sa_block')!;
      expect(plan.starts.get(lastEncoder.id)).toBeLessThan(plan.starts.get(firstDecoder.id)!);
    }
  });
  it.each(['resnet', 'transformer'])('replays %s operators without unknown-operation boundaries, with exact source lines and computed reference examples', model => {
    const p = model === 'resnet' ? resnet : transformer, flow = buildModelFlow(p)!, visual = { ...p, architecture: flow.architecture };
    const plan = buildExecutionPlan(visual, flow.architecture.nodes, flow.architecture.edges, describeTensors(visual));
    expect(plan.frames.length).toBeGreaterThan(70);
    expect(plan.frames.filter(f => f.phase === 'boundary')).toHaveLength(0);
    expect(plan.frames.some(f => f.phase === 'multiply' && f.transfers.length)).toBe(true);
    expect(plan.frames.some(f => f.referenceExample)).toBe(true);
    expect(plan.frames.every(f => f.sourceLines.every(line => line >= 1 && line <= p.source.lineCount))).toBe(true);
    expect(plan.frames.at(-2)?.title).toBe('Publish model output');
    expect(plan.frames.at(-1)?.phase).toBe('complete');
  });
});
