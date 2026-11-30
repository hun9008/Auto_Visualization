import { beforeAll, expect, it } from 'vitest';
import { analyzeSource, buildStaticArchitecture } from '../../server/source';
import { buildModelFlow } from './modelFlow';
import { evaluateExampleOperator, exampleKey, runNeuralExample } from './neuralExample';
import { resnetFixture, transformerFixture } from './neuralFixtures';
import type { ModelProject, NeuralStep } from './types';
let projects: ModelProject[];
beforeAll(async () => { projects = await Promise.all([resnetFixture, transformerFixture].map(async code => {
  const source = { code, lineCount: code.split('\n').length, modelPath: '', repoUrl: '', rawUrl: '', ref: '', commitSha: '' }, staticAnalysis = await analyzeSource(source);
  return { id: '', createdAt: '', input: { repoUrl: '', modelPath: '' }, source, staticAnalysis, architecture: buildStaticArchitecture(source, staticAnalysis) };
})); });
it.each(['ResNet.resnet18/operators', 'ResNet.resnet34/operators', 'Transformer.forward/operators', 'Transformer.forward/pre-norm/operators'])('%s computes a connected reduced example, including repeats and cross attention', entry => {
  const project = projects[entry.startsWith('ResNet') ? 0 : 1], flow = buildModelFlow(project, entry)!;
  const run = runNeuralExample(flow.architecture.nodes), changed = runNeuralExample(flow.architecture.nodes, .5);
  expect(run.output.values.every(Number.isFinite)).toBe(true);
  expect(changed.output.values).not.toEqual(run.output.values);
  for (const operation of run.operations.values()) operation.step.inputNodeIds!.forEach((id, i) => expect(operation.inputs[i]).toBe(run.tensors.get(id)));
  if (entry.startsWith('Transformer')) {
    const key = flow.architecture.nodes.find(node => node.label === 'multihead_attn · K')!;
    const producer = run.operations.get(exampleKey(key.id))!;
    expect(producer.inputs[0].shape[0]).toBe(4);
    expect(run.output.shape).toEqual([3, 1, 4]);
    for (const node of flow.architecture.nodes.filter(node => node.neural?.operator === 'softmax')) {
      const value = run.tensors.get(node.id)!, columns = value.shape.at(-1)!;
      for (let i = 0; i < value.values.length; i += columns) expect(value.values.slice(i, i + columns).reduce((a, b) => a + b, 0)).toBeCloseTo(1);
    }
  }
});
it('uses nonflipped convolution, zero padding and source stride in the example', () => {
  const step = { operator: 'conv2d', label: 'conv', sourceLines: [1], expression: '', parameters: { kernelH: 2, kernelW: 2, strideH: 1, strideW: 1 }, axes: [], inputNames: [] } as NeuralStep;
  const input = { shape: [1, 1, 3, 3], values: [1,2,3,4,5,6,7,8,9] }, result = evaluateExampleOperator('flow:entry:1:conv', step, [input]);
  const w = result.weights!.values;
  expect(result.output.shape).toEqual([1,1,2,2]);
  expect(result.output.values[0]).toBeCloseTo(1*w[0]+2*w[1]+4*w[2]+5*w[3]);
});
it('holds the example weights fixed when comparing pre-norm and post-norm, while keeping separate block instances',()=>{
  const post=runNeuralExample(buildModelFlow(projects[1],'Transformer.forward/operators')!.architecture.nodes),pre=runNeuralExample(buildModelFlow(projects[1],'Transformer.forward/pre-norm/operators')!.architecture.nodes);
  const queries=(run:typeof post)=>[...run.operations.values()].filter(op=>op.step.label==='self_attn · Q');
  expect(queries(post)[0].weights).toEqual(queries(pre)[0].weights);
  expect(queries(post)[0].weights).not.toEqual(queries(post)[1].weights);
});
it('uses the erf GELU contract unless the source explicitly requests tanh approximation',()=>{
  const step={operator:'gelu',label:'gelu',sourceLines:[1],expression:'',parameters:{approximate:'none'},axes:[],inputNames:[]} as NeuralStep;
  const output=evaluateExampleOperator('flow:entry:1:gelu',step,[{shape:[1,3],values:[-1,0,1]}]).output.values;
  expect(output[0]).toBeCloseTo(-.158655254,6);expect(output[1]).toBe(0);expect(output[2]).toBeCloseTo(.841344746,6);
});
