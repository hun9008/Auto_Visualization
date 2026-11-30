import type { ArchitectureNode, NeuralStep } from './types';

export interface ExampleTensor { shape: number[]; values: number[] }
export interface ExampleOperation { id: string; step: NeuralStep; inputs: ExampleTensor[]; output: ExampleTensor; weights?: ExampleTensor; bias?: number[]; repetitions?: number }
export interface NeuralExample { tensors: Map<string, ExampleTensor>; operations: Map<string, ExampleOperation>; output: ExampleTensor }
const size = (shape: number[]) => shape.reduce((a, b) => a * b, 1);
const tensor = (shape: number[], values: number[]): ExampleTensor => {
  if (shape.some(n => !Number.isInteger(n) || n < 1) || size(shape) !== values.length || values.some(v => !Number.isFinite(v))) throw new Error('The reduced example has incompatible tensor dimensions.');
  return { shape, values };
};
const make = (shape: number[], value: (i: number) => number) => tensor(shape, Array.from({ length: size(shape) }, (_, i) => value(i)));
const p = (s: NeuralStep, name: string, fallback = 1) => typeof s.parameters[name] === 'number' ? Number(s.parameters[name]) : fallback;
export const exampleKey = (id: string) => id.split(':').slice(2).join(':');
const hash = (text: string) => [...text].reduce((n, c) => (Math.imul(n, 31) + c.charCodeAt(0)) | 0, 7);
const coefficient = (seed: number, i: number) => Math.sin(seed * .001 + i * 1.73) * .35;
const erf = (x: number) => { const a=Math.abs(x), t=1/(1+.3275911*a); return Math.sign(x)*(1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*Math.exp(-a*a)); };
const width = (sourceSize: number | null | undefined, input: number) => sourceSize === null || sourceSize === undefined ? input : sourceSize > 512 && sourceSize !== 1000 ? 8 : sourceSize === 1000 ? 3 : sourceSize <= 8 ? sourceSize : 4;

/** One connected, reduced-width inference example. Every consumer reads its actual
 * producer's example value; none of these numbers are checkpoint activations. */
export function runNeuralExample(nodes: ArchitectureNode[], inputDelta = 0): NeuralExample {
  const tensors = new Map<string, ExampleTensor>(), operations = new Map<string, ExampleOperation>();
  const groups = new Map<string, ArchitectureNode[]>();
  let output = tensor([1], [0]);
  for (const node of nodes) {
    if (node.flowRole === 'entry') continue;
    if (node.kind === 'input') {
      const image = node.tensorAxes?.length === 4;
      const shape = image ? [1, 1, 7, 7] : [node.label.startsWith('Source') ? 4 : 3, 1, 4];
      tensors.set(node.id, make(shape, i => (image ? ((i * 3) % 11) / 10 : Math.sin(i * .8)) + (image || i === 0 ? inputDelta : 0)));
      continue;
    }
    const step = node.neural;
    if (!step) continue;
    const ids = step.inputNodeIds || [], inputs = ids.map(id => tensors.get(id));
    if (inputs.some(value => !value)) throw new Error(`An example input for ${node.label} is unavailable.`);
    let operation: ExampleOperation;
    if (step.operator === 'repeat') {
      const members = groups.get(node.groupId || '') || [];
      const sourceInput = members[0]?.neural?.inputNodeIds?.[0];
      const extra = step.label.startsWith('Repeat layers') ? p(step, 'count') - 1 : p(step, 'count');
      if (!sourceInput || !members.length || extra < 0 || extra > 160) throw new Error('This repeated block cannot be evaluated in the reduced example.');
      let current = inputs[0]!;
      for (let repeat = 0; repeat < extra; repeat++) {
        const local = new Map(tensors); local.set(sourceInput, current);
        for (const member of members) {
          const child = member.neural!;
          const values = child.inputNodeIds!.map(id => local.get(id)!);
          const result = evaluateExampleOperator(member.id, child, values, repeat + 1, exampleKey(member.groupId || member.id));
          local.set(member.id, result.output); current = result.output;
        }
      }
      operation = { id: node.id, step, inputs: inputs as ExampleTensor[], output: current, repetitions: extra };
    } else {
      operation = evaluateExampleOperator(node.id, step, inputs as ExampleTensor[], 0, exampleKey(node.groupId || node.id));
      if (node.groupId) groups.set(node.groupId, [...(groups.get(node.groupId) || []), node]);
    }
    tensors.set(node.id, operation.output); operations.set(exampleKey(node.id), operation); output = operation.output;
  }
  return { tensors, operations, output };
}

export function evaluateExampleOperator(id: string, step: NeuralStep, inputs: ExampleTensor[], repeat = 0, parameterInstance = exampleKey(id)): ExampleOperation {
  const x = inputs[0]; if (!x) throw new Error(`Missing input for ${step.label}.`);
  const seed = hash(`${step.sourceLines}:${step.label}:${parameterInstance}:${repeat}`), op = step.operator;
  let output = x, weights: ExampleTensor | undefined, bias: number[] | undefined;
  if (op === 'conv2d') {
    const [, , h, w] = x.shape, kh = p(step, 'kernelH'), kw = p(step, 'kernelW'), sh = p(step, 'strideH'), sw = p(step, 'strideW'), ph = p(step, 'paddingH', 0), pw = p(step, 'paddingW', 0), dh = p(step, 'dilationH'), dw = p(step, 'dilationW');
    if (x.shape.length !== 4 || kh > 11 || kw > 11) throw new Error('The convolution example supports a single image plane and kernels up to 11 × 11.');
    weights = make([kh, kw], i => (i === Math.floor(kh / 2) * kw + Math.floor(kw / 2) ? .55 : .05 / (kh * kw)) + Math.abs(coefficient(seed, i)) * .02);
    const oh = Math.floor((h + 2 * ph - dh * (kh - 1) - 1) / sh + 1), ow = Math.floor((w + 2 * pw - dw * (kw - 1) - 1) / sw + 1);
    bias = [step.parameters.bias ? .05 : 0];
    output = make([1, 1, oh, ow], i => {
      const r = Math.floor(i / ow), c = i % ow; let sum = bias![0];
      for (let u = 0; u < kh; u++) for (let v = 0; v < kw; v++) {
        const y = r * sh + u * dh - ph, z = c * sw + v * dw - pw;
        if (y >= 0 && y < h && z >= 0 && z < w) sum += x.values[y * w + z] * weights!.values[u * kw + v];
      }
      return sum;
    });
  } else if (op === 'maxpool' || op === 'avgpool') {
    const h = x.shape.at(-2)!, w = x.shape.at(-1)!, adaptive = step.parameters.adaptive;
    const kh = p(step, 'kernelH'), kw = p(step, 'kernelW'), sh = p(step, 'strideH'), sw = p(step, 'strideW'), ph = p(step, 'paddingH', 0), pw = p(step, 'paddingW', 0);
    const oh = adaptive ? kh : Math.floor((h + 2 * ph - kh) / sh + 1), ow = adaptive ? kw : Math.floor((w + 2 * pw - kw) / sw + 1);
    output = make([1, 1, oh, ow], i => {
      const r = Math.floor(i / ow), c = i % ow, values: number[] = [];
      const r0 = adaptive ? Math.floor(r * h / oh) : r * sh - ph, r1 = adaptive ? Math.ceil((r + 1) * h / oh) : r0 + kh;
      const c0 = adaptive ? Math.floor(c * w / ow) : c * sw - pw, c1 = adaptive ? Math.ceil((c + 1) * w / ow) : c0 + kw;
      for (let y = r0; y < r1; y++) for (let z = c0; z < c1; z++) if (y >= 0 && y < h && z >= 0 && z < w) values.push(x.values[y * w + z]);
      return op === 'maxpool' ? Math.max(...values) : values.reduce((sum, v) => sum + v, 0) / values.length;
    });
  } else if (op === 'linear') {
    const inWidth = x.shape.at(-1)!, outWidth = width(step.axes.at(-1)?.size, inWidth);
    weights = make([outWidth, inWidth], i => coefficient(seed, i));
    bias = Array.from({ length: outWidth }, (_, i) => step.parameters.bias ? coefficient(seed + 9, i) * .1 : 0);
    output = make([...x.shape.slice(0, -1), outWidth], i => {
      const row = Math.floor(i / outWidth), column = i % outWidth;
      return bias![column] + Array.from({ length: inWidth }, (_, k) => x.values[row * inWidth + k] * weights!.values[column * inWidth + k]).reduce((a, b) => a + b, 0);
    });
  } else if (op === 'layernorm') {
    const d = x.shape.at(-1)!;
    output = make(x.shape, i => {
      const row = x.values.slice(Math.floor(i / d) * d, (Math.floor(i / d) + 1) * d), mean = row.reduce((a, b) => a + b, 0) / d;
      const variance = row.reduce((sum, v) => sum + (v - mean) ** 2, 0) / d;
      return (x.values[i] - mean) / Math.sqrt(variance + p(step, 'eps', 1e-5));
    });
  } else if (op === 'batchnorm') output = make(x.shape, i => x.values[i] / Math.sqrt(.8 + p(step, 'eps', 1e-5)));
  else if (op === 'relu' || op === 'gelu') output = make(x.shape, i => op === 'relu' ? Math.max(0, x.values[i]) : .5 * x.values[i] * (1 + (step.parameters.approximate==='tanh'?Math.tanh(Math.sqrt(2 / Math.PI) * (x.values[i] + .044715 * x.values[i] ** 3)):erf(x.values[i]/Math.sqrt(2)))));
  else if (op === 'add') {
    if (!inputs[1] || inputs[1].values.length !== x.values.length || inputs[1].shape.join() !== x.shape.join()) throw new Error('Residual example branches must have matching shapes.');
    output = make(x.shape, i => x.values[i] + inputs[1].values[i]);
  } else if (op === 'flatten') output = tensor([1, x.values.length], [...x.values]);
  else if (op === 'reshape') {
    const heads = 2;
    if (step.parameters.concatenate) {
      const [, , length, d] = x.shape;
      output = make(step.parameters.batchFirst ? [1, length, heads * d] : [length, 1, heads * d], i => {
        const row = Math.floor(i / (heads * d)), feature = i % (heads * d), head = Math.floor(feature / d);
        return x.values[(head * length + row) * d + feature % d];
      });
    } else {
      const length = x.shape[step.parameters.batchFirst ? 1 : 0], d = x.shape.at(-1)! / heads;
      output = make([1, heads, length, d], i => {
        const head = Math.floor(i / (length * d)), row = Math.floor(i / d) % length, feature = i % d;
        return x.values[row * heads * d + head * d + feature];
      });
    }
  } else if (op === 'matmul') {
    const y = inputs[1]; if (!y) throw new Error('Attention example requires two operands.');
    const [, heads, length, inner] = x.shape, score = step.parameters.attentionStage === 'scores', columns = score ? y.shape[2] : y.shape[3];
    output = make([1, heads, length, columns], i => {
      const column = i % columns, row = Math.floor(i / columns) % length, head = Math.floor(i / (columns * length)); let sum = 0;
      for (let k = 0; k < inner; k++) sum += x.values[(head * length + row) * inner + k] * (score ? y.values[(head * columns + column) * inner + k] : y.values[(head * inner + k) * columns + column]);
      return score ? sum / Math.sqrt(inner) : sum;
    });
  } else if (op === 'softmax') {
    const columns = x.shape.at(-1)!;
    output = make(x.shape, i => {
      const row = x.values.slice(Math.floor(i / columns) * columns, (Math.floor(i / columns) + 1) * columns), max = Math.max(...row), sum = row.reduce((s, v) => s + Math.exp(v - max), 0);
      return Math.exp(x.values[i] - max) / sum;
    });
  } else if (op === 'attention') {
    // The source-default example has no masks. Masked configurations require
    // explicit masks rather than choosing one on behalf of the source program.
    if (step.parameters.causal || step.parameters.hasMask) throw new Error('Provide explicit masks before computing this source configuration.');
  } else if (op !== 'dropout') throw new Error(`No connected example is available for ${op}.`);
  return { id, step, inputs, output, weights, bias };
}

/** A visible image plane, attention head, or sequence × feature slice. */
export function exampleMatrix(value: ExampleTensor, head = 0): number[][] {
  const columns = value.shape.at(-1)!, rows = value.shape.length === 3 ? value.shape[0] : value.shape.at(-2) || 1;
  const start = value.shape.length === 4 ? Math.min(head, value.shape[1] - 1) * rows * columns : 0;
  return Array.from({ length: rows }, (_, row) => value.values.slice(start + row * columns, start + (row + 1) * columns));
}
