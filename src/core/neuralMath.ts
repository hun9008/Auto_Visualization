import { matmul, stableRowSoftmax, transpose, validateMatrix, type NumericMatrix } from './operations';
import type { NeuralStep } from './types';

export type Tensor4D = number[][][][];
export interface ConvOptions { stride?: [number, number]; padding?: [number, number]; dilation?: [number, number]; groups?: number; bias?: number[] }
function shape4(value: Tensor4D): number[] {
  const shape = [value.length, value[0]?.length || 0, value[0]?.[0]?.length || 0, value[0]?.[0]?.[0]?.length || 0];
  if (shape.some(n => !n) || value.some(batch => batch.length !== shape[1] || batch.some(channel => channel.length !== shape[2] || channel.some(row => row.length !== shape[3] || row.some(x => !Number.isFinite(x)))))) throw new Error('Expected a nonempty rectangular finite NCHW tensor.');
  return shape;
}
/** PyTorch Conv2d cross-correlation, including groups, dilation, zero padding and bias. */
export function conv2d(input: Tensor4D, weight: Tensor4D, options: ConvOptions = {}): Tensor4D {
  const [batch, channels, height, width] = shape4(input), [outputs, kernelChannels, kh, kw] = shape4(weight);
  const [sh, sw] = options.stride || [1, 1], [ph, pw] = options.padding || [0, 0], [dh, dw] = options.dilation || [1, 1], groups = options.groups || 1;
  if (![sh, sw, dh, dw, groups].every(n => Number.isInteger(n) && n > 0) || ![ph, pw].every(n => Number.isInteger(n) && n >= 0) || channels % groups || outputs % groups || kernelChannels !== channels / groups) throw new Error('Invalid convolution groups, shape or spatial parameters.');
  if (options.bias && (options.bias.length !== outputs || options.bias.some(x => !Number.isFinite(x)))) throw new Error('Bias must contain one finite value per output channel.');
  const oh = Math.floor((height + 2 * ph - dh * (kh - 1) - 1) / sh + 1), ow = Math.floor((width + 2 * pw - dw * (kw - 1) - 1) / sw + 1);
  if (oh < 1 || ow < 1) throw new Error('The kernel does not fit this padded input.');
  return Array.from({ length: batch }, (_, n) => Array.from({ length: outputs }, (_, o) => Array.from({ length: oh }, (_, h) => Array.from({ length: ow }, (_, w) => {
    let sum = options.bias?.[o] || 0;
    const startChannel = Math.floor(o / (outputs / groups)) * kernelChannels;
    for (let c = 0; c < kernelChannels; c++) for (let u = 0; u < kh; u++) for (let v = 0; v < kw; v++) {
      const y = h * sh + u * dh - ph, x = w * sw + v * dw - pw;
      if (y >= 0 && y < height && x >= 0 && x < width) sum += input[n][startChannel + c][y][x] * weight[o][c][u][v];
    }
    return sum;
  }))));
}
export function layerNorm(input: NumericMatrix, eps = 1e-5, gamma?: number[], beta?: number[]): NumericMatrix {
  validateMatrix(input);
  if (!(eps > 0) || gamma && gamma.length !== input[0].length || beta && beta.length !== input[0].length) throw new Error('Invalid LayerNorm parameters.');
  return input.map(row => {
    const mean = row.reduce((sum, x) => sum + x, 0) / row.length;
    const variance = row.reduce((sum, x) => sum + (x - mean) ** 2, 0) / row.length;
    return row.map((x, d) => (x - mean) / Math.sqrt(variance + eps) * (gamma?.[d] ?? 1) + (beta?.[d] ?? 0));
  });
}
export function batchNormInference(input: Tensor4D, mean: number[], variance: number[], gamma: number[], beta: number[], eps = 1e-5): Tensor4D {
  const [, channels] = shape4(input);
  if (![mean, variance, gamma, beta].every(v => v.length === channels && v.every(Number.isFinite)) || variance.some(x => x < 0) || !(eps > 0)) throw new Error('Invalid BatchNorm running statistics or affine parameters.');
  return input.map(batch => batch.map((channel, c) => channel.map(row => row.map(x => (x - mean[c]) / Math.sqrt(variance[c] + eps) * gamma[c] + beta[c]))));
}
/** Independent attention heads over already-projected token vectors, with additive masks. */
export function multiHeadAttention(q: NumericMatrix, k: NumericMatrix, v: NumericMatrix, heads: number, mask?: NumericMatrix) {
  [q, k, v].forEach(matrix => validateMatrix(matrix));
  const width = q[0].length;
  if (!Number.isInteger(heads) || heads < 1 || width % heads || k[0].length !== width || v[0].length !== width || k.length !== v.length || mask && (mask.length !== q.length || mask.some(row => row.length !== k.length || row.some(x => Number.isNaN(x) || x === Infinity)))) throw new Error('Incompatible attention dimensions or mask.');
  const headWidth = width / heads;
  const weights: NumericMatrix[] = [];
  const outputs = Array.from({ length: heads }, (_, head) => {
    const slice = (matrix: NumericMatrix) => matrix.map(row => row.slice(head * headWidth, (head + 1) * headWidth));
    const logits = matmul(slice(q), transpose(slice(k))).map((row, i) => row.map((x, j) => x / Math.sqrt(headWidth) + (mask?.[i][j] || 0)));
    // A fully masked row has no contributing values, rather than a NaN softmax.
    const probabilities = logits.map(row => row.every(x => x === -Infinity) ? row.map(() => 0) : stableRowSoftmax([row.map(x => x === -Infinity ? -Number.MAX_VALUE : x)])[0]);
    weights.push(probabilities); return matmul(probabilities, slice(v));
  });
  return { weights, output: q.map((_, row) => outputs.flatMap(head => head[row])) };
}
const number = (x: number) => Number(x.toFixed(4));
const describe = (matrix: NumericMatrix) => JSON.stringify(matrix.map(row => row.map(number)));
const examples = new Map<string, string>();
/** These computed toy examples are explicitly separate from imported model activations. */
export function neuralReference(step: NeuralStep): string | undefined {
  const key = `${step.operator}:${JSON.stringify(step.parameters)}`;
  if (examples.has(key)) return examples.get(key);
  let example: string | undefined;
  if (step.operator === 'conv2d') {
    const p = step.parameters, kh = Number(p.kernelH), kw = Number(p.kernelW);
    const image = [[Array.from({ length: 5 }, (_, r) => Array.from({ length: 5 }, (_, c) => (r * 5 + c + 1) / 25))]];
    const weight = [[Array.from({ length: kh }, () => Array(kw).fill(1 / (kh * kw)))]];
    const output = conv2d(image, weight, { stride: [Number(p.strideH), Number(p.strideW)], padding: [Number(p.paddingH), Number(p.paddingW)], dilation: [Number(p.dilationH), Number(p.dilationW)] });
    example = `Toy 5×5 image, one channel, ${kh}×${kw} uniform kernel: Y[0,0,0,0] = ${number(output[0][0][0][0])}`;
  } else if (step.operator === 'layernorm') example = `Toy row [1,2,3,4], γ=1, β=0: ${describe(layerNorm([[1, 2, 3, 4]], Number(step.parameters.eps)))}`;
  else if (step.operator === 'batchnorm') example = `Toy x=[1,3], running μ=1, σ²=4, γ=2, β=0: ${describe(batchNormInference([[[[1, 3]]]], [1], [4], [2], [0], Number(step.parameters.eps))[0][0])}`;
  else if (step.operator === 'attention' || step.operator === 'softmax') {
    const result = multiHeadAttention([[1, 0, 0, 1], [0, 1, 1, 0]], [[1, 0, 0, 1], [0, 1, 1, 0]], [[1, 2, 3, 4], [5, 6, 7, 8]], 2, step.parameters.causal ? [[0, -Infinity], [0, 0]] : undefined);
    example = `Toy 2-token, 2-head attention output: ${describe(result.output)}`;
  }
  if (example) examples.set(key, example); return example;
}
