import { describe, expect, it } from 'vitest';
import { batchNormInference, conv2d, layerNorm, multiHeadAttention } from './neuralMath';
describe('computed operator references', () => {
  it('uses cross-correlation rather than flipping a convolution kernel', () => {
    expect(conv2d([[[[1, 2, 3], [4, 5, 6], [7, 8, 9]]]], [[[[1, 0], [0, -1]]]])).toEqual([[[[-4, -4], [-4, -4]]]]);
  });
  it('handles dilation, stride, padding and channel groups', () => {
    const image = [[Array.from({ length: 5 }, (_, r) => Array.from({ length: 5 }, (_, c) => r * 5 + c + 1))]];
    expect(conv2d(image, [[[[1, 1], [1, 1]]]], { dilation: [2, 2], stride: [2, 2] })).toEqual([[[[28, 36], [68, 76]]]]);
    expect(conv2d([[[[1, 2]], [[3, 4]]]], [[[[2]]], [[[-1]]]], { groups: 2 })).toEqual([[[[2, 4]], [[-3, -4]]]]);
    const padded = conv2d([[[[1, 2, 3], [4, 5, 6], [7, 8, 9]]]], [[[[1]]]], { padding: [1, 1], stride: [2, 2] });
    expect(padded).toEqual([[[[0, 0, 0], [0, 5, 0], [0, 0, 0]]]]);
  });
  it('reads running channel statistics for inference BatchNorm', () => {
    const result = batchNormInference([[[[1, 3]]]], [1], [4], [2], [0]);
    expect(result[0][0][0][0]).toBe(0); expect(result[0][0][0][1]).toBeCloseTo(2, 4);
  });
  it('normalizes each row independently using population variance and optional affine parameters', () => {
    const result = layerNorm([[1, 2, 3], [4, 4, 4]]);
    expect(result[0][0]).toBeCloseTo(-1.2247357); expect(result[0][1]).toBe(0); expect(result[0][2]).toBeCloseTo(1.2247357);
    expect(result[1]).toEqual([0, 0, 0]);
    expect(layerNorm([[4, 4, 4]], 1e-5, [2, 2, 2], [1, 2, 3])).toEqual([[1, 2, 3]]);
  });
  it('mixes independent heads and respects causal and fully masked rows', () => {
    const zero = [[0, 0, 0, 0], [0, 0, 0, 0]], values = [[1, 2, 3, 4], [5, 6, 7, 8]];
    const plain = multiHeadAttention(zero, zero, values, 2);
    expect(plain.output).toEqual([[3, 4, 5, 6], [3, 4, 5, 6]]);
    const causal = multiHeadAttention(zero, zero, values, 2, [[0, -Infinity], [0, 0]]);
    expect(causal.output).toEqual([[1, 2, 3, 4], [3, 4, 5, 6]]);
    expect(causal.weights[0][0]).toEqual([1, 0]);
    expect(multiHeadAttention([zero[0]], zero, values, 2, [[-Infinity, -Infinity]]).output).toEqual([[0, 0, 0, 0]]);
  });
  it('rejects invalid dimensions rather than generating a plausible reference value', () => {
    expect(() => multiHeadAttention([[1, 2]], [[1, 2]], [[1, 2]], 3)).toThrow('dimensions');
    expect(() => conv2d([[[[1]]]], [[[[1]]]], { groups: 2 })).toThrow('groups');
    expect(() => batchNormInference([[[[1]]]], [0], [-1], [1], [0])).toThrow('statistics');
  });
});
