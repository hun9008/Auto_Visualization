import { describe, expect, it } from 'vitest';
import { addBias, buildOperationDemo, matmul, relu, scaledDotProductAttention, stableRowSoftmax, transpose, twoLayerMLP, validateMatrix, type DemoOperation } from './operations';

describe('computed educational operators', () => {
  it('multiplies known rectangular matrices with signed inputs', () => {
    expect(matmul([[1, -2, .5], [0, 1, 2]], [[2, 1], [-1, 3], [4, -2]])).toEqual([[6, -6], [7, -1]]);
    expect(transpose([[1, 2, 3], [4, 5, 6]])).toEqual([[1, 4], [2, 5], [3, 6]]);
  });
  it('uses stable row softmax, preserves shifts and normalizes large logits', () => {
    const probabilities = stableRowSoftmax([[1000, 1001, 1002], [-1, 0, 1]]);
    probabilities.forEach(row => {
      expect(row.every(value => Number.isFinite(value) && value > 0 && value < 1)).toBe(true);
      expect(row.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 14);
    });
    probabilities[0].forEach((value, index) => expect(value).toBeCloseTo(probabilities[1][index], 14));
    expect(probabilities[0][2]).toBeCloseTo(.6652409557748218, 14);
  });
  it('keeps signed preactivations before applying ReLU in the two-layer MLP', () => {
    const result = twoLayerMLP([[1, -1], [.5, 2]], [[.5, -1, 1], [1, .5, -.5]], [.1, 0, -.2], [[1, -.5], [.5, 1], [-1, .75]], [.2, -.1]);
    expect(result.preactivation[0]).toEqual([-.4, -1.5, 1.3]);
    expect(result.hidden).toEqual([[0, 0, 1.3], [2.35, .5, 0]]);
    expect(result.output[0][0]).toBeCloseTo(-1.1);
    expect(result.output[0][1]).toBeCloseTo(.875);
    expect(result.output[1][0]).toBeCloseTo(2.8);
    expect(result.output[1][1]).toBeCloseTo(-.775);
    expect(relu([[-2, 0, 3]])).toEqual([[0, 0, 3]]);
    expect(addBias([[1, 2], [3, 4]], [-1, .5])).toEqual([[0, 2.5], [2, 4.5]]);
  });
  it('scales query-key scores and produces a convex value mixture for each attention row', () => {
    const q = [[1, 0], [0, 1], [1, 1]], k = [[1, 0], [0, 1], [1, 1]], v = [[-2, 3], [1, -1], [4, 2]];
    const result = scaledDotProductAttention(q, k, v);
    expect(result.scale).toBe(Math.sqrt(2));
    expect(result.logits[0][0]).toBeCloseTo(1 / Math.sqrt(2));
    expect(result.logits[0][1]).toBe(0);
    result.weights.forEach((row, i) => {
      expect(row.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 14);
      result.output[i].forEach((value, j) => {
        expect(value).toBeGreaterThanOrEqual(Math.min(...v.map(vector => vector[j])));
        expect(value).toBeLessThanOrEqual(Math.max(...v.map(vector => vector[j])));
        expect(value).toBeCloseTo(row.reduce((sum, weight, index) => sum + weight * v[index][j], 0), 14);
      });
    });
  });
  it('rejects empty, ragged, nonfinite and incompatible matrix shapes', () => {
    expect(() => validateMatrix([])).toThrow('nonempty');
    expect(() => matmul([[1, 2], [3]], [[1], [2]])).toThrow('rectangular');
    expect(() => matmul([[1, Number.NaN]], [[1], [2]])).toThrow('finite');
    expect(() => matmul([[1, 2]], [[1, 2]])).toThrow('inner dimensions');
    expect(() => matmul([[1e308]], [[1e308]])).toThrow('finite');
    expect(() => addBias([[1, 2]], [1])).toThrow('Bias');
    expect(() => stableRowSoftmax([[Infinity]])).toThrow('finite');
    expect(() => scaledDotProductAttention([[1]], [[1, 2]], [[3]])).toThrow('feature dimensions');
    expect(() => scaledDotProductAttention([[1]], [[1]], [[1], [2]])).toThrow('token counts');
  });
});

describe('operator timeline provenance and reveal order', () => {
  it.each<DemoOperation>(['matmul', 'softmax', 'mlp', 'attention'])('%s reveals only real derived demo cells and completes every result', operation => {
    const demo = buildOperationDemo(operation);
    expect(demo.frames[0].phase).toBe('Ready');
    expect(demo.frames[0].reveals).toEqual([]);
    const revealed = new Set<string>();
    for (const frame of demo.frames) {
      frame.inputs.forEach(cell => {
        const matrix = demo.matrices.find(value => value.id === cell.matrix)!;
        expect(matrix).toBeTruthy();
        expect(matrix.input || revealed.has(`${cell.matrix}:${cell.row}:${cell.column}`)).toBe(true);
      });
      frame.reveals.forEach(cell => {
        const matrix = demo.matrices.find(value => value.id === cell.matrix)!;
        expect(Number.isFinite(matrix.values[cell.row][cell.column])).toBe(true);
        revealed.add(`${cell.matrix}:${cell.row}:${cell.column}`);
      });
    }
    for (const matrix of demo.matrices.filter(value => !value.input)) matrix.values.forEach((row, i) => row.forEach((_, j) => expect(revealed.has(`${matrix.id}:${i}:${j}`)).toBe(true)));
    expect(demo.frames.at(-1)?.phase).toBe('Complete');
    expect(demo.disclaimer).toContain('not imported model');
    expect(demo.disclaimer).toContain('not part of LightGCN');
  });
  it('keeps matmul outputs masked until the final term of each dot product', () => {
    const demo = buildOperationDemo('matmul');
    expect(demo.frames[1].reveals).toEqual([]);
    expect(demo.frames[2].reveals).toEqual([]);
    expect(demo.frames[3].reveals).toEqual([{ matrix: 'C', row: 0, column: 0 }]);
    expect(demo.frames[3].calculation?.accumulator).toBe(6);
  });
});
