// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import PropagationGraph from './PropagationGraph';
import { createDemoGraph, runPropagation } from '../core/propagation';
import type { PropagationFrame, PropagationRun } from '../core/types';

afterEach(cleanup);
const frameFor = (run: PropagationRun, phase: PropagationFrame['phase'], layer = 1, targetIndex: number | null = 0) => {
  const frame = run.frames.find(item => item.phase === phase && item.layer === layer && (targetIndex === null || item.targetIndex === targetIndex));
  if (!frame) throw new Error(`Missing ${phase} frame`);
  return frame;
};
const readFeatures = () => [...document.querySelectorAll('.pg-node')].map(node => [...node.querySelectorAll('.pg-feature-value')].map(cell => Number(cell.textContent)));
const expectFeatures = (expected: number[][]) => {
  const actual = readFeatures();
  expect(actual).toHaveLength(expected.length);
  actual.forEach((row, i) => {
    expect(row).toHaveLength(expected[i].length);
    row.forEach((value, j) => expect(Math.abs(value - expected[i][j])).toBeLessThanOrEqual(.005001));
  });
};
const view = (run: PropagationRun, frame: PropagationFrame, progress: number) => <PropagationGraph run={run} frame={frame} progress={progress} selectedNode={0} onSelectNode={vi.fn()} />;

describe('computed propagation graph rendering', () => {
  it('moves packets continuously along edges and preserves finite coordinates at progress boundaries', () => {
    const run = runPropagation(createDemoGraph(), 'lightgcn', 2), frame = frameFor(run, 'message');
    const { rerender } = render(view(run, frame, 0));
    const positions = () => [...document.querySelectorAll('.pg-message-packet')].map(packet => packet.getAttribute('transform'));
    const beginning = positions();
    expect(beginning).toHaveLength(run.layers[0].messages.filter(message => message.targetIndex === 0).length);
    rerender(view(run, frame, .5)); const middle = positions();
    rerender(view(run, frame, 1)); const ending = positions();
    expect(middle).not.toEqual(beginning); expect(middle).not.toEqual(ending);
    for (const progress of [0, .25, .5, .75, 1, -1, 2, NaN, Infinity]) {
      rerender(view(run, frame, progress));
      for (const transform of positions()) expect(transform).not.toMatch(/NaN|Infinity/);
    }
  });
  it('moves a GCN self-message along its loop instead of dividing by a zero-length edge', () => {
    const run = runPropagation(createDemoGraph(), 'gcn', 1), frame = frameFor(run, 'message');
    const { rerender } = render(view(run, frame, 0));
    const packet = () => document.querySelector('.pg-message-packet[data-source="0"][data-target="0"]')!;
    const start = packet().getAttribute('transform');
    rerender(view(run, frame, .5)); const middle = packet().getAttribute('transform');
    rerender(view(run, frame, 1)); const end = packet().getAttribute('transform');
    expect(start).not.toBe(middle); expect(end).not.toBe(middle); expect(start).not.toBe(end);
    expect([start, middle, end].join(' ')).not.toMatch(/NaN|Infinity/);
    expect(packet().querySelector('title')?.textContent).toContain(run.normalizedAdjacency[0][0].toFixed(4));
  });
  it.each(['lightgcn', 'gcn', 'mean'] as const)('holds every node at the synchronous layer input during %s message and aggregation frames', family => {
    const run = runPropagation(createDemoGraph(), family, 2);
    const { rerender } = render(view(run, run.frames[0], 0));
    for (const frame of run.frames.filter(frame => ['message', 'aggregate', 'transform', 'activate'].includes(frame.phase))) {
      rerender(view(run, frame, 1));
      expectFeatures(run.layers[frame.layer - 1].input);
    }
  });
  it('commits the complete output matrix together and labels intermediate interpolation as a transition preview', () => {
    const run = runPropagation(createDemoGraph(), 'gcn', 2);
    const frame = frameFor(run, 'commit', 2, null), layer = run.layers[1];
    const { rerender } = render(view(run, frame, 0));
    expectFeatures(layer.input);
    expect(screen.getByText('Transition preview: all nodes commit their computed embeddings together.')).toBeTruthy();
    rerender(view(run, frame, .5));
    expectFeatures(layer.input.map((row, i) => row.map((value, j) => (value + layer.output[i][j]) / 2)));
    rerender(view(run, frame, 1)); expectFeatures(layer.output);
  });
  it('uses actual revealed LightGCN layer-prefix sums while retaining previous and future target states', () => {
    const run = runPropagation(createDemoGraph(), 'lightgcn', 2);
    const combinations = run.frames.filter(frame => frame.phase === 'combine');
    const current = run.embeddings.at(-1)!;
    const { rerender } = render(view(run, combinations[0], 0));
    expectFeatures(current.map((row, index) => index === 0 ? row.map(() => 0) : row));
    rerender(view(run, combinations[0], .5));
    const revealed = 2;
    const firstPrefix = current[0].map((_, feature) => run.embeddings.slice(0, revealed).reduce((sum, matrix, k) => sum + run.combineWeights[k] * matrix[0][feature], 0));
    expectFeatures(current.map((row, index) => index === 0 ? firstPrefix : row));
    expect(screen.getAllByText('Layer combination')).toHaveLength(2);
    expect(screen.queryByText('Final H')).toBeNull();
    rerender(view(run, combinations[1], 0));
    expectFeatures(current.map((row, index) => index === 0 ? run.finalEmbeddings[0] : index === 1 ? row.map(() => 0) : row));
    rerender(view(run, combinations[1], 1));
    expectFeatures(current.map((row, index) => index <= 1 ? run.finalEmbeddings[index] : row));
    rerender(view(run, run.frames.at(-1)!, 1)); expectFeatures(run.finalEmbeddings);
  });
});
