import { describe, expect, it } from 'vitest';
import type { ArchitectureNode } from './types';
import { layoutGraph } from './layout';
const node = (id: string): ArchitectureNode => ({ id, label: id, kind: 'operation', description: '', sourceLines: [1], details: '', shape: null });
describe('dependency graph layout', () => {
  it('places dependencies before consumers even when nodes are unsorted', () => {
    const { positions } = layoutGraph(['output', 'input', 'hidden'].map(node), [{ source: 'input', target: 'hidden' }, { source: 'hidden', target: 'output' }]);
    expect(positions.get('input')!.x).toBeLessThan(positions.get('hidden')!.x);
    expect(positions.get('hidden')!.x).toBeLessThan(positions.get('output')!.x);
  });
  it('keeps cyclic components finite and places their consumers after them', () => {
    const { positions, width, height } = layoutGraph(['a', 'b', 'c', 'isolated'].map(node), [{ source: 'a', target: 'b' }, { source: 'b', target: 'a' }, { source: 'b', target: 'c' }]);
    expect(positions.get('a')!.x).toBe(positions.get('b')!.x);
    expect(positions.get('a')!.y).not.toBe(positions.get('b')!.y);
    expect(positions.get('c')!.x).toBeGreaterThan(positions.get('b')!.x);
    expect([...positions.values()].every(p => Number.isFinite(p.x) && Number.isFinite(p.y) && p.x >= 0 && p.x < width && p.y >= 0 && p.y < height)).toBe(true);
  });
  it('places end-to-end model state beside its consumers instead of stacking every parameter at the input', () => {
    const nodes = ['input', 'a', 'b', 'output', 'first-weight', 'last-weight'].map(node);
    nodes[0].flowRole = 'entry'; nodes[4].flowRole = 'state'; nodes[5].flowRole = 'state';
    const { positions, height } = layoutGraph(nodes, [{ source: 'input', target: 'first-weight' }, { source: 'input', target: 'last-weight' }, { source: 'input', target: 'a' }, { source: 'first-weight', target: 'a' }, { source: 'a', target: 'b' }, { source: 'b', target: 'output' }, { source: 'last-weight', target: 'output' }]);
    expect(positions.get('last-weight')!.x).toBeGreaterThan(positions.get('first-weight')!.x);
    expect(positions.get('a')!.x - positions.get('first-weight')!.x).toBe(110);
    expect([...positions.values()].every(position => position.y >= 0 && position.y + 98 < height)).toBe(true);
  });
});
