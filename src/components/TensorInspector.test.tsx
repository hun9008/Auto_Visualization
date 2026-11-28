// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import type { ArchitectureNode, TensorSpec } from '../core/types';
import TensorInspector from './TensorInspector';
import TensorView from './TensorView';
afterEach(cleanup);
const spec: TensorSpec = { id: 'empty', nodeId: 'empty', name: 'empty', role: 'input', axes: [{ label: 'rows', size: 0 }, { label: 'columns', size: 5 }], notation: '[0 × 5]', operation: 'torch.empty(0, 5)', sourceLines: [1], evidence: 'source', explanation: 'Declared in source; no values were captured.' };
it('keeps source-declared empty tensors empty in both the volume and element views', () => {
  const node: ArchitectureNode = { id: spec.id, label: spec.name, kind: 'input', description: '', sourceLines: [1], details: spec.operation, shape: null };
  render(<><TensorView specs={[spec]} nodes={[node]} edges={[]} selected={spec.id} cell={null} illustrative={true} onIllustrative={vi.fn()} onSelect={vi.fn()} onCell={vi.fn()} /><TensorInspector spec={spec} cell={null} illustrative={true} onCell={vi.fn()} /></>);
  expect(screen.getByText('Empty tensor: a source-declared axis has size 0.')).toBeTruthy();
  expect(screen.queryAllByRole('button', { name: /^Inspect tensor element/ })).toHaveLength(0);
  expect(document.querySelectorAll('.tensor-cell')).toHaveLength(0);
  expect(document.querySelector('.tensor-svg g[transform]')?.getAttribute('transform')).not.toMatch(/NaN|Infinity/);
});
it('labels unexpanded higher axes and selects the requested depth slice', async () => {
  const highRank: TensorSpec = { ...spec, axes: [{ label: 'a', size: 2 }, { label: 'b', size: 2 }, { label: 'c', size: 3 }, { label: 'd', size: 7 }], notation: '[2 × 2 × 3 × 7]' };
  const onCell = vi.fn();
  render(<TensorInspector spec={highRank} cell={null} illustrative={false} onCell={onCell} />);
  expect(screen.getByText('The display samples the first three axes. Additional axes are not expanded.')).toBeTruthy();
  await userEvent.setup().selectOptions(screen.getByRole('combobox', { name: 'Tensor depth slice' }), '2');
  expect(onCell).toHaveBeenCalledWith({ nodeId: spec.id, row: 0, column: 0, depth: 2 });
});
