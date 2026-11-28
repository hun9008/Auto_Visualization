// @vitest-environment jsdom
import { useState } from 'react';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import TensorExecution from './TensorExecution';
import type { ModelProject, TensorCellSelection } from '../core/types';
import { describeTensors } from '../core/tensors';

const project: ModelProject = { id: 'replay', createdAt: '', input: { repoUrl: '', modelPath: 'model.py' }, source: { code: 'A = torch.ones(3, 3)\nE = torch.ones(3, 3)\nh = torch.sparse.mm(A, E)\ny = F.relu(h)', repoUrl: '', modelPath: 'model.py', ref: '', commitSha: '', rawUrl: '', lineCount: 4 }, staticAnalysis: { classes: [], methods: [], symbols: [], forwardOperations: [], warnings: [] }, architecture: { title: 'Model', summary: '', mode: 'static', limitations: [], nodes: [
  { id: 'A', label: 'A', kind: 'input', sourceLines: [1], details: '', description: '', shape: null },
  { id: 'E', label: 'E', kind: 'input', sourceLines: [2], details: '', description: '', shape: null },
  { id: 'h', label: 'h', kind: 'propagation', sourceLines: [3], details: '', description: '', shape: null },
  { id: 'y', label: 'y', kind: 'activation', sourceLines: [4], details: '', description: '', shape: null },
], edges: [{ source: 'A', target: 'h', label: 'A' }, { source: 'E', target: 'h', label: 'E' }, { source: 'h', target: 'y', label: 'h' }] } };
const specs = describeTensors(project);
let callbacks = new Map<number, FrameRequestCallback>(), identifier = 0;
const onSource = vi.fn(), onLines = vi.fn();
function tick(time: number) { act(() => { const pending = [...callbacks.values()]; callbacks.clear(); pending.forEach(fn => fn(time)); }); }
function Workspace({ active = true }: { active?: boolean }) {
  const [selected, setSelected] = useState<string | null>('A'), [cell, setCell] = useState<TensorCellSelection | null>(null);
  return <TensorExecution project={project} nodes={project.architecture.nodes} edges={project.architecture.edges} specs={specs} selected={selected} cell={cell} active={active} illustrative={false} onIllustrative={vi.fn()} onSelect={id => { setSelected(id); if (cell && cell.nodeId !== id) setCell(null); }} onCell={setCell} onSource={onSource} onSourceLines={onLines} />;
}
beforeEach(() => {
  callbacks = new Map(); identifier = 0; vi.clearAllMocks();
  vi.stubGlobal('requestAnimationFrame', vi.fn((callback: FrameRequestCallback) => { const id = ++identifier; callbacks.set(id, callback); return id; }));
  vi.stubGlobal('cancelAnimationFrame', vi.fn((id: number) => callbacks.delete(id)));
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

it('animates operand packets in the complete architecture and freezes them precisely on pause', async () => {
  const user = userEvent.setup(); render(<Workspace />);
  const scene = screen.getByRole('group', { name: 'Interactive 3D tensor pipeline' });
  expect(scene.querySelectorAll('.tensor-volume')).toHaveLength(4);
  await user.click(screen.getByRole('button', { name: 'Select tensor h' }));
  await user.click(screen.getByRole('button', { name: 'Next tensor calculation' }));
  expect(screen.getByTestId('tensor-execution-formula').textContent).toBe('A[0,0] × E[0,0]');
  expect(scene.querySelectorAll('.execution-term')).toHaveLength(2);
  const packet = () => screen.getAllByTestId('tensor-computation-packet')[0].getAttribute('transform');
  const initial = packet();
  await user.click(screen.getByRole('button', { name: 'Play tensor execution' })); tick(0); tick(300);
  expect(packet()).not.toBe(initial); expect(packet()).not.toMatch(/NaN|Infinity/);
  await user.click(screen.getByRole('button', { name: 'Pause tensor execution' }));
  const paused = packet(); tick(800); expect(packet()).toBe(paused);
  expect(onLines).toHaveBeenLastCalledWith([3]);
  await user.click(screen.getByRole('button', { name: 'L3' })); expect(onSource).toHaveBeenCalledWith([3]);
  expect(scene.querySelectorAll('.tensor-volume')).toHaveLength(4);
});
it('seeks the chosen output cell, steps backward deterministically and keeps the timeline when hidden', async () => {
  const user = userEvent.setup(); const { rerender } = render(<Workspace />);
  await user.click(screen.getByRole('button', { name: 'h element 1, 2, 0' }));
  expect(screen.getByTestId('tensor-execution-formula').textContent).toContain('h[1,2]');
  await user.click(screen.getByRole('button', { name: 'Next tensor calculation' }));
  expect(screen.getByTestId('tensor-execution-formula').textContent).toBe('A[1,0] × E[0,2]');
  await user.click(screen.getByRole('button', { name: 'Previous tensor calculation' }));
  expect(screen.getByTestId('tensor-execution-formula').textContent).toContain('h[1,2]');
  await user.click(screen.getByRole('button', { name: 'Play tensor execution' })); tick(0); tick(200);
  const slider = screen.getByRole('slider', { name: 'Tensor execution timeline' }) as HTMLInputElement;
  const position = slider.value;
  rerender(<Workspace active={false} />); tick(600);
  expect(slider.value).toBe(position); expect(callbacks.size).toBe(0);
  rerender(<Workspace active />);
  expect(slider.value).toBe(position);
  // Leaving a picked producer clears inspector selection, but must not rebuild/reset the trace.
  fireEvent.change(slider, { target: { value: Number(slider.max) - 900 } });
  expect(screen.getByTestId('tensor-execution-source').textContent).toBe('y = F.relu(h)');
  expect(Number(slider.value)).toBeGreaterThan(0);
  await user.click(screen.getByRole('button', { name: 'Reset tensor execution' })); expect(slider.value).toBe('0');
});
