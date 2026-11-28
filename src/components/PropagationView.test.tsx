// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import PropagationView from './PropagationView';
import type { ModelProject } from '../core/types';
const project: ModelProject = { id: 'demo', createdAt: '', input: { repoUrl: 'https://github.com/example/models', modelPath: 'lightgcn.py' }, source: { repoUrl: '', modelPath: 'lightgcn.py', ref: 'main', commitSha: '', rawUrl: '', code: 'class LightGCN:\n    def forward(self):\n        h = torch.sparse.mm(self.norm_adj, h)\n        return h\n', lineCount: 5 }, staticAnalysis: { classes: [{ name: 'LightGCN', line: 1, bases: [] }], methods: [], symbols: [], forwardOperations: [], warnings: [] }, architecture: { title: 'LightGCN', summary: '', nodes: [], edges: [], limitations: [], mode: 'static' } };
let callbacks = new Map<number, FrameRequestCallback>(); let identifier = 0;
function tick(time: number) { act(() => { const pending = [...callbacks.values()]; callbacks.clear(); pending.forEach(fn => fn(time)); }); }
beforeEach(() => {
  callbacks = new Map(); identifier = 0;
  vi.stubGlobal('requestAnimationFrame', vi.fn((callback: FrameRequestCallback) => { const id = ++identifier; callbacks.set(id, callback); return id; }));
  vi.stubGlobal('cancelAnimationFrame', vi.fn((id: number) => callbacks.delete(id)));
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });
it('moves actual neighbor packets continuously, accumulates terms, and preserves a paused position', async () => {
  const user = userEvent.setup(); render(<PropagationView project={project} onSource={vi.fn()} />);
  expect(screen.getByRole('combobox', { name: 'Propagation algorithm' }).getAttribute('value') ?? (screen.getByRole('combobox', { name: 'Propagation algorithm' }) as HTMLSelectElement).value).toBe('lightgcn');
  await user.click(screen.getByRole('button', { name: 'Send messages' }));
  expect(document.querySelectorAll('.pg-message-packet')).toHaveLength(3);
  const before = document.querySelector('.pg-message-packet')?.getAttribute('transform');
  await user.click(screen.getByRole('button', { name: 'Play propagation' })); tick(0); tick(500);
  const moving = document.querySelector('.pg-message-packet')?.getAttribute('transform');
  expect(moving).not.toBe(before); expect(moving).not.toMatch(/NaN|Infinity/);
  await user.click(screen.getByRole('button', { name: 'Pause propagation' })); tick(900);
  expect(document.querySelector('.pg-message-packet')?.getAttribute('transform')).toBe(moving);
  await user.click(screen.getByRole('button', { name: 'Aggregate' }));
  expect(screen.getByLabelText('Current accumulation').textContent).toBe('0.000');
  await user.click(screen.getByRole('button', { name: 'Play propagation' })); tick(1000); tick(1800);
  expect(screen.getByLabelText('Current accumulation').textContent).not.toBe('0.000');
  expect(document.querySelectorAll('.pv-terms .done').length).toBeGreaterThan(0);
});
it('selects depth, recomputes edited inputs, and reveals the correct final LightGCN result', async () => {
  const user = userEvent.setup(); render(<PropagationView project={project} onSource={vi.fn()} />);
  await user.selectOptions(screen.getByRole('combobox', { name: 'Propagation layers' }), '3');
  expect(screen.getAllByRole('button', { name: /^Inspect layer \d$/ })).toHaveLength(4);
  await user.click(screen.getByRole('button', { name: 'Combine layers' }));
  expect(screen.getByRole('heading', { level: 2 }).textContent).toContain('Combine every layer');
  const slider = screen.getByRole('slider', { name: 'Propagation animation timeline' });
  fireEvent.change(slider, { target: { value: slider.getAttribute('max') } });
  expect(screen.getByRole('heading', { level: 2 }).textContent).toBe('Reference computation complete');
  expect(screen.getByText('Layer-combined embedding')).toBeTruthy();
  expect(screen.getByRole('heading', { name: 'Recommendation dot products' })).toBeTruthy();
  await user.click(screen.getByRole('button', { name: 'Demo inputs' }));
  const feature = screen.getByRole('spinbutton', { name: 'User A initial feature 0' });
  fireEvent.change(feature, { target: { value: '1.2' } });
  expect(screen.getByRole('heading', { level: 2 }).textContent).toBe('Start with explicit input features');
  expect(slider.getAttribute('aria-valuenow') ?? (slider as HTMLInputElement).value).toBe('0');
  const edge = screen.getByRole('button', { name: 'Toggle edge User A Graph item' });
  expect(edge.getAttribute('aria-pressed')).toBe('true'); await user.click(edge);
  expect(edge.getAttribute('aria-pressed')).toBe('false');
});
it('pauses hidden propagation, retains its timeline, links source and opens the operator demos', async () => {
  const user = userEvent.setup(); const onSource = vi.fn();
  const { rerender } = render(<PropagationView project={project} active={true} onSource={onSource} />);
  await user.click(screen.getByRole('button', { name: 'Send messages' }));
  await user.click(screen.getByRole('button', { name: 'Play propagation' })); tick(0); tick(350);
  const current = (screen.getByRole('slider', { name: 'Propagation animation timeline' }) as HTMLInputElement).value;
  rerender(<PropagationView project={project} active={false} onSource={onSource} />); tick(900);
  expect((screen.getByRole('slider', { name: 'Propagation animation timeline' }) as HTMLInputElement).value).toBe(current);
  expect(callbacks.size).toBe(0);
  rerender(<PropagationView project={project} active={true} onSource={onSource} />);
  await user.click(screen.getByRole('button', { name: 'Related source' })); expect(onSource).toHaveBeenCalledWith([3]);
  await user.click(screen.getByRole('button', { name: 'Operator lab' }));
  expect(screen.getByRole('region', { name: 'Numerical operator lab' })).toBeTruthy();
  await user.click(screen.getByRole('tab', { name: 'Softmax' }));
  expect(screen.getByRole('heading', { name: 'Stable row softmax' })).toBeTruthy();
});
it('shows GCN transformations and activations but keeps them out of LightGCN', async () => {
  const user = userEvent.setup(); render(<PropagationView project={project} onSource={vi.fn()} />);
  expect(screen.queryByRole('button', { name: 'Transform' })).toBeNull();
  await user.selectOptions(screen.getByRole('combobox', { name: 'Propagation algorithm' }), 'gcn');
  await user.click(screen.getByRole('button', { name: 'Transform' }));
  expect(screen.getByText('W (fixed reference)')).toBeTruthy();
  expect(screen.getByRole('heading', { level: 2 }).textContent).toContain('multiply by W');
  await user.click(screen.getByRole('button', { name: 'ReLU' }));
  expect(screen.getByText('Before ReLU')).toBeTruthy(); expect(screen.getByText('After ReLU')).toBeTruthy();
});
