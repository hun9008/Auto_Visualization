// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';
import { api, downloadFile } from './core/api';
import type { ModelProject } from './core/types';
vi.mock('./core/api', () => ({ api: { status: vi.fn(), projects: vi.fn(), project: vi.fn(), create: vi.fn(), reanalyze: vi.fn(), ask: vi.fn() }, downloadFile: vi.fn() }));
const project: ModelProject = {
  id: '12345678-1234-1234-1234-123456789abc', createdAt: '2026-11-28T00:00:00Z', input: { repoUrl: 'https://github.com/example/models', modelPath: 'net.py' },
  source: { repoUrl: 'https://github.com/example/models', modelPath: 'net.py', ref: 'main', commitSha: 'a'.repeat(40), rawUrl: 'https://raw.githubusercontent.com/example/models/commit/net.py', code: 'class ToyGCN:\n    def forward(self, x):\n        h = self.conv(x)\n        return h\n', lineCount: 5 },
  staticAnalysis: { classes: [{ name: 'ToyGCN', line: 1, bases: [] }], methods: [], symbols: [], forwardOperations: [], warnings: [] },
  architecture: { title: 'ToyGCN', summary: 'Explore the imported source structure.', mode: 'static', limitations: ['The model has not been executed.'], nodes: [
    { id: 'ToyGCN.forward:1', label: 'x', kind: 'input', description: 'Method input', sourceLines: [2], details: 'x', shape: null, stream: 'ToyGCN.forward' },
    { id: 'ToyGCN.forward:2', label: 'Message passing', kind: 'propagation', description: 'A conv call', sourceLines: [3], details: 'h = self.conv(x)', shape: null, stream: 'ToyGCN.forward' },
  ], edges: [{ source: 'ToyGCN.forward:1', target: 'ToyGCN.forward:2' }] },
};
beforeEach(() => {
  history.replaceState({}, '', '/'); vi.clearAllMocks();
  Element.prototype.scrollIntoView = vi.fn();
  Element.prototype.setPointerCapture = vi.fn();
  vi.mocked(api.status).mockResolvedValue({ configured: false, provider: 'OpenAI', model: '', message: 'Configuration required' });
  vi.mocked(api.projects).mockResolvedValue({ projects: [] });
  vi.mocked(api.project).mockResolvedValue({ project });
  vi.mocked(api.create).mockResolvedValue({ project, url: `/v/${project.id}` });
});
afterEach(cleanup);
describe('repository to local workspace flow', () => {
  it('imports model input, navigates to its local URL, and maps graph selection to source', async () => {
    const user = userEvent.setup(); render(<App />);
    await user.click(screen.getByRole('button', { name: 'Visualize model' }));
    await screen.findByRole('heading', { level: 1, name: 'ToyGCN' });
    expect(screen.getByRole('button', { name: 'Play tensor execution' })).toBeTruthy();
    await user.click(screen.getByRole('button', { name: 'Tensors' }));
    expect(screen.getByRole('group', { name: 'Interactive 3D tensor pipeline' })).toBeTruthy();
    expect(api.create).toHaveBeenCalledWith(expect.objectContaining({ repoUrl: 'https://github.com/enoche/MMRec', modelPath: 'src/models/lightgcn.py' }));
    expect(location.pathname).toBe(`/v/${project.id}`);
    await user.click(screen.getByRole('button', { name: 'Select tensor Message passing' }));
    await screen.findByRole('heading', { level: 2, name: 'Message passing' });
    await user.click(screen.getByRole('button', { name: 'Full source' }));
    expect(document.querySelector('.full-source .source-line.highlight .line-number')?.textContent).toBe('3');
    await user.click(screen.getByText('Export'));
    await user.click(screen.getByRole('button', { name: 'Project JSON' }));
    expect(downloadFile).toHaveBeenCalledWith('ToyGCN.json', expect.stringContaining(project.source.commitSha), 'application/json');
  });
  it('reloads a saved deep link and clearly disables AI questions without a provider', async () => {
    history.replaceState({}, '', `/v/${project.id}`);
    const user = userEvent.setup(); render(<App />);
    await screen.findByRole('heading', { level: 1, name: 'ToyGCN' });
    expect(api.project).toHaveBeenCalledWith(project.id);
    await user.click(screen.getByRole('button', { name: 'Tensors' }));
    await user.click(screen.getByRole('button', { name: 'Research AI' }));
    await screen.findByText('Connect an LLM to continue');
    expect((screen.getByRole('textbox', { name: 'Question about the model' }) as HTMLTextAreaElement).disabled).toBe(true);
    expect(api.ask).not.toHaveBeenCalled();
  });
  it('links a 3D tensor cell to its slice and separates illustrative numbers from runtime values', async () => {
    history.replaceState({}, '', `/v/${project.id}`);
    const user = userEvent.setup(); render(<App />);
    await screen.findByRole('heading', { level: 1, name: 'ToyGCN' });
    await user.click(screen.getByRole('button', { name: 'Tensors' }));
    await user.click(screen.getByRole('button', { name: 'Message passing element 1, 2, 0' }));
    const cell = screen.getByRole('button', { name: 'Inspect tensor element 1, 2, 0' });
    expect(cell.getAttribute('aria-pressed')).toBe('true');
    expect(screen.getAllByText('Value not captured').length).toBeGreaterThan(0);
    await user.click(screen.getByRole('checkbox', { name: 'Illustrative values' }));
    expect(screen.getByText('ILLUSTRATIVE VALUES')).toBeTruthy();
    expect(screen.getByText('Numbers are deterministic local samples, not model weights or activations.')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Inspect tensor element 1, 2, 0' }).textContent).toMatch(/^-?\d+\.\d$/);
    await user.click(screen.getByRole('button', { name: 'Architecture' }));
    expect(screen.getByLabelText('Model operation dependency graph')).toBeTruthy();
  });
  it('rotates the tensor geometry and supports focus, zoom and reset controls', async () => {
    history.replaceState({}, '', `/v/${project.id}`);
    const user = userEvent.setup(); render(<App />);
    await screen.findByRole('heading', { level: 1, name: 'ToyGCN' });
    await user.click(screen.getByRole('button', { name: 'Tensors' }));
    const scene = await screen.findByRole('group', { name: 'Interactive 3D tensor pipeline' });
    const shape = () => scene.querySelector('polygon')?.getAttribute('points');
    const before = shape();
    fireEvent.pointerDown(scene, { clientX: 100, clientY: 100, pointerId: 1, button: 0 });
    fireEvent.pointerMove(scene, { clientX: 180, clientY: 130, pointerId: 1 });
    fireEvent.pointerUp(scene, { pointerId: 1 });
    expect(shape()).not.toBe(before);
    expect(shape()).not.toContain('NaN');
    const transform = () => scene.querySelector('g[transform]')?.getAttribute('transform');
    const rotated = transform();
    await user.click(screen.getByRole('button', { name: 'Focus selected tensor' }));
    expect(transform()).not.toBe(rotated);
    await user.click(screen.getByRole('button', { name: 'Zoom tensors in' }));
    expect(transform()).not.toContain('NaN');
    await user.click(screen.getByRole('button', { name: 'Reset tensor camera' }));
    expect(shape()).toBe(before);
  });
  it('offers recovery when a saved architecture needs English regeneration', async () => {
    history.replaceState({}, '', `/v/${project.id}`);
    vi.mocked(api.project).mockRejectedValueOnce(new Error('Saved architecture requires English regeneration.'));
    vi.mocked(api.reanalyze).mockResolvedValue({ project });
    const user = userEvent.setup(); render(<App />);
    await screen.findByText('This workspace needs reanalysis');
    await user.click(screen.getByRole('button', { name: 'Reanalyze saved source' }));
    await screen.findByRole('heading', { level: 1, name: 'ToyGCN' });
    expect(api.reanalyze).toHaveBeenCalledWith(project.id);
  });
  it('defaults to a connected entry point and routes the helper return into one final output', async () => {
    const p = structuredClone(project);
    p.source.code = 'class ToyGCN:\n    def forward(self, x):\n        h = self.conv(x)\n        return h\n    def predict(self, x):\n        y = self.forward(x)\n        return y\n';
    p.source.lineCount = 8;
    p.staticAnalysis = { ...p.staticAnalysis, version: 2, methods: [{ name: 'ToyGCN.forward', line: 2, endLine: 4 }, { name: 'ToyGCN.predict', line: 5, endLine: 7 }], forwardOperations: [
      { id: 'ToyGCN.forward:1', label: 'x', kind: 'input', expression: 'x: method input', line: 2, endLine: 4, inputs: [], output: 'ToyGCN.forward::x@1', writes: ['x'] },
      { id: 'ToyGCN.forward:2', label: 'h', kind: 'propagation', expression: 'h = self.conv(x)', line: 3, endLine: 3, inputs: ['ToyGCN.forward::x@1'], output: 'ToyGCN.forward::h@1', writes: ['h'], callables: ['self.conv'] },
      { id: 'ToyGCN.forward:3', label: 'Return', kind: 'output', expression: 'return h', line: 4, endLine: 4, inputs: ['ToyGCN.forward::h@1'], output: null, returns: ['h'] },
      { id: 'ToyGCN.predict:1', label: 'x', kind: 'input', expression: 'x: method input', line: 5, endLine: 7, inputs: [], output: 'ToyGCN.predict::x@1', writes: ['x'] },
      { id: 'ToyGCN.predict:2', label: 'y', kind: 'operation', expression: 'y = self.forward(x)', line: 6, endLine: 6, inputs: ['ToyGCN.predict::x@1'], output: 'ToyGCN.predict::y@1', writes: ['y'], calls: [{ target: 'ToyGCN.forward', expression: 'self.forward(x)', line: 6, endLine: 6, conditional: false, arguments: [{ parameter: 'x', expression: 'x', inputs: ['ToyGCN.predict::x@1'] }] }] },
      { id: 'ToyGCN.predict:3', label: 'Return', kind: 'output', expression: 'return y', line: 7, endLine: 7, inputs: ['ToyGCN.predict::y@1'], output: null, returns: ['y'] },
    ] };
    vi.mocked(api.project).mockResolvedValue({ project: p }); history.replaceState({}, '', `/v/${p.id}`);
    const user = userEvent.setup(); render(<App />);
    await screen.findByRole('region', { name: 'Input to output connectivity' });
    expect((screen.getByRole('combobox', { name: 'Filter by method' }) as HTMLSelectElement).value).toBe('flow:ToyGCN.predict');
    expect(screen.getByText('1 input group · 1 output · 0 disconnected')).toBeTruthy();
    await user.click(screen.getByText('Return consumers (1)'));
    expect(document.querySelector('.mf-return-list')?.textContent).toContain('returns h to ToyGCN.predict at L6');
    await user.click(screen.getByRole('button', { name: 'Architecture' }));
    expect(screen.getByRole('button', { name: 'Output · y, Output' })).toBeTruthy();
    expect(document.querySelectorAll('.graph-node').length).toBe(7);
  });
  it('shows a failed import and lets the user retry with the same inputs', async () => {
    vi.mocked(api.create).mockRejectedValueOnce(new Error('Model file not found.'));
    const user = userEvent.setup(); render(<App />);
    await user.click(screen.getByRole('button', { name: 'Visualize model' }));
    expect((await screen.findByRole('alert')).textContent).toContain('Model file not found.');
    expect(location.pathname).toBe('/');
    expect((screen.getByLabelText(/Model file/) as HTMLInputElement).value).toBe('src/models/lightgcn.py');
    await user.click(screen.getByRole('button', { name: 'Visualize model' }));
    await screen.findByRole('heading', { level: 1, name: 'ToyGCN' });
  });
});
