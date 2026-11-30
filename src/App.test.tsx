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
    expect(screen.getByRole('button', { name: 'Play explorer' })).toBeTruthy();
    expect(screen.getByRole('region', { name: 'Complete model architecture' })).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Explore' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'Tensors' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'Architecture' })).toBeNull();
    expect(api.create).toHaveBeenCalledWith(expect.objectContaining({ repoUrl: 'https://github.com/enoche/MMRec', modelPath: 'src/models/lightgcn.py' }));
    expect(location.pathname).toBe(`/v/${project.id}`);
    await user.click(screen.getByRole('button', { name: 'Select tensor Message passing' }));
    expect(document.querySelector('.ta-tensor.selected')?.textContent).toContain('Message passing');
    await user.click(screen.getByRole('button', { name: 'Source' }));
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
    await user.click(screen.getByRole('button', { name: 'Research AI' }));
    await screen.findByText('Connect an LLM to continue');
    expect((screen.getByRole('textbox', { name: 'Question about the model' }) as HTMLTextAreaElement).disabled).toBe(true);
    expect(api.ask).not.toHaveBeenCalled();
  });
  it('links a tensor preview cell to the inline node feature calculation', async () => {
    history.replaceState({}, '', `/v/${project.id}`);
    const user = userEvent.setup(); render(<App />);
    await screen.findByRole('heading', { level: 1, name: 'ToyGCN' });
    await user.click(screen.getByRole('button', { name: 'Message passing tensor row 1 column 2' }));
    expect(screen.getByRole('button', { name: 'Explore feature 2' }).getAttribute('aria-pressed')).toBe('true');
    expect(screen.getByRole('heading', { name: 'Layer 1: send messages to User B' })).toBeTruthy();
    expect(document.querySelector<HTMLElement>('.ta-tensor.selected')?.dataset.nodeId).toBe('ToyGCN.forward:2');
    expect(screen.getByTestId('inline-tensor-calculation').contains(screen.getByRole('region', { name: 'Inline node calculation' }))).toBe(true);
  });
  it('keeps one player and preserves its position while source opens beside the architecture', async () => {
    history.replaceState({}, '', `/v/${project.id}`);
    const user = userEvent.setup(); render(<App />);
    await screen.findByRole('heading', { level: 1, name: 'ToyGCN' });
    await user.click(screen.getByRole('button', { name: 'Next explorer step' }));
    const timeline = screen.getByRole('slider', { name: 'Explorer timeline' }) as HTMLInputElement;
    const position = timeline.value;
    await user.click(screen.getByRole('button', { name: 'Source' }));
    expect(screen.getByRole('dialog', { name: 'Model source' })).toBeTruthy();
    expect(screen.getAllByRole('region', { name: 'Complete model architecture' })).toHaveLength(1);
    await user.click(screen.getByRole('button', { name: 'Close drawer' }));
    expect(timeline.value).toBe(position);
    expect(screen.getAllByRole('button', { name: 'Play explorer' })).toHaveLength(1);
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
    await screen.findByRole('heading', { level: 1, name: 'ToyGCN' });
    expect((screen.getByRole('combobox', { name: 'Filter by method' }) as HTMLSelectElement).value).toBe('flow:ToyGCN.predict');
    expect(screen.getAllByRole('region', { name: 'Complete model architecture' })).toHaveLength(1);
    expect(screen.getByRole('button', { name: 'Select tensor Output · y' })).toBeTruthy();
    expect(document.querySelectorAll('.ta-tensor').length).toBe(7);
    const output = [...document.querySelectorAll('.ta-tensor')].find(card => card.textContent?.includes('Output · y'));
    expect(output?.querySelectorAll('.ta-inputs button').length).toBeGreaterThan(0);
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
