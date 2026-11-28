// @vitest-environment jsdom
import { useMemo, useState } from 'react';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest';
import { execFileSync } from 'node:child_process';
import { resolve } from 'node:path';
import { buildStaticArchitecture } from '../../server/source';
import { buildModelFlow, type ModelFlow } from '../core/modelFlow';
import { resnetFixture, transformerFixture } from '../core/neuralFixtures';
import { describeTensors } from '../core/tensors';
import type { ModelProject, TensorCellSelection } from '../core/types';
import TensorExecution from './TensorExecution';
let projects: ModelProject[];
let callbacks = new Map<number, FrameRequestCallback>(), serial = 0;
const onLines = vi.fn(), onSource = vi.fn();
beforeAll(async () => {
  projects = await Promise.all([resnetFixture, transformerFixture].map(async code => {
    const source = { code, lineCount: code.split('\n').length, modelPath: 'model.py', repoUrl: '', ref: '', rawUrl: '', commitSha: '' };
    const staticAnalysis = JSON.parse(execFileSync('python3', ['-I', resolve('server/python_ast.py')], { input: code, encoding: 'utf8' }));
    return { id: 'model', createdAt: '', source, staticAnalysis, input: { repoUrl: '', modelPath: 'model.py' }, architecture: buildStaticArchitecture(source, staticAnalysis) };
  }));
});
beforeEach(() => {
  callbacks = new Map(); serial = 0; vi.clearAllMocks();
  vi.stubGlobal('requestAnimationFrame', vi.fn((callback: FrameRequestCallback) => { const id = ++serial; callbacks.set(id, callback); return id; }));
  vi.stubGlobal('cancelAnimationFrame', vi.fn((id: number) => callbacks.delete(id)));
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });
function tick(time: number) { act(() => { const pending = [...callbacks.values()]; callbacks.clear(); pending.forEach(callback => callback(time)); }); }
function Workspace({ project, flow, active = true }: { project: ModelProject; flow: ModelFlow; active?: boolean }) {
  const visual = useMemo(() => ({ ...project, architecture: flow.architecture }), [project, flow]);
  const specs = useMemo(() => describeTensors(visual), [visual]);
  const [selected, setSelected] = useState<string | null>(flow.audit.inputId), [cell, setCell] = useState<TensorCellSelection | null>(null);
  return <TensorExecution project={visual} nodes={flow.architecture.nodes} edges={flow.architecture.edges} specs={specs} selected={selected} cell={cell} active={active} illustrative={false} onIllustrative={vi.fn()} onSelect={setSelected} onCell={setCell} onSource={onSource} onSourceLines={onLines} />;
}
it.each(['ResNet', 'Transformer'])('%s replays its block operators inside the full architecture, freezes packets and publishes the output', async name => {
  const project = projects[name === 'ResNet' ? 0 : 1], flow = buildModelFlow(project)!;
  const user = userEvent.setup(), props = { project, flow };
  const { rerender } = render(<Workspace {...props} />);
  const volumes = document.querySelectorAll('.tensor-volume').length;
  const block = flow.architecture.nodes.find(node => node.programSteps)!;
  await user.click(screen.getByRole('button', { name: `Select tensor ${block.label}` }));
  await user.click(screen.getByRole('button', { name: 'Next tensor calculation' }));
  const packet = () => screen.getAllByTestId('tensor-computation-packet')[0].getAttribute('transform');
  const before = packet();
  await user.click(screen.getByRole('button', { name: 'Play tensor execution' })); tick(0); tick(300);
  expect(packet()).not.toBe(before); expect(packet()).not.toMatch(/NaN|Infinity/);
  await user.click(screen.getByRole('button', { name: 'Pause tensor execution' }));
  const paused = packet(); tick(600); expect(packet()).toBe(paused);
  expect(document.querySelectorAll('.tensor-volume')).toHaveLength(volumes);
  expect(screen.getByTestId('tensor-execution-source').textContent).toBe(block.programSteps![0].expression);
  expect(onLines).toHaveBeenLastCalledWith(block.programSteps![0].sourceLines);
  const slider = screen.getByRole('slider', { name: 'Tensor execution timeline' }) as HTMLInputElement;
  const position = slider.value;
  rerender(<Workspace {...props} active={false} />); tick(800);
  expect(slider.value).toBe(position); expect(callbacks.size).toBe(0);
  rerender(<Workspace {...props} />);
  fireEvent.change(slider, { target: { value: slider.max } });
  expect(screen.getByRole('heading', { name: 'Source procedure complete' })).toBeTruthy();
  expect(document.querySelectorAll('.tensor-volume')).toHaveLength(volumes);
});
