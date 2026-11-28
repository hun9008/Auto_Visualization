import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { createApp } from '../server/app.js';
import { readProviderConfig } from '../server/config.js';
import { buildModelFlow, modelFlowEntries } from '../src/core/modelFlow.js';
import { describeTensors } from '../src/core/tensors.js';
import { buildExecutionPlan } from '../src/core/execution.js';
import type { ModelProject } from '../src/core/types.js';

// A live, opt-in smoke test of the same HTTP import endpoint used by the UI.
// Downloaded Python is parsed only. No model dependency or pretrained weights are executed.
const baseIndex = process.argv.indexOf('--base-url');
const external = baseIndex >= 0 ? process.argv[baseIndex + 1] : undefined;
const server = external ? null : createApp({ config: readProviderConfig({}) }).listen(0, '127.0.0.1');
if (server) await new Promise<void>(resolve => server.once('listening', resolve));
const address = server?.address();
const base = external || `http://127.0.0.1:${typeof address === 'object' && address ? address.port : ''}`;
const inputs = [
  { repoUrl: 'https://github.com/pytorch/vision', modelPath: 'torchvision/models/resnet.py' },
  { repoUrl: 'https://github.com/pytorch/pytorch', modelPath: 'torch/nn/modules/transformer.py' },
];
const report: object[] = [];
try {
  for (const input of inputs) {
    const response = await fetch(`${base}/api/projects`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(input), signal: AbortSignal.timeout(90_000) });
    const body = await response.json() as { project?: ModelProject; error?: string };
    assert.equal(response.status, 201, body.error);
    const project = body.project!;
    assert.match(project.source.commitSha, /^[a-f0-9]{40,64}$/i);
    assert.equal(project.architecture.mode, 'static', 'Supported source programs must not depend on LLM generation.');
    const checks = [];
    for (const entry of modelFlowEntries(project)) {
      const flow = buildModelFlow(project, entry)!;
      assert.deepEqual(flow.audit.disconnected, []); assert.equal(flow.audit.cycles, false);
      assert.equal(flow.architecture.nodes.filter(node => node.kind === 'output').length, 1);
      const output = flow.architecture.nodes.find(node => node.id === flow.audit.outputId)!;
      assert.equal(output.tensorAxes?.at(-1)?.size, entry.startsWith('ResNet') ? 1000 : 512);
      const visual = { ...project, architecture: flow.architecture };
      const plan = buildExecutionPlan(visual, flow.architecture.nodes, flow.architecture.edges, describeTensors(visual));
      assert.ok(plan.frames.length > 200); assert.equal(plan.frames.filter(frame => frame.phase === 'boundary').length, 0);
      assert.ok(plan.frames.some(frame => frame.phase === 'multiply' && frame.transfers.length));
      assert.ok(plan.frames.some(frame => frame.referenceExample));
      assert.ok(plan.frames.every(frame => frame.sourceLines.length && frame.sourceLines.every(line => line >= 1 && line <= project.source.lineCount)));
      assert.equal(plan.frames.at(-1)?.phase, 'complete');
      assert.equal(flow.configuration?.notes.some(note => /unresolved|unexpanded/i.test(note)), false);
      const operators = flow.architecture.nodes.flatMap(node => node.neural ? [node.neural.operator] : node.programSteps?.map(step => step.operator) || []);
      for (const expected of entry.startsWith('ResNet') ? ['conv2d', 'batchnorm', 'add', 'maxpool', 'avgpool', 'flatten', 'linear'] : ['matmul', 'attention', 'softmax', 'layernorm', 'add', 'linear', 'repeat']) assert.ok(operators.includes(expected as typeof operators[number]), `${entry}: missing ${expected}`);
      checks.push({ entry, nodes: flow.architecture.nodes.length, frames: plan.frames.length, output: output.tensorAxes, disconnected: 0, unknownBoundaries: 0 });
    }
    const result = { ...input, projectId: project.id, source: project.source.rawUrl, commit: project.source.commitSha, path: `/v/${project.id}`, checks };
    report.push(result); process.stdout.write(`${project.architecture.title}: imported ${project.source.commitSha.slice(0, 12)}, verified ${checks.length} model/view configurations; /v/${project.id}\n`);
  }
  await mkdir(resolve('tmp/official-models'), { recursive: true });
  await writeFile(resolve('tmp/official-models/verification.json'), JSON.stringify({ verifiedAt: new Date().toISOString(), report }, null, 2));
  process.stdout.write('Official source import and animation-plan checks passed. Report: tmp/official-models/verification.json\n');
} finally {
  if (server) await new Promise<void>(resolve => { server.close(() => resolve()); server.closeAllConnections(); });
}
