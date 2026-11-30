import { afterEach, describe, expect, it, vi } from 'vitest';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import type { Server } from 'node:http';
import type { Architecture, ModelProject, SourceDocument, StaticAnalysis } from '../src/core/types.js';
import { createApp } from './app.js';
import { ProjectStore } from './store.js';
import { readProviderConfig } from './config.js';
import { validateArchitecture, generateArchitecture, answerResearch } from './llm.js';
import type { ProviderConfig } from './config.js';
import { analyzeSource } from './source.js';
import { buildModelFlow } from '../src/core/modelFlow.js';

const source: SourceDocument = {
  repoUrl: 'https://github.com/example/research', modelPath: 'models/net.py', ref: 'main', commitSha: 'a'.repeat(40),
  rawUrl: `https://raw.githubusercontent.com/example/research/${'a'.repeat(40)}/models/net.py`,
  code: 'class Model:\n    def forward(self, x):\n        h = self.linear(x)\n        return h\n', lineCount: 5,
};
const analysis: StaticAnalysis = { version: 4, classes: [{ name: 'Model', line: 1, bases: [] }], methods: [{ name: 'forward', line: 2, endLine: 4 }], symbols: [],
  forwardOperations: [{ id: 'linear', label: 'linear', expression: 'self.linear(x)', line: 3, endLine: 3, kind: 'linear', inputs: ['x'], output: 'h' }], warnings: [] };
const semantic = { title: 'Model', summary: 'Applies a linear transform to the input.',
  nodes: [{ id: 'input', label: 'x', kind: 'input' as const, description: 'Input', sourceLines: [2], details: 'forward input', shape: null },
    { id: 'linear', label: 'linear', kind: 'linear' as const, description: 'Linear transform', sourceLines: [3], details: 'self.linear(x)', shape: null }],
  edges: [{ source: 'input', target: 'linear' }], limitations: ['The dimensions of the externally defined linear layer are unknown.'] };
const architecture: Architecture = { ...semantic, mode: 'static' };
const local: ProviderConfig = { baseUrl: 'http://127.0.0.1:11434/v1', apiKey: '', model: 'test-model', provider: 'Local / Ollama', configured: true, timeoutMs: 1000 };
const disabled = readProviderConfig({});
const mockPipeline = () => ({ fetchSource: vi.fn().mockResolvedValue(source), analyzeSource: vi.fn().mockResolvedValue(analysis), buildStaticArchitecture: vi.fn().mockReturnValue(architecture) });
const directories: string[] = [];
const servers: Server[] = [];
async function temporaryStore() {
  const dir = await mkdtemp(join(tmpdir(), 'auto-visualization-service-'));
  directories.push(dir);
  return new ProjectStore(dir);
}
async function api(options: Parameters<typeof createApp>[0] = {}) {
  const app = createApp({ config: disabled, store: await temporaryStore(), source: mockPipeline(), ...options });
  const server = app.listen(0, '127.0.0.1');
  servers.push(server);
  await new Promise<void>(resolve => { server.on('listening', resolve); });
  const address = server.address();
  const url = `http://127.0.0.1:${typeof address === 'object' && address ? address.port : ''}`;
  return { app, url };
}
async function project(store: ProjectStore): Promise<ModelProject> {
  const value: ModelProject = { id: '12345678-1234-1234-1234-123456789abc', createdAt: new Date().toISOString(), input: { repoUrl: source.repoUrl, modelPath: source.modelPath }, source, staticAnalysis: analysis, architecture: structuredClone(architecture) };
  await store.save(value);
  return value;
}
afterEach(async () => {
  await Promise.all(servers.splice(0).map(server => new Promise<void>(resolve => { server.close(() => resolve()); server.closeAllConnections(); })));
  await Promise.all(directories.splice(0).map(dir => rm(dir, { recursive: true, force: true })));
  vi.restoreAllMocks();
});

describe('provider configuration', () => {
  it('requires an explicit model and requires credentials for remote providers', () => {
    expect(readProviderConfig({ LLM_API_KEY: 'secret' }).configured).toBe(false);
    expect(readProviderConfig({ LLM_MODEL: 'my-model' }).configured).toBe(false);
    expect(readProviderConfig({ LLM_MODEL: 'my-model', LLM_API_KEY: 'secret' }).configured).toBe(true);
    expect(readProviderConfig({ LLM_MODEL: 'my-model', LLM_BASE_URL: 'http://localhost:11434/v1' }).configured).toBe(true);
  });
});

describe('source-grounded model responses', () => {
  it('rejects out-of-bounds citations, duplicate IDs, and missing edge references', () => {
    expect(() => validateArchitecture({ ...semantic, nodes: [{ ...semantic.nodes[0], sourceLines: [99] }] }, source)).toThrow('source range');
    expect(() => validateArchitecture({ ...semantic, nodes: [semantic.nodes[0], semantic.nodes[0]] }, source)).toThrow('duplicate');
    expect(() => validateArchitecture({ ...semantic, edges: [{ source: 'input', target: 'invented' }] }, source)).toThrow('edges');
    expect(() => validateArchitecture({ ...semantic, nodes: [{ ...semantic.nodes[0], sourceLines: [0] }] }, source)).toThrow('format');
  });
  it('sends exact code + revision, keeps keys server-side, and validates LLM architecture', async () => {
    const fetcher = vi.fn<typeof fetch>().mockResolvedValue(new Response(JSON.stringify({ choices: [{ message: { content: JSON.stringify(semantic) } }] })));
    const result = await generateArchitecture(source, analysis, { ...local, apiKey: 'private-key' }, fetcher);
    expect(result.mode).toBe('llm');
    const [, options] = fetcher.mock.calls[0];
    const sent = JSON.parse(options!.body as string);
    expect(sent.messages[1].content).toContain('models/net.py');
    expect(sent.messages[0].content).toContain('in English');
    expect(sent.messages[1].content).toContain('3:         h = self.linear(x)');
    expect(sent.messages[1].content).toContain(source.commitSha);
    expect(JSON.stringify(result)).not.toContain('private-key');
  });
  it('surfaces provider failures rather than inventing a successful explanation', async () => {
    const fetcher = vi.fn<typeof fetch>().mockResolvedValue(new Response('private provider diagnostic', { status: 401 }));
    await expect(generateArchitecture(source, analysis, local, fetcher)).rejects.toThrow('HTTP 401');
    const invalid = vi.fn<typeof fetch>().mockResolvedValue(new Response(JSON.stringify({ choices: [{ message: { content: 'not JSON' } }] })));
    await expect(generateArchitecture(source, analysis, local, invalid)).rejects.toThrow('JSON');
  });
  it('validates research evidence and highlighted node IDs', async () => {
    const value = await project(await temporaryStore());
    const reply = { answer: 'This is a linear transform.', evidence: [{ lines: [3], explanation: 'self.linear call' }], caveats: ['Unknown dimensions'], suggestedNodeIds: ['linear'] };
    const fetcher = vi.fn<typeof fetch>().mockImplementation(async () => new Response(JSON.stringify({ choices: [{ message: { content: JSON.stringify(reply) } }] })));
    expect((await answerResearch(value, { question: 'What operation is this?', selectedNode: 'linear' }, local, fetcher)).evidence[0].lines).toEqual([3]);
    reply.suggestedNodeIds = ['invented'];
    await expect(answerResearch(value, { question: 'Question', selectedNode: 'linear' }, local, fetcher)).rejects.toThrow('nonexistent');
    reply.suggestedNodeIds = ['linear'];
    reply.evidence[0].lines = [99];
    await expect(answerResearch(value, { question: 'Question', selectedNode: 'linear' }, local, fetcher)).rejects.toThrow('source range');
  });
});

describe('local API and persistence', () => {
  it('refreshes old AST call metadata without replacing or requesting the saved LLM architecture', async () => {
    const store = await temporaryStore(); const saved = await project(store);
    saved.architecture.mode = 'llm'; saved.staticAnalysis = { ...saved.staticAnalysis, version: 1 }; await store.save(saved);
    const pipeline = mockPipeline(); pipeline.analyzeSource.mockResolvedValue({ ...analysis, version: 4 });
    const fetcher = vi.fn<typeof fetch>(); const { url } = await api({ store, source: pipeline, config: local, fetcher });
    const response = await fetch(`${url}/api/projects/${saved.id}`); const body = await response.json();
    expect(body.project.staticAnalysis.version).toBe(4); expect(body.project.architecture).toEqual(saved.architecture);
    await fetch(`${url}/api/projects/${saved.id}`);
    expect(pipeline.analyzeSource).toHaveBeenCalledTimes(1); expect(fetcher).not.toHaveBeenCalled();
  });
  it('grounds research on a selected expanded source-flow node', async () => {
    const p = await project(await temporaryStore()); p.staticAnalysis = await analyzeSource(p.source);
    const flow = buildModelFlow(p)!;
    const selected = flow.architecture.nodes.find(node => node.sourceOperationId?.endsWith(':2'))!;
    const reply = { answer: 'The source calls self.linear.', evidence: [{ lines: [3], explanation: 'Call expression' }], caveats: ['The layer is external.'], suggestedNodeIds: [selected.id] };
    const fetcher = vi.fn<typeof fetch>().mockResolvedValue(new Response(JSON.stringify({ choices: [{ message: { content: JSON.stringify(reply) } }] })));
    const result = await answerResearch(p, { question: 'Explain this call', selectedNode: selected.id }, local, fetcher);
    expect(result.suggestedNodeIds).toEqual([selected.id]);
    expect(JSON.parse(fetcher.mock.calls[0][1]!.body as string).messages[1].content).toContain(selected.id);
  });
  it('creates, reloads and lists a persistent static workspace without a provider', async () => {
    const store = await temporaryStore();
    const { url } = await api({ store });
    const created = await fetch(`${url}/api/projects`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ repoUrl: source.repoUrl, modelPath: source.modelPath }) });
    expect(created.status).toBe(201);
    const body = await created.json();
    expect(body.url).toBe(`/v/${body.project.id}`);
    expect(body.project.architecture.mode).toBe('static');
    expect((await (await fetch(`${url}/api/projects/${body.project.id}`)).json()).project.source.commitSha).toBe(source.commitSha);
    expect((await (await fetch(`${url}/api/projects`)).json()).projects).toHaveLength(1);
    expect((await new ProjectStore(store.directory).get(body.project.id)).architecture.title).toBe('Model');
    const ask = await fetch(`${url}/api/projects/${body.project.id}/ask`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question: 'Explain this', selectedNode: null }) });
    expect(ask.status).toBe(503);
    expect((await ask.json()).error).toContain('LLM');
  });
  it('answers questions on saved static projects with scoped AST operation IDs', async () => {
    const store = await temporaryStore();
    const saved = await project(store);
    const staticId = `${'LongModelClassName'.repeat(5)}.forward:3`;
    saved.architecture.nodes[1].id = staticId;
    saved.architecture.edges[0].target = staticId;
    await store.save(saved);
    const reply = { answer: 'This is a linear transform.', evidence: [{ lines: [3], explanation: 'self.linear call' }], caveats: ['Dimensions are unknown.'], suggestedNodeIds: [staticId] };
    const fetcher = vi.fn<typeof fetch>().mockResolvedValue(new Response(JSON.stringify({ choices: [{ message: { content: JSON.stringify(reply) } }] })));
    const { url } = await api({ store, config: local, fetcher });
    const response = await fetch(`${url}/api/projects/${saved.id}/ask`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question: 'Explain this operation.', selectedNode: staticId }) });
    expect(response.status).toBe(200);
    expect((await response.json()).suggestedNodeIds).toEqual([staticId]);
  });

  it('handles missing projects, malformed inputs, and cross-site writes', async () => {
    const { url } = await api();
    expect((await fetch(`${url}/api/projects/12345678-1234-1234-1234-123456789abc`)).status).toBe(404);
    expect((await fetch(`${url}/api/projects/not-an-id`)).status).toBe(400);
    const invalid = await fetch(`${url}/api/projects`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
    expect(invalid.status).toBe(400);
    const blocked = await fetch(`${url}/api/projects`, { method: 'POST', headers: { 'Content-Type': 'application/json', Origin: 'https://evil.example' }, body: '{}' });
    expect(blocked.status).toBe(403);
    const malformed = await fetch(`${url}/api/projects`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{bad' });
    expect(malformed.status).toBe(400);
  });
  it('does not persist a project if configured provider generation fails', async () => {
    const store = await temporaryStore();
    const fetcher = vi.fn<typeof fetch>().mockResolvedValue(new Response('secret error', { status: 500 }));
    const { url } = await api({ store, config: local, fetcher });
    const result = await fetch(`${url}/api/projects`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ repoUrl: source.repoUrl, modelPath: source.modelPath }) });
    expect(result.status).toBe(502);
    expect(await store.list()).toEqual([]);
    expect(JSON.stringify(await result.json())).not.toContain('secret error');
  });
  it('migrates legacy static generated text once without changing imported source or labels', async () => {
    const store = await temporaryStore();
    const saved = await project(store);
    const originalCode = `${saved.source.code}# ${String.fromCodePoint(0xac00)} source comment\n`;
    saved.source = { ...saved.source, code: originalCode, lineCount: originalCode.split('\n').length };
    const originalLabel = `source_${String.fromCodePoint(0xac00)}`;
    saved.architecture.nodes[0].description = String.fromCodePoint(0xac00);
    saved.architecture.nodes[0].label = originalLabel;
    await store.save(saved);
    const pipeline = mockPipeline();
    const englishArchitecture = structuredClone(architecture);
    englishArchitecture.nodes[0].label = originalLabel;
    pipeline.buildStaticArchitecture.mockReturnValue(englishArchitecture);
    const { url } = await api({ store, source: pipeline });
    const response = await fetch(`${url}/api/projects/${saved.id}`);
    expect(response.status).toBe(200);
    const migrated = (await response.json()).project;
    expect(migrated.source).toEqual(saved.source);
    expect(migrated.architecture.nodes[0].label).toBe(originalLabel);
    expect(migrated.architecture.nodes[0].description).toBe('Input');
    expect(pipeline.analyzeSource).toHaveBeenCalledWith(saved.source);
    expect(pipeline.fetchSource).not.toHaveBeenCalled();
    await fetch(`${url}/api/projects/${saved.id}`);
    expect(pipeline.analyzeSource).toHaveBeenCalledTimes(1);
    expect((await store.get(saved.id)).source.code).toBe(originalCode);
  });

  it('opens an English source view while preserving the legacy LLM interpretation until explicit regeneration', async () => {
    const store = await temporaryStore();
    const saved = await project(store);
    saved.architecture.mode = 'llm';
    saved.architecture.summary = String.fromCodePoint(0xac00);
    await store.save(saved);
    const { url } = await api({ store });
    const response = await fetch(`${url}/api/projects/${saved.id}`);
    expect(response.status).toBe(200);
    const opened = (await response.json()).project;
    expect(opened.architecture.mode).toBe('static');
    expect(opened.architecture.summary).toBe(architecture.summary);
    expect(opened.architecture.limitations.at(-1)).toContain('retained in project storage');
    expect((await store.get(saved.id)).architecture.summary).toBe(saved.architecture.summary);
    const regenerated = await fetch(`${url}/api/projects/${saved.id}/reanalyze`, { method: 'POST' });
    expect(regenerated.status).toBe(200);
    expect((await regenerated.json()).project.architecture.summary).toBe(architecture.summary);
    expect((await fetch(`${url}/api/projects/${saved.id}`)).status).toBe(200);
  });

  it('rejects store path traversal and skips corrupt history entries', async () => {
    const store = await temporaryStore();
    await project(store);
    await writeFile(join(store.directory, 'broken.json'), '{}');
    await expect(store.get('../anything')).rejects.toThrow('ID');
    expect(await store.list()).toHaveLength(1);
  });
});
