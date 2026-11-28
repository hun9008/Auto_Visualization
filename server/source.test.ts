import { afterEach, describe, expect, it, vi } from 'vitest';
import { analyzeSource, buildStaticArchitecture, fetchSource, SourceError, validateRepositoryInput } from './source';
import type { SourceDocument } from '../src/core/types';

const sha = 'a'.repeat(40);
const source = (code: string): SourceDocument => ({
  repoUrl: 'https://github.com/example/models', modelPath: 'src/model.py', ref: 'main', commitSha: sha,
  rawUrl: `https://raw.githubusercontent.com/example/models/${sha}/src/model.py`, code, lineCount: code.split('\n').length,
});
const basic = `import package_that_is_not_installed\nraise RuntimeError('this module must never execute')\nclass Model(nn.Module):\n    def __init__(self):\n        self.projection = nn.Linear(4, 8)\n    def forward(self, x):\n        a = self.projection(x)\n        independent = torch.zeros(4)\n        b = F.relu(a)\n        return b\n`;

afterEach(() => { vi.unstubAllGlobals(); });

describe('repository input and pinned source fetch', () => {
  it('normalizes a repository URL and allows a branch with a slash', () => {
    expect(validateRepositoryInput({ repoUrl: 'https://github.com/example/models.git/', modelPath: 'src/model.py', ref: 'feature/graph' })).toMatchObject({ repo: 'models', ref: 'feature/graph' });
  });
  it.each([
    ['http://github.com/example/models', 'model.py'],
    ['https://github.com.evil.test/example/models', 'model.py'],
    ['https://user:secret@github.com/example/models', 'model.py'],
    ['https://github.com/example/models/blob/main/model.py', 'model.py'],
    ['https://github.com/example/models', '../model.py'],
    ['https://github.com/example/models', '/tmp/model.py'],
    ['https://github.com/example/models', 'src/../../model.py'],
    ['https://github.com/example/models', 'src\\model.py'],
    ['https://github.com/example/models', 'src/%2e%2e/model.py'],
    ['https://github.com/example/models', 'src/model.py?token=secret'],
    ['https://github.com/example/models', 'model.pkl'],
  ])('rejects an invalid or unsafe input: %s %s', (repoUrl, modelPath) => {
    expect(() => validateRepositoryInput({ repoUrl, modelPath })).toThrow(SourceError);
  });
  it('pins a default branch to a SHA before fetching raw code', async () => {
    const mock = vi.fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ default_branch: 'main' })))
      .mockResolvedValueOnce(new Response(JSON.stringify({ sha })))
      .mockResolvedValueOnce(new Response(basic));
    vi.stubGlobal('fetch', mock);
    const result = await fetchSource({ repoUrl: 'https://github.com/example/models', modelPath: 'src/model.py' });
    expect(result).toMatchObject({ commitSha: sha, code: basic, ref: 'main' });
    expect(mock.mock.calls[2][0]).toBe(`https://raw.githubusercontent.com/example/models/${sha}/src/model.py`);
    expect(mock.mock.calls.every(call => call[1].redirect === 'error')).toBe(true);
  });
  it('encodes a requested ref and surfaces a missing file', async () => {
    const mock = vi.fn().mockResolvedValueOnce(new Response(JSON.stringify({ sha }))).mockResolvedValueOnce(new Response('', { status: 404 }));
    vi.stubGlobal('fetch', mock);
    await expect(fetchSource({ repoUrl: 'https://github.com/example/models', modelPath: 'missing.py', ref: 'feature/graph' })).rejects.toMatchObject({ statusCode: 404 });
    expect(mock.mock.calls[0][0]).toContain('feature%2Fgraph');
  });
  it('limits source bytes even when content-length is absent', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValueOnce(new Response(JSON.stringify({ sha }))).mockResolvedValueOnce(new Response('x'.repeat(123_000))));
    await expect(fetchSource({ repoUrl: 'https://github.com/example/models', modelPath: 'model.py', ref: 'main' })).rejects.toMatchObject({ statusCode: 413 });
  });
});

describe('non-executing Python AST inspection', () => {
  it('parses source without importing dependencies or running top-level code', async () => {
    const analysis = await analyzeSource(source(basic));
    expect(analysis.classes[0].name).toBe('Model');
    expect(analysis.symbols).toContainEqual(expect.objectContaining({ name: 'self.projection', kind: 'module' }));
    const graph = buildStaticArchitecture(source(basic), analysis);
    const a = graph.nodes.find(node => node.label === 'a')!;
    const independent = graph.nodes.find(node => node.label === 'independent')!;
    const b = graph.nodes.find(node => node.label === 'b')!;
    expect(a.kind).toBe('linear');
    expect(graph.edges).toContainEqual(expect.objectContaining({ source: a.id, target: b.id }));
    expect(graph.edges.some(edge => edge.source === independent.id && edge.target === b.id)).toBe(false);
    expect(graph.nodes.every(node => node.shape === null && node.sourceLines.every(line => line >= 1 && line <= source(basic).lineCount))).toBe(true);
  });
  it('uses variable versions and method scopes instead of connecting lexical neighbors', async () => {
    const code = `class Model:\n    def forward(self, x):\n        a = x + 1\n        a = a * 2\n        return a\n    def predict(self, x):\n        a = x - 1\n        return a\n`;
    const analysis = await analyzeSource(source(code));
    const graph = buildStaticArchitecture(source(code), analysis);
    expect(new Set(graph.nodes.map(node => node.stream)).size).toBe(2);
    expect(graph.edges.every(edge => edge.source.split(':')[0] === edge.target.split(':')[0])).toBe(true);
    const assignments = graph.nodes.filter(node => node.label === 'a' && node.stream === 'Model.forward');
    expect(graph.edges).toContainEqual(expect.objectContaining({ source: assignments[0].id, target: assignments[1].id }));
  });
  it('preserves a propagation loop as a structural block with an explicit limitation', async () => {
    const code = `class LightGCN:\n    def forward(self):\n        h = self.embedding.weight\n        for layer in range(self.layers):\n            h = torch.sparse.mm(self.adj, h)\n        return h\n`;
    const analysis = await analyzeSource(source(code));
    expect(analysis.forwardOperations.find(op => op.label.startsWith('Loop'))).toMatchObject({ kind: 'propagation', line: 4, endLine: 5 });
    const graph = buildStaticArchitecture(source(code), analysis);
    expect(graph.limitations.some(value => value.includes('loop'))).toBe(true);
    expect(graph.nodes).toHaveLength(3);
    expect(graph.edges).toHaveLength(2);
  });
  it('tracks a list mutated inside a propagation loop', async () => {
    const code = `class LightGCN:\n    def forward(self):\n        h = self.embedding.weight\n        embs = [h]\n        for layer in range(self.layers):\n            h = torch.sparse.mm(self.adj, h)\n            embs.append(h)\n        result = torch.stack(embs).mean(1)\n        return result\n`;
    const doc = source(code);
    const graph = buildStaticArchitecture(doc, await analyzeSource(doc));
    const loop = graph.nodes.find(node => node.label.startsWith('Loop'))!;
    const result = graph.nodes.find(node => node.label === 'result')!;
    expect(graph.edges).toContainEqual(expect.objectContaining({ source: loop.id, target: result.id }));
  });
  it('supports method docstrings and control blocks on the installed Python runtime', async () => {
    const doc = source(`class Model:\n    def forward(self, x):\n        \"\"\"A normal torch forward docstring.\"\"\"\n        if self.enabled:\n            x = F.relu(x)\n        return x\n`);
    const analysis = await analyzeSource(doc);
    expect(analysis.forwardOperations.some(op => op.label.startsWith('Control block'))).toBe(true);
    expect(analysis.warnings.some(warning => warning.includes('control statement'))).toBe(true);
  });
  it('classifies call operations independently from embedding variable names', async () => {
    const doc = source(`class Model:\n    def forward(self, all_embeddings):\n        for layer in range(2):\n            all_embeddings = torch.sparse.mm(self.adj, all_embeddings)\n        pooled_embeddings = torch.mean(all_embeddings, dim=1)\n        scores = torch.matmul(pooled_embeddings, pooled_embeddings.T)\n        return scores\n`);
    const analysis = await analyzeSource(doc);
    expect(analysis.forwardOperations.find(op => op.label.startsWith('Loop'))?.kind).toBe('propagation');
    expect(analysis.forwardOperations.find(op => op.label === 'pooled_embeddings')?.kind).toBe('aggregation');
    expect(analysis.forwardOperations.find(op => op.label === 'scores')?.kind).toBe('scoring');
    expect(buildStaticArchitecture(doc, analysis).nodes.find(node => node.label.startsWith('Loop'))?.sourceLines).toEqual([3, 4]);
  });
  it('includes observed constructor components with class-scoped call kinds', async () => {
    const doc = source(`class Model:\n    def __init__(self):\n        self.layer = nn.Linear(4, 8)\n    def forward(self, x):\n        h = self.layer(x)\n        return h\nclass Other:\n    def __init__(self):\n        self.layer = nn.ReLU()\n    def forward(self, x):\n        h = self.layer(x)\n        return h\n`);
    const graph = buildStaticArchitecture(doc, await analyzeSource(doc));
    const h = graph.nodes.find(node => node.label === 'h' && node.stream === 'Model.forward')!;
    const declaration = graph.nodes.find(node => node.label === 'self.layer' && node.stream === 'Model.forward')!;
    expect(h.kind).toBe('linear');
    expect(declaration.sourceLines).toEqual([3]);
    expect(graph.edges).toContainEqual(expect.objectContaining({ source: declaration.id, target: h.id }));
    expect(graph.nodes.find(node => node.label === 'h' && node.stream === 'Other.forward')?.kind).toBe('activation');
  });
  it('prioritizes a complete primary forward over an earlier large helper', async () => {
    const helper = Array.from({ length: 35 }, (_, i) => `        x = x + ${i}`).join('\n');
    const doc = source(`class Model:\n    def get_embedding(self, x):\n${helper}\n        return x\n    def forward(self, x):\n        y = F.relu(x)\n        return y\n`);
    const graph = buildStaticArchitecture(doc, await analyzeSource(doc));
    expect(graph.nodes.filter(node => node.stream === 'Model.forward').map(node => node.label)).toEqual(['x', 'y', 'Return']);
    expect(graph.nodes.find(node => node.stream === 'Model.get_embedding')?.id).toContain(':summary');
    expect(graph.nodes.length).toBeLessThanOrEqual(32);
  });
  it('returns a source location for malformed Python', async () => {
    await expect(analyzeSource(source('def forward(:\n    pass'))).rejects.toMatchObject({ statusCode: 422, message: expect.stringContaining('L1') });
  });
  it('handles a source file without a forward method', async () => {
    const doc = source('class Configuration:\n    def __init__(self):\n        self.width = 32\n');
    const analysis = await analyzeSource(doc);
    const graph = buildStaticArchitecture(doc, analysis);
    expect(graph.nodes[0]).toMatchObject({ label: 'self.width', sourceLines: [3], shape: null });
    expect(graph.mode).toBe('static');
  });
});
