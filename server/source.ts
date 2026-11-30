import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import type { Architecture, ArchitectureEdge, ArchitectureNode, RepositoryInput, SourceDocument, StaticAnalysis } from '../src/core/types';
import { neuralFamily } from '../src/core/neuralFlow';

const SOURCE_LIMIT = 120 * 1024;
const MAX_LINES = 5000;
export class SourceError extends Error {
  constructor(message: string, public statusCode = 400) { super(message); this.name = 'SourceError'; }
}

/** Accept a repo, never an arbitrary fetch target or a local filename. */
export function validateRepositoryInput(input: RepositoryInput) {
  if (!input || typeof input.repoUrl !== 'string' || typeof input.modelPath !== 'string') {
    throw new SourceError('Enter a repository URL and model .py path.');
  }
  let url: URL;
  try { url = new URL(input.repoUrl.trim()); } catch { throw new SourceError('Enter a valid GitHub repository URL.'); }
  if (url.protocol !== 'https:' || url.hostname !== 'github.com' || url.port || url.username || url.password || url.search || url.hash) {
    throw new SourceError('Only public GitHub repositories at https://github.com/owner/repository are supported.');
  }
  const parts = url.pathname.replace(/\/+$/, '').split('/').filter(Boolean);
  if (parts.length !== 2 || !/^[A-Za-z0-9-]+$/.test(parts[0]) || !/^[A-Za-z0-9_.-]+$/.test(parts[1])) {
    throw new SourceError('Enter a GitHub repository root URL, rather than a file URL.');
  }
  const owner = parts[0];
  const repo = parts[1].replace(/\.git$/, '');
  if (!repo || repo === '.' || repo === '..') throw new SourceError('The repository name is invalid.');
  const modelPath = input.modelPath.trim();
  const segments = modelPath.split('/');
  if (modelPath.length > 500 || !modelPath.endsWith('.py') || modelPath.startsWith('/') || modelPath.includes('\\') ||
      segments.some(p => !p || p === '.' || p === '..') || /[\u0000-\u001f\u007f?#%]/.test(modelPath)) {
    throw new SourceError('The model must be a repository-relative .py path, such as src/models/lightgcn.py.');
  }
  if (input.ref !== undefined && typeof input.ref !== 'string') throw new SourceError('The ref must be a branch, tag, or commit string.');
  const ref = input.ref?.trim() || undefined;
  if (ref && (ref.length > 200 || /[\s\u0000-\u001f\u007f~^:?*\[\\]/.test(ref) || ref.includes('..') || ref.includes('@{'))) {
    throw new SourceError('The branch, tag, or commit ref is invalid.');
  }
  return { owner, repo, modelPath, ref, repoUrl: `https://github.com/${owner}/${repo}` };
}

async function readBounded(response: Response, limit: number): Promise<string> {
  const length = Number(response.headers.get('content-length') || 0);
  if (length > limit) throw new SourceError('The model file is too large. Select a Python file no larger than 120KB.', 413);
  if (!response.body) return '';
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > limit) {
        await reader.cancel();
        throw new SourceError('The model file is too large. Select a Python file no larger than 120KB.', 413);
      }
      chunks.push(value);
    }
  } finally { reader.releaseLock(); }
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.byteLength; }
  return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
}

async function githubGet(url: string, label: string, limit = SOURCE_LIMIT): Promise<string> {
  try {
    const response = await fetch(url, {
      headers: { Accept: 'application/vnd.github+json', 'User-Agent': 'Auto-Visualization-Local-Visualizer' },
      redirect: 'error', signal: AbortSignal.timeout(15_000),
    });
    if (response.status === 404) throw new SourceError(`Could not find the ${label}. Check the public repository, ref, case, and file path.`, 404);
    if (response.status === 403 || response.status === 429) throw new SourceError('The GitHub API rate limit has been reached. Try again later.', 429);
    if (!response.ok) throw new SourceError(`Could not fetch the ${label} from GitHub (HTTP ${response.status}).`, 502);
    return await readBounded(response, limit);
  } catch (error) {
    if (error instanceof SourceError) throw error;
    if (error instanceof Error && (error.name === 'TimeoutError' || error.name === 'AbortError')) {
      throw new SourceError('The GitHub request timed out. Check the network and try again.', 504);
    }
    throw new SourceError(`Could not fetch the ${label} from GitHub. Check the network connection and UTF-8 file encoding.`, 502);
  }
}

export async function fetchSource(input: RepositoryInput): Promise<SourceDocument> {
  const valid = validateRepositoryInput(input);
  const api = `https://api.github.com/repos/${valid.owner}/${valid.repo}`;
  let ref = valid.ref;
  if (!ref) {
    const metadata = JSON.parse(await githubGet(api, 'repository', 256 * 1024)) as { default_branch?: string };
    if (!metadata.default_branch || typeof metadata.default_branch !== 'string') throw new SourceError('Could not determine the default repository branch.', 502);
    ref = metadata.default_branch;
  }
  const commit = JSON.parse(await githubGet(`${api}/commits/${encodeURIComponent(ref)}`, 'commit', 2 * 1024 * 1024)) as { sha?: string };
  if (!commit.sha || !/^[a-f0-9]{40,64}$/i.test(commit.sha)) throw new SourceError('Could not resolve the repository commit.', 502);
  const rawUrl = `https://raw.githubusercontent.com/${valid.owner}/${valid.repo}/${commit.sha}/${valid.modelPath.split('/').map(encodeURIComponent).join('/')}`;
  const code = (await githubGet(rawUrl, 'model file')).replace(/^\uFEFF/, '');
  const lineCount = code.split('\n').length;
  if (lineCount > MAX_LINES) throw new SourceError('Model files must contain no more than 5,000 lines.', 413);
  if (!code.trim()) throw new SourceError('The selected Python file is empty.', 422);
  return { repoUrl: valid.repoUrl, modelPath: valid.modelPath, ref, commitSha: commit.sha, rawUrl, code, lineCount };
}

export async function analyzeSource(source: SourceDocument): Promise<StaticAnalysis> {
  if (Buffer.byteLength(source.code, 'utf8') > SOURCE_LIMIT) throw new SourceError('The maximum analysis file size is 120KB.', 413);
  const script = fileURLToPath(new URL('./python_ast.py', import.meta.url));
  return new Promise((resolve, reject) => {
    const child = spawn(process.env.PYTHON_BIN || 'python3', ['-I', script], { stdio: ['pipe', 'pipe', 'pipe'] });
    let output = ''; let errors = ''; let settled = false;
    const finish = (error?: Error, value?: StaticAnalysis) => {
      if (settled) return;
      settled = true; clearTimeout(timer);
      if (error) reject(error); else resolve(value!);
    };
    const timer = setTimeout(() => { child.kill(); finish(new SourceError('Python static analysis timed out.', 504)); }, 20_000);
    child.on('error', () => finish(new SourceError('Could not start Python 3. Install python3 or set PYTHON_BIN.', 500)));
    child.stdout.on('data', data => {
      output += data;
      if (output.length > 2 * 1024 * 1024) { child.kill(); finish(new SourceError('The static analysis result is too large.', 413)); }
    });
    child.stderr.on('data', data => { errors += data; });
    child.on('close', code => {
      if (settled) return;
      try {
        const parsed = JSON.parse(output) as StaticAnalysis & { error?: string };
        if (parsed.error) return finish(new SourceError(parsed.error, 422));
        if (code !== 0) return finish(new SourceError('Static analysis of the Python file failed.', 422));
        if (!Array.isArray(parsed.forwardOperations) || !Array.isArray(parsed.symbols)) throw new Error('Invalid parser result');
        finish(undefined, parsed);
      } catch { finish(new SourceError(errors.includes('SyntaxError') ? 'The Python file has a syntax error.' : 'Could not analyze the Python file.', 422)); }
    });
    child.stdin.on('error', () => { /* An early parser exit is handled by close. */ });
    child.stdin.end(source.code);
  });
}

/** Variables in AST operations are scoped/versioned tokens; dependencies never rely on display order. */
export function buildStaticArchitecture(source: SourceDocument, analysis: StaticAnalysis): Architecture {
  const nodes: ArchitectureNode[] = [];
  const edges: ArchitectureEdge[] = [];
  const producers = new Map<string, string>();
  const operationBudget = 28;
  const declarationBudget = 4;
  const groups = new Map<string, typeof analysis.forwardOperations>();
  for (const operation of analysis.forwardOperations) {
    const scope = operation.id.split(':')[0];
    groups.set(scope, [...(groups.get(scope) || []), operation]);
  }
  // Keep complete forward methods before prediction/helper methods. If a group does
  // not fit, show a method summary instead of a misleading partial method prefix.
  const orderedGroups = [...groups].sort(([a], [b]) => Number(b.endsWith('.forward')) - Number(a.endsWith('.forward')));
  const selected: typeof analysis.forwardOperations = [];
  const summaries: ArchitectureNode[] = [];
  const selectionWarnings: string[] = [];
  let budget = operationBudget;
  for (const [index, [scope, group]] of orderedGroups.entries()) {
    const reserve = Math.min(orderedGroups.length - index - 1, Math.max(0, budget - 1));
    if (group.length <= budget - reserve) {
      selected.push(...group);
      budget -= group.length;
    } else if (budget > 0) {
      summaries.push({ id: `${scope}:summary`, label: `${scope.split('.').pop()} · ${group.length} operations`,
        kind: 'operation', stream: scope,
        description: `This method’s ${group.length} static operations are grouped into one block to fit the display limit. Inspect the source for its complete implementation.`,
        sourceLines: [...new Set(group.flatMap(operation => [operation.line, operation.endLine]))].sort((a, b) => a - b).slice(0, 30),
        details: group.map(operation => operation.expression).join('\n').slice(0, 1800), shape: null });
      budget -= 1;
      selectionWarnings.push(`The ${group.length} operations in ${scope} are grouped into a summary block to fit the display limit.`);
    } else {
      selectionWarnings.push(`The ${scope} method is omitted to fit the display limit.`);
    }
  }
  const includedIds = new Set(selected.map(operation => operation.id));
  const declarations = new Map<string, string>();
  const sourceLines = (line: number, endLine: number) => Array.from({ length: Math.min(30, Math.max(1, endLine - line + 1)) }, (_, i) => line + i).filter(value => value <= source.lineCount);
  const classAt = (line: number) => [...analysis.classes].filter(item => item.line <= line).sort((a, b) => b.line - a.line)[0]?.name;
  for (const operation of selected) {
    const scope = operation.id.split(':')[0];
    nodes.push({
      id: operation.id, label: operation.label, kind: operation.kind,
      description: operation.kind === 'input' ? 'Input passed to this method. Runtime tensor values are unknown because the model was not executed.' :
        operation.kind === 'output' ? 'Return value declared in the source. Its runtime structure is not resolved.' :
          `Operation found in the Python AST (L${operation.line}${operation.endLine > operation.line ? `–${operation.endLine}` : ''}).`,
      sourceLines: sourceLines(operation.line, operation.kind === 'input' ? operation.line : operation.endLine), details: operation.expression, shape: null,
      stream: scope,
    });
    for (const dependency of operation.inputs) {
      let producer = producers.get(dependency);
      // Link constructor declarations only when their use is observed in this
      // method, and keep class scopes separate (helpers may reuse attribute names).
      if (!producer && dependency.endsWith('@external')) {
        const attribute = dependency.split('::').slice(1).join('::').replace(/@external$/, '');
        const symbol = analysis.symbols.find(item =>
          item.kind !== 'operation' && classAt(item.line) === scope.split('.')[0] &&
          (attribute === item.name || attribute.startsWith(`${item.name}.`) || attribute.startsWith(`${item.name}[`)));
        if (symbol) {
          const key = `${scope}::${symbol.name}`;
          producer = declarations.get(key);
          if (!producer && declarations.size < declarationBudget) {
            producer = `${scope}:declaration-${declarations.size}`;
            declarations.set(key, producer);
            const value = `${symbol.name} ${symbol.expression}`.toLowerCase();
            const kind = /embedding|parameterdict/.test(value) ? 'embedding' :
              /gcn|graph.?conv/.test(value) ? 'propagation' : /linear/.test(value) ? 'linear' :
                /norm/.test(value) ? 'normalization' : 'operation';
            nodes.push({ id: producer, label: symbol.name, kind, stream: scope, sourceLines: [symbol.line],
              description: 'Component declaration referenced by this method. Initialization code was not executed.',
              details: symbol.expression, shape: null });
          }
        }
      }
      if (producer && producer !== operation.id && (includedIds.has(producer) || [...declarations.values()].includes(producer)) && !edges.some(edge => edge.source === producer && edge.target === operation.id)) {
        edges.push({ source: producer, target: operation.id, label: dependency.split('@')[0].split('::').pop() });
      }
    }
    if (operation.output) producers.set(operation.output, operation.id);
  }
  nodes.push(...summaries);
  // Files without a forward-style method still expose constructor declarations with precise citations.
  if (!nodes.length) {
    for (const [index, symbol] of analysis.symbols.slice(0, 24).entries()) {
      nodes.push({ id: `declaration-${index}`, label: symbol.name, kind: /embedding/i.test(symbol.expression) ? 'embedding' : 'operation',
        description: 'Component found in the declarations. Its call flow could not be resolved from this file.',
        sourceLines: [symbol.line], details: symbol.expression, shape: null });
    }
  }
  if (!nodes.length) {
    const line = analysis.classes[0]?.line || 1;
    nodes.push({ id: 'source-file', label: source.modelPath.split('/').pop() || 'Python source', kind: 'operation',
      description: 'No supported forward operations were found. Inspect the source directly.', sourceLines: [line], details: source.code.split('\n')[line - 1] || '', shape: null });
  }
  const family = neuralFamily({ staticAnalysis: analysis });
  const className = family === 'resnet' ? 'ResNet' : family === 'transformer' ? 'Transformer' : analysis.classes[0]?.name || source.modelPath.split('/').pop()?.replace(/\.py$/, '') || 'Python model';
  return {
    title: className,
    summary: `Found ${analysis.classes.length} classes and ${analysis.methods.length} methods in the ${className} implementation. The graph shows static dependencies in the selected file.`,
    nodes, edges, mode: 'static',
    limitations: [...analysis.warnings, ...selectionWarnings,
      'This is a Python AST structure view. It is not a computation graph captured from model execution.',
      'Operation kinds are structural classifications based on call names. Inherited methods, external files, runtime control flow and tensor dimensions are unresolved.',
      'Only a static view was generated. Configure an LLM provider on the server to enable semantic explanations and research questions.'],
  };
}
