import type { Architecture, ArchitectureEdge, ArchitectureNode, ModelProject, SourceOperation } from './types';

export interface ReturnConsumer { method: string; caller: string; line: number; values: string[]; conditional: boolean; consumerId: string }
export interface ModelFlow {
  entry: string;
  architecture: Architecture;
  returns: ReturnConsumer[];
  cachedStates: { name: string; producer: string; consumer: string }[];
  audit: { inputId: string; outputId: string; disconnected: string[]; excluded: number; cycles: boolean };
}
const scopeOf = (operation: SourceOperation) => operation.id.split(':')[0];
const variable = (token: string) => token.split('::').slice(1).join('::').replace(/@[^@]*$/, '');
const classOf = (scope: string) => scope.split('.')[0];

/** Entry points are different tasks, never concatenated into a single fake execution. */
export function modelFlowEntries(project: ModelProject): string[] {
  if ((project.staticAnalysis.version || 0) < 2) return [];
  const primary = project.staticAnalysis.classes[0]?.name;
  const scopes = [...new Set(project.staticAnalysis.forwardOperations.map(scopeOf))];
  const rank = ['full_sort_predict', 'predict', 'forward', 'calculate_loss', 'encode', 'compute', 'computer'];
  return scopes.filter(scope => (!primary || classOf(scope) === primary) && rank.includes(scope.split('.').at(-1)!) && project.staticAnalysis.forwardOperations.some(op => scopeOf(op) === scope && (op.kind === 'output' || !!op.returnSites?.length)))
    .sort((a, b) => rank.indexOf(a.split('.').at(-1)!) - rank.indexOf(b.split('.').at(-1)!));
}

/** Instantiate call sites separately, bind arguments and route returns back to their consumers. */
export function buildModelFlow(project: ModelProject, entry = modelFlowEntries(project)[0]): ModelFlow | null {
  if (!entry || !modelFlowEntries(project).includes(entry)) return null;
  const analysis = project.staticAnalysis, source = project.source.code.split('\n');
  const groups = new Map<string, SourceOperation[]>();
  for (const op of analysis.forwardOperations) groups.set(scopeOf(op), [...groups.get(scopeOf(op)) || [], op]);
  const nodes: ArchitectureNode[] = [], edges: ArchitectureEdge[] = [], returns: ReturnConsumer[] = [];
  const cachedStates: ModelFlow['cachedStates'] = [];
  let serial = 0;
  const id = (suffix: string) => `flow:${entry}:${serial++}:${suffix}`;
  const lineRange = (op: SourceOperation) => Array.from({ length: Math.min(30, op.kind === 'input' ? 1 : op.endLine - op.line + 1) }, (_, i) => op.line + i).filter(line => line <= source.length);
  const edge = (from: string, to: string, label: string, kind: ArchitectureEdge['kind'] = 'data') => {
    if (from !== to && !edges.some(edge => edge.source === from && edge.target === to && edge.label === label)) edges.push({ source: from, target: to, label, kind });
  };
  const classAt = (line: number) => analysis.classes.filter(item => item.line <= line).at(-1)?.name;
  const stateCache = new Map<string, Map<string, string>>();
  const stateWriters = (scope: string, name: string) => analysis.forwardOperations.filter(op => classOf(scopeOf(op)) === classOf(scope) && scopeOf(op) !== scope && op.writes?.includes(name));

  function instantiate(scope: string, bindings: Map<string, string[]>, path: string, stack: string[], root = false): { results: string[]; values: Map<string, string>; writes: Map<string, string> } {
    const operations = groups.get(scope) || [], values = new Map<string, string>(), local = new Map<string, string>(), externals = new Map<string, string>(), writes = new Map<string, string>(), branchResults: string[] = [];
    for (const op of operations) {
      const nodeId = id(op.id), returned = op.kind === 'output';
      local.set(op.id, nodeId);
      if (op.output) values.set(op.output, nodeId);
      for (const name of op.writes || []) writes.set(name, nodeId);
      nodes.push({ id: nodeId, sourceOperationId: op.id, stream: scope, callPath: path,
        label: returned ? root ? `Output · ${(op.returns || [op.expression.replace(/^return\s*/, '')]).join(', ')}` : `${scope.split('.').at(-1)} result` : op.label,
        kind: returned ? root ? 'output' : 'operation' : op.kind === 'input' && !root ? 'operation' : op.kind,
        flowRole: returned ? root ? 'output' : 'return' : op.kind === 'input' ? root ? 'input' : 'argument' : undefined,
        description: returned ? root ? `Final return from ${scope}. A tuple is one logical output containing its source-declared members.` : `Returned by ${scope} to its caller at ${path}.` : `Source operation in ${scope} (L${op.line}).`,
        details: op.expression, sourceLines: lineRange(op), shape: null });
      for (const site of op.returnSites || []) {
        const branchId = id(`${op.id}-return-L${site.line}`);
        nodes.push({ id: branchId, stream: scope, callPath: path, label: `${scope.split('.').at(-1)} result`, kind: 'operation', flowRole: 'return',
          description: `Conditional return from ${scope}. The branch condition is unresolved.`, sourceLines: Array.from({ length: site.endLine - site.line + 1 }, (_, i) => site.line + i), details: site.expression, shape: null });
        branchResults.push(branchId); edge(nodeId, branchId, 'conditional return alternative', 'return');
      }
    }
    function dependency(token: string, consumer: SourceOperation): string | undefined {
      const known = values.get(token); if (known) return known;
      const name = variable(token); if (!name || /^(?:torch|F|nn|np|sp|range|len|enumerate|zip)(?:\.|$)/.test(name) || consumer.callables?.includes(name)) return;
      if (consumer.writes?.includes(name)) return; // produced inside the summarized source block
      // Methods and member functions are call syntax, not independent tensor inputs.
      if (/\.(?:append|extend|size|shape|dim|t|transpose|mean|sum|to)$/.test(name) || analysis.methods.some(method => method.name === `${classOf(scope)}.${name.replace(/^self\./, '')}`)) return;
      const cached = externals.get(name); if (cached) return cached;
      const writers = name.startsWith('self.') ? stateWriters(scope, name) : [];
      const writerScopes = [...new Set(writers.map(scopeOf))];
      // Cached model state is a prerequisite from an earlier invocation, not a new call.
      if (writerScopes.length === 1 && !stack.includes(writerScopes[0]) && !writers.some(op => op.kind === 'input')) {
        const writerScope = writerScopes[0], cacheKey = `${classOf(scope)}:${writerScope}:${path.split('/')[0]}`;
        let outputs = stateCache.get(cacheKey);
        if (!outputs && nodes.length < 400) {
          const instance = instantiate(writerScope, new Map(), `${path}/cached ${name}`, [...stack, writerScope]);
          outputs = instance.writes; stateCache.set(cacheKey, outputs);
        }
        const producer = outputs?.get(name);
        if (producer) {
          externals.set(name, producer);
          cachedStates.push({ name, producer: writerScope, consumer: scope });
          return producer;
        }
      }
      const symbol = analysis.symbols.filter(symbol => classAt(symbol.line) === classOf(scope) && (name === symbol.name || name.startsWith(`${symbol.name}.`))).sort((a, b) => b.name.length - a.name.length)[0];
      const nodeId = id(`state-${name}`);
      const stateName = symbol?.name || name;
      nodes.push({ id: nodeId, label: stateName, kind: /embedding/i.test(stateName) ? 'embedding' : 'input', flowRole: 'state', stream: scope, callPath: path,
        description: symbol ? `Model state declared at L${symbol.line}, read by ${scope}.` : `External input or model state read by ${scope}; its producer is outside this source flow.`,
        details: symbol ? `${symbol.name} = ${symbol.expression}` : stateName, sourceLines: [symbol?.line || consumer.line], shape: null });
      externals.set(name, nodeId); return nodeId;
    }
    for (const op of operations) {
      const to = local.get(op.id)!;
      if (op.kind === 'input') {
        const name = op.writes?.[0] || op.label;
        for (const from of bindings.get(name) || []) edge(from, to, name, 'argument');
      }
      for (const token of op.inputs) {
        const from = dependency(token, op); if (from) {
          const name = variable(token);
          const state = cachedStates.some(state => state.name === name && state.consumer === scope);
          edge(from, to, state ? `cached ${name} · earlier ${cachedStates.find(state => state.name === name && state.consumer === scope)!.producer}` : name, state ? 'state' : 'data');
        }
      }
      const callResults = new Map<string, string[]>();
      const nestedKeys = new Set((op.calls || []).flatMap(call => call.arguments.flatMap(argument => argument.calls || [])));
      for (const call of [...op.calls || []].sort((a, b) => a.expression.length - b.expression.length)) {
        if (stack.includes(call.target) || nodes.length >= 400 || !groups.has(call.target)) continue;
        const bound = new Map<string, string[]>();
        for (const argument of call.arguments) {
          const nested = (argument.calls || []).flatMap(key => callResults.get(key) || []);
          const directNested = (op.calls || []).some(inner => inner.expression === argument.expression && inner.key && argument.calls?.includes(inner.key));
          const producers = [...nested, ...(directNested ? [] : argument.inputs.map(token => dependency(token, op)).filter((value): value is string => !!value))];
          if (producers.length) bound.set(argument.parameter, [...new Set(producers)]);
        }
        const callPath = `${path}/${call.conditional ? '[conditional] ' : ''}${call.expression} @L${call.line}`;
        let instance: { results: string[] };
        if (call.conditional) {
          // Keep unresolved branch modules compact in the overview; each call still has its own result and bindings.
          const method = analysis.methods.find(method => method.name === call.target);
          const nodeId = id(`${call.target}-conditional-result`);
          nodes.push({ id: nodeId, label: `${call.expression.split('(')[0]} result`, kind: 'operation', flowRole: 'return', collapsed: true, stream: call.target, callPath,
            sourceLines: [method?.line || call.line], details: method ? source.slice(method.line - 1, method.endLine).join('\n').slice(0, 1800) : call.expression, shape: null,
            description: `Conditional local call to ${call.target}. Its method body is collapsed here; inspect source method details for its internal operations. No runtime branch is selected.` });
          for (const [parameter, producers] of bound) for (const producer of producers) edge(producer, nodeId, parameter, 'argument');
          instance = { results: [nodeId] };
        } else instance = instantiate(call.target, bound, callPath, [...stack, call.target]);
        if (instance.results.length) {
          if (call.key) callResults.set(call.key, instance.results);
          for (const from of instance.results) {
            if (!call.key || !nestedKeys.has(call.key)) edge(from, to, `${call.target} returns to ${scope} · L${call.line}${call.conditional ? ' · conditional' : ''}`, 'return');
            const result = nodes.find(node => node.id === from)!; result.returnTo = `${scope} · L${call.line}: ${call.expression}`;
          }
          const resultOps = groups.get(call.target) || [];
          returns.push({ method: call.target, caller: scope, line: call.line, values: resultOps.flatMap(op => op.kind === 'output' ? op.returns || [op.expression.replace(/^return\s*/, '')] : (op.returnSites || []).flatMap(site => site.values)), conditional: call.conditional, consumerId: to });
          const resultNode = nodes.find(node => node.id === to)!;
          if (op.kind !== 'output' && (!call.key || !nestedKeys.has(call.key))) resultNode.flowRole = 'result';
        }
      }
    }
    return { results: [...operations.filter(op => op.kind === 'output').map(op => local.get(op.id)!), ...branchResults], values, writes };
  }
  const instance = instantiate(entry, new Map(), entry, [entry], true);
  if (!instance.results.length) return null;
  let outputId = instance.results[0];
  if (instance.results.length === 1) {
    const output = nodes.find(node => node.id === outputId)!;
    output.kind = 'output'; output.flowRole = 'output';
    if (!output.label.startsWith('Output')) output.label = `Output · ${output.details.replace(/^return\s*/, '')}`;
  }
  if (instance.results.length > 1) {
    outputId = id('output');
    const branchNodes = nodes.filter(node => instance.results.includes(node.id));
    branchNodes.forEach(node => { node.kind = 'operation'; node.flowRole = 'return'; node.label = 'Return branch'; });
    nodes.push({ id: outputId, label: 'Output', kind: 'output', flowRole: 'output', stream: entry, description: 'One logical output boundary for the source-declared return alternatives. Runtime branch selection is unresolved.', sourceLines: [...new Set(branchNodes.flatMap(node => node.sourceLines))], details: branchNodes.map(node => node.details).join('\n'), shape: null });
    for (const branch of instance.results) edge(branch, outputId, 'return alternative', 'return');
  }
  const beforePruning = nodes.length;
  const contributing = new Set<string>();
  function ancestors(nodeId: string) { if (contributing.has(nodeId)) return; contributing.add(nodeId); edges.filter(edge => edge.target === nodeId).forEach(edge => ancestors(edge.source)); }
  ancestors(outputId);
  const retained = nodes.filter(node => contributing.has(node.id));
  const retainedEdges = edges.filter(edge => contributing.has(edge.source) && contributing.has(edge.target));
  const inputId = id('inputs'), entryMethod = analysis.methods.find(method => method.name === entry);
  const leaves = retained.filter(node => !retainedEdges.some(edge => edge.target === node.id));
  retained.unshift({ id: inputId, label: 'Model inputs', kind: 'input', flowRole: 'entry', stream: entry, sourceLines: [entryMethod?.line || retained[0].sourceLines[0]], details: `${entry} · inputs and model state`, shape: null,
    description: `Input boundary for ${entry}: method arguments, declared parameters, cached state prerequisites and unresolved external inputs.` });
  for (const leaf of leaves) retainedEdges.push({ source: inputId, target: leaf.id, label: leaf.flowRole === 'input' || leaf.flowRole === 'argument' ? 'method input' : 'model state / source prerequisite', kind: leaf.flowRole === 'input' ? 'argument' : 'state' });
  const audit = auditModelFlow(retained, retainedEdges, inputId, outputId);
  const excluded = beforePruning - retained.length + 1;
  return { entry, architecture: { title: project.architecture.title, summary: `${entry} from inputs and model state to its final return. Local calls bind arguments and return to their actual consumers.`, nodes: retained, edges: retainedEdges, mode: 'static', limitations: [
    'Source-level data dependencies and local call/return links, not a runtime execution trace.',
    'Cached-state edges denote an earlier invocation; they do not imply that prediction calls forward.',
    'Runtime conditions, loops, imported calls and external parameter values remain unresolved.',
    ...analysis.warnings,
  ] }, returns: returns.filter(usage => contributing.has(usage.consumerId)), cachedStates: cachedStates.filter((state, index, list) => list.findIndex(other => other.name === state.name && other.producer === state.producer && other.consumer === state.consumer) === index),
    audit: { inputId, outputId, ...audit, excluded } };
}

export function auditModelFlow(nodes: ArchitectureNode[], edges: ArchitectureEdge[], inputId: string, outputId: string) {
  const fromInput = new Set<string>(), toOutput = new Set<string>(), visiting = new Set<string>(), visited = new Set<string>();
  function walk(id: string, reverse: boolean, found: Set<string>) { if (found.has(id)) return; found.add(id); for (const edge of edges.filter(edge => (reverse ? edge.target : edge.source) === id)) walk(reverse ? edge.source : edge.target, reverse, found); }
  walk(inputId, false, fromInput); walk(outputId, true, toOutput);
  let cycles = false;
  function cycle(id: string) { if (visiting.has(id)) { cycles = true; return; } if (visited.has(id)) return; visiting.add(id); for (const edge of edges.filter(edge => edge.source === id)) cycle(edge.target); visiting.delete(id); visited.add(id); }
  nodes.forEach(node => cycle(node.id));
  return { disconnected: nodes.filter(node => !fromInput.has(node.id) || !toOutput.has(node.id)).map(node => node.id), cycles };
}
