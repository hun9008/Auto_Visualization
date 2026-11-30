import type { ArchitectureEdge, ArchitectureNode, ModelProject, NeuralStep, TensorCellSelection, TensorSpec } from './types';
import { callArguments, splitArguments } from './tensors';
import { neuralFrames } from './neuralExecution';

export type ExecutionPhase = 'read' | 'select' | 'multiply' | 'accumulate' | 'write' | 'boundary' | 'complete';
export interface ExecutionCell {
  nodeId: string;
  row?: number;
  column?: number;
  depth?: number;
  role: 'input' | 'term' | 'output';
}
export interface ExecutionFrame {
  duration: number;
  nodeId: string;
  phase: ExecutionPhase;
  title: string;
  description: string;
  formula: string;
  expression: string;
  sourceLines: number[];
  operands: string[];
  highlights: ExecutionCell[];
  transfers: { from: ExecutionCell; to: ExecutionCell; label: string }[];
  note?: string;
  referenceExample?: string;
  operatorStep?: NeuralStep;
}
export interface ExecutionPlan { frames: ExecutionFrame[]; starts: Map<string, number> }

const rhs = (text: string) => text.trim().replace(/^return\s+/, '').replace(/^[\w.,\s\[\]'":]+\s*=(?!=)\s*/, '').trim();
const stripName = (text: string) => text.replace(/\s+/g, '');
const positionals = (args: string[]) => args.filter(arg => !/^\w+\s*=/.test(arg));
const keyword = (args: string[], name: string) => args.find(arg => new RegExp(`^${name}\\s*=`).test(arg))?.replace(/^[^=]+=\s*/, '');

/** Source procedure, not a Python interpreter. Unknown calls and control paths are boundaries. */
export function buildExecutionPlan(project: ModelProject, nodes: ArchitectureNode[], edges: ArchitectureEdge[], specs: TensorSpec[], picked: TensorCellSelection | null = null): ExecutionPlan {
  const frames: ExecutionFrame[] = [], starts = new Map<string, number>();
  const byId = new Map(specs.map(spec => [spec.nodeId, spec]));
  const source = project.source.code.split('\n');
  // Declarative model programs carry call order across helper methods. Other source
  // graphs use dependency order with line numbers to break independent ties.
  const ordered: ArchitectureNode[] = [], seen = new Set<string>(), visiting = new Set<string>();
  const nodeById = new Map(nodes.map(node => [node.id, node]));
  function visit(node: ArchitectureNode) {
    if (seen.has(node.id) || visiting.has(node.id)) return;
    visiting.add(node.id);
    for (const edge of edges.filter(edge => edge.target === node.id)) { const parent = nodeById.get(edge.source); if (parent) visit(parent); }
    visiting.delete(node.id); seen.add(node.id); ordered.push(node);
  }
  const hasCallOrder = nodes.every(node => node.executionOrder !== undefined);
  [...nodes].sort((a, b) => hasCallOrder ? a.executionOrder! - b.executionOrder! : (a.sourceLines[0] ?? Infinity) - (b.sourceLines[0] ?? Infinity)).forEach(visit);

  for (const node of ordered) {
    starts.set(node.id, frames.length);
    const spec = byId.get(node.id);
    if (!spec) continue;
    const incoming = edges.filter(edge => edge.target === node.id);
    if (node.neural || node.programSteps) { frames.push(...neuralFrames(node, incoming, picked)); continue; }
    const output: ExecutionCell = { nodeId: node.id, row: picked?.nodeId === node.id ? picked.row : 0, column: picked?.nodeId === node.id ? picked.column : 0, depth: picked?.nodeId === node.id ? picked.depth : 0, role: 'output' };
    function resolve(operand: string): string | undefined {
      const name = stripName(operand);
      // Prefer an edge's exact symbol: tuple aliases can share the same producer.
      const exact = incoming.find(edge => edge.label && stripName(edge.label) === name);
      if (exact) return exact.source;
      return incoming.find(edge => {
        const input = byId.get(edge.source);
        return input && (name === stripName(input.name) || name === stripName(nodeById.get(edge.source)?.label || ''));
      })?.source;
    }
    function input(operand: string, row?: number, column?: number, depth?: number): ExecutionCell | null {
      const nodeId = resolve(operand); return nodeId ? { nodeId, row, column, depth, role: 'input' } : null;
    }
    const cells = (...values: (ExecutionCell | null)[]) => values.filter((value): value is ExecutionCell => !!value);
    function add(phase: ExecutionPhase, title: string, formula: string, expression: string, lines: number[], operands: string[], highlights: ExecutionCell[], description: string, note?: string) {
      frames.push({ duration: phase === 'multiply' ? 850 : phase === 'boundary' ? 1300 : 1000, nodeId: node.id, phase, title, formula, expression, sourceLines: lines, operands, highlights,
        transfers: phase === 'multiply' || phase === 'write' || phase === 'accumulate' ? highlights.filter(cell => highlights.some(item => item.role === 'term') ? cell.role === 'term' : cell.role === 'input').map(from => ({ from, to: output, label: phase === 'multiply' ? '×' : phase === 'accumulate' ? 'Σ' : 'write' })) : [], description, note });
    }
    function boundary(expression: string, lines: number[], note: string) {
      add('boundary', 'Inspect source boundary', expression, expression, lines, incoming.map(edge => edge.label || byId.get(edge.source)?.name || edge.source), incoming.map(edge => ({ nodeId: edge.source, role: 'input' })), 'Inspect the exact source before following the next operation.', note);
    }
    function statement(expression: string, lines: number[], loopNote?: string, callDepth = 0) {
      const value = rhs(expression), r = output.row!, c = output.column!;
      const call = callArguments(value, /^(?:(?:torch|F|nn)\.)?[\w.]+\s*\(/);
      const args = call ? positionals(call.args) : [];
      const op = call?.name || '';
      const pureCall = call?.endIndex === value.length;
      const out = expression.startsWith('return ') ? 'return' : expression.match(/^([\w.]+)\s*=/)?.[1] || spec!.name;
      const write = (formula: string, operands: string[], highlights: ExecutionCell[], description: string) => add('write', 'Write output', formula, expression, lines, operands, [...highlights, output], description, loopNote);
      // Never pick a runtime branch, or pretend a composed expression is one primitive.
      if (/\bif\b|\belse\b/.test(value)) { boundary(expression, lines, 'The runtime condition is unresolved. Branches are shown as source structure; no branch has been chosen.'); return; }
      // Expand the source's embedding helper in place, inside the caller volume.
      // Restrict to a simple, locally declared body; inherited calls remain boundaries.
      if (pureCall && /^self\.(?:get_ego_embeddings|get_embedding)$/.test(op) && args.length === 0 && callDepth < 2) {
        const method = project.staticAnalysis.methods.find(method => method.name === `${node.stream?.split('.')[0]}.${op.slice(5)}`);
        if (method) {
          let docstring = '';
          const body = source.slice(method.line, method.endLine).flatMap((text, index) => {
            const line = text.trim();
            if (docstring) { if (line.includes(docstring)) docstring = ''; return []; }
            if (!line || line.startsWith('#')) return [];
            const quote = line.match(/^[rRuU]?("""|''')/);
            if (quote) { if (line.indexOf(quote[1], quote[0].length) < 0) docstring = quote[1]; return []; }
            return [{ text: line, line: method.line + index + 1 }];
          });
          if (body.length && body.length <= 12 && body.every(item => /^(?:return\s+|[\w.]+\s*=)/.test(item.text) && !/\b(?:if|else|for|while|try)\b/.test(item.text))) {
            add('read', 'Enter source embedding helper', expression, expression, lines, [], [{ nodeId: node.id, role: 'output' }], `Follow ${method.name} in the imported file, within this architecture volume.`, loopNote);
            body.forEach(item => statement(item.text, [item.line], loopNote, callDepth + 1));
            return;
          }
        }
      }
      const product = /^(?:torch\.(?:sparse\.mm|spmm|mm|matmul)|matmul|mm)$/.test(op) && args.length === 2 && pureCall;
      const linearCall = pureCall && args.length === 1 && /^self\.\w+$/.test(op) && project.staticAnalysis.symbols.find(symbol => symbol.name === op && /(?:nn\.)?Linear\s*\(/.test(symbol.expression) && project.staticAnalysis.classes.filter(item => item.line <= symbol.line).at(-1)?.name === node.stream?.split('.')[0]);
      if (product || linearCall) {
        const left = args[0], rightSource = linearCall ? `${op}.weight` : args[1];
        const transpose = !linearCall && /\.(?:t\(\s*\)|T)$|\.transpose\(\s*0\s*,\s*1\s*\)$/.test(rightSource);
        const right = transpose ? rightSource.replace(/\.(?:t\(\s*\)|T)$|\.transpose\(\s*0\s*,\s*1\s*\)$/, '') : rightSource;
        if (!/^[\w.]+$/.test(left) || !/^[\w.]+$/.test(right)) { boundary(expression, lines, 'A multiplication operand is a composed expression. Its inner call must be resolved before a cell-level replay is available.'); return; }
        const leftId = resolve(left), rightId = linearCall ? resolve(op) : resolve(right);
        const leftSpec = leftId ? byId.get(leftId) : undefined, rightSpec = rightId ? byId.get(rightId) : undefined;
        const inner = leftSpec?.axes.at(-1)?.size ?? (rightSpec?.axes[linearCall || transpose ? 1 : 0]?.size ?? null);
        const leftInner = leftSpec?.axes.at(-1)?.size, rightInner = rightSpec?.axes[linearCall || transpose ? 1 : 0]?.size;
        if (leftInner != null && rightInner != null && leftInner !== rightInner) { boundary(expression, lines, 'The source-declared inner dimensions do not match. A valid matrix product has not been established.'); return; }
        const rowCell = leftId ? { nodeId: leftId, row: r, role: 'input' as const } : null;
        const columnCell = rightId ? { nodeId: rightId, ...(linearCall || transpose ? { row: c } : { column: c }), role: 'input' as const } : null;
        const reads = cells(rowCell, columnCell);
        const rightTerm = (k: string) => `${right}[${linearCall || transpose ? `${c},${k}` : `${k},${c}`}]`;
        const sparse = /sparse|spmm/.test(op);
        let bias = false;
        if (linearCall) { const declaration = callArguments(linearCall.expression, /(?:nn\.)?Linear\s*\(/); bias = !declaration || keyword(declaration.args, 'bias') !== 'False' && positionals(declaration.args)[2] !== 'False'; }
        const formula = `${out}[${r},${c}] = Σₖ ${left}[${r},k] × ${rightTerm('k')}${bias ? ` + ${op}.bias[${c}]` : ''}`;
        add('select', sparse ? 'Select neighbors and feature' : 'Select row and column', formula, expression, lines, [left, rightSource], [...reads, output], sparse ? 'The sparse adjacency row selects contributing neighbors. Read their features from the previous layer, before writing the new layer.' : `Read row ${r} of the left input and ${linearCall || transpose ? `row ${c} of the stored weight / transposed input` : `column ${c} of the right input`}.`, loopNote);
        const shown = Math.min(3, inner ?? 3);
        for (let k = 0; k < shown; k++) {
          const a = leftId ? { nodeId: leftId, row: r, column: k, role: 'term' as const } : null;
          const b = rightId ? { nodeId: rightId, row: linearCall || transpose ? c : k, column: linearCall || transpose ? k : c, role: 'term' as const } : null;
          add('multiply', `Multiply term k = ${k}`, `${left}[${r},${k}] × ${rightTerm(String(k))}`, expression, lines, [left, rightSource], [...reads, ...cells(a, b), output], sparse ? 'This is a symbolic neighbor contribution. Sparsity and actual nonzero indices require runtime adjacency data.' : 'Multiply the matching pair of input elements. The highlighted output is still an accumulator.', loopNote);
          add('accumulate', `Accumulate term k = ${k}`, `s${k + 1} = ${k === 0 ? '0' : `s${k}`} + ${left}[${r},${k}] × ${rightTerm(String(k))}`, expression, lines, [left, rightSource], [...cells(a, b), output], 'Add this product to the same output element; do not overwrite the input tensor.', loopNote);
        }
        if (inner === null || inner > shown) add('accumulate', 'Continue across the inner dimension', `s = Σₖ₌₀…${inner === null ? 'K−1' : inner - 1} ${left}[${r},k] × ${rightTerm('k')}`, expression, lines, [left, rightSource], [...reads, output], inner === null ? 'K is unresolved in source. The three animated pairs illustrate the index rule; they do not establish K or runtime neighbor counts.' : `Continue through all ${inner} terms. The overview animates the first ${shown} pairs.`, loopNote);
        if (bias) add('accumulate', 'Add the source-declared bias', `${out}[${r},${c}] = s + ${op}.bias[${c}]`, expression, lines, [left, rightSource], [output], 'PyTorch Linear broadcasts one bias value across each output row.', loopNote);
        write(`${out}[${r},${c}] = s${bias ? ` + ${op}.bias[${c}]` : ''}`, [left, rightSource], reads, 'Finish the reduction, then write this output element. Apply the same index rule to the other output elements.');
        return;
      }
      if (/^(?:torch|F)\.softmax$|^softmax$/.test(op) && args[0] && args.length <= 2 && pureCall) {
        const operand = args[0], dim = keyword(call!.args, 'dim') || args[1];
        if (!dim) { boundary(expression, lines, 'The softmax dimension is not explicit in source. Axis selection depends on the API and input rank.'); return; }
        const id = resolve(operand), read: ExecutionCell[] = id ? [{ nodeId: id, ...(dim === '1' ? { row: r } : dim === '0' ? { column: c } : {}), role: 'input' }] : [];
        const stages = [ ['Select normalization axis', `m = max(${operand}, dim=${dim})`], ['Subtract maximum', `z = ${operand} − m`], ['Exponentiate', 'e = exp(z)'], ['Sum exponentials', `s = sum(e, dim=${dim})`], ['Normalize probabilities', `${out} = e / s`] ];
        stages.forEach(([title, formula], i) => add(i === 0 ? 'select' : 'accumulate', title, formula, expression, lines, [operand], [...read, output], 'A stable softmax subtracts the maximum and normalizes along the source-specified axis. Numerical kernel fusion is not represented.', loopNote));
        write(`${out} = exp(${operand} − m) / sum(exp(${operand} − m), dim=${dim})`, [operand], read, 'Each slice along this axis sums to one.'); return;
      }
      if (/^(?:torch\.)?(?:mean|sum)$|^[\w.]+\.(?:mean|sum)$/.test(op) && pureCall) {
        const method = !/^(?:torch\.)?(?:mean|sum)$/.test(op), operand = method ? op.replace(/\.(?:mean|sum)$/, '') : args[0];
        const dim = keyword(call!.args, 'dim') || args[method ? 0 : 1] || 'all axes', mean = /mean$/.test(op);
        if (!operand || !/^[\w.]+$/.test(operand)) { boundary(expression, lines, 'Resolve the composed reduction operand before following its element indices.'); return; }
        const id = resolve(operand), read: ExecutionCell[] = id ? [{ nodeId: id, ...(dim === '1' ? { row: r } : dim === '0' ? { column: c } : {}), role: 'input' }] : [];
        add('select', 'Select reduction axis', `reduce ${operand} along dim=${dim}`, expression, lines, [operand], [...read, output], 'Keep non-reduced indices fixed. Visit every contributing element along the specified axis.', loopNote);
        add('accumulate', 'Accumulate the reduction', `s = Σ ${operand} (dim=${dim})`, expression, lines, [operand], [...read, output], 'Accumulate the full slice before publishing its reduced value.', loopNote);
        if (mean) add('accumulate', 'Divide by the contributing count', `${out} = s / count(dim=${dim})`, expression, lines, [operand], [...read, output], 'For a stacked layer axis, this count includes every layer stored in the list, including the initial embedding if appended.', loopNote);
        write(`${out} = ${mean ? 'mean' : 'sum'}(${operand}, dim=${dim})`, [operand], read, 'Write the reduction result with the source-specified axis and keepdim behavior.'); return;
      }
      if (/^(?:torch\.)?(?:cat|concat|stack)$/.test(op) && args[0] && pureCall) {
        const operands = /^[[(]/.test(args[0]) ? splitArguments(args[0].slice(1, -1)) : [args[0]];
        const dim = keyword(call!.args, 'dim') || args[1] || '0', stack = /stack$/.test(op);
        const read = cells(...operands.map(name => input(name)));
        add('select', stack ? 'Insert a layer / collection axis' : 'Select concatenation axis', `${out} = ${stack ? 'stack' : 'cat'}(${args[0]}, dim=${dim})`, expression, lines, operands, [...read, output], stack ? 'Stack adds a new axis. The source collection determines its length.' : 'Concatenate along the specified existing axis; preserve all other axes.', loopNote);
        write(`${out} ← ${args[0]} along dim=${dim}`, operands, read, 'Transfer each source slice into its output position; no matrix multiplication is performed.'); return;
      }
      if (/^(?:torch|F)\.relu$|^relu$/.test(op) && args.length === 1 && /^[\w.]+$/.test(args[0]) && pureCall) {
        const operand = args[0], read = cells(input(operand, r, c));
        add('select', 'Read activation input', `${operand}[${r},${c}]`, expression, lines, [operand], [...read, output], 'Apply the activation independently to each input element.', loopNote);
        write(`${out}[${r},${c}] = max(0, ${operand}[${r},${c}])`, [operand], read, 'Keep a nonnegative value; replace a negative value with zero.'); return;
      }
      if (/^(?:F|torch\.nn\.functional)\.normalize$/.test(op) && args[0] && /^[\w.]+$/.test(args[0]) && pureCall) {
        const operand = args[0], p = keyword(call!.args, 'p') || args[1] || '2', dim = keyword(call!.args, 'dim') || args[2] || '1', eps = keyword(call!.args, 'eps') || args[3] || '1e-12';
        const read = cells(input(operand, dim === '1' ? r : undefined, dim === '0' ? c : undefined));
        add('accumulate', 'Compute vector norm', `n = ||${operand}||ₚ (p=${p}, dim=${dim})`, expression, lines, [operand], [...read, output], 'Reduce the input along the normalization axis before dividing.', loopNote);
        write(`${out} = ${operand} / max(n, ${eps})`, [operand], read, 'The epsilon floor avoids division by a zero norm.'); return;
      }
      if (/^return\s+[\w.,\s]+$/.test(expression) || /^[\w.]+$/.test(value) || /^\[[\w.,\s]+\]$/.test(value) || /^[\w.]+\[[\w.\s,:]+\]$/.test(value) || /^[\w.]+\.append\([\w.]+\)$/.test(value)) {
        const operands = incoming.map(edge => edge.label || byId.get(edge.source)?.name || edge.source), read: ExecutionCell[] = incoming.map(edge => ({ nodeId: edge.source, role: 'input' }));
        add('read', 'Read source values', expression, expression, lines, operands, read, 'Follow the source reference, slice, collection mutation, or return without inventing an arithmetic transform.', loopNote);
        write(expression, operands, read, 'Preserve the exact source data dependency. Collections and returned tuples are structural values.'); return;
      }
      if (node.kind === 'input' || spec!.role === 'parameter') {
        add('read', spec!.role === 'parameter' ? 'Read declared component' : 'Read method input', expression, expression, lines, [], [{ nodeId: node.id, role: 'input' }], 'The source declares this input or component. Its runtime tensor values are not available.', loopNote); return;
      }
      boundary(expression, lines, loopNote || 'This call or expression has no verified primitive expansion. Its implementation remains visible in source; no substitute GNN operation is inserted.');
    }

    const operation = project.staticAnalysis.forwardOperations.find(operation => operation.id === (node.sourceOperationId || node.id));
    const validLines = (operation ? Array.from({ length: Math.max(1, operation.endLine - operation.line + 1) }, (_, i) => operation.line + i) : spec.sourceLines).filter(line => line >= 1 && line <= source.length);
    const expression = operation?.kind === 'input' ? operation.expression : validLines.length ? source.slice(Math.min(...validLines) - 1, Math.max(...validLines)).join('\n').trim() : '';
    if (node.collapsed) {
      boundary(node.details, validLines, node.description);
      continue;
    }
    if (node.flowRole === 'entry') {
      add('read', 'Read model inputs and state', node.label, expression, validLines, [], [{ nodeId: node.id, role: 'input' }], 'Start at the selected entry point. Method arguments and model state feed the contributing source operations.');
      continue;
    }
    if (node.flowRole === 'output' && node.tensorAxes) {
      add('write', 'Publish model output', expression, expression, validLines, incoming.map(edge => edge.label || 'model output'), [...incoming.map(edge => ({ nodeId: edge.source, role: 'input' as const })), output], 'Return the output of the source-derived model program to the caller.');
      continue;
    }
    if (node.flowRole === 'argument') {
      const reads: ExecutionCell[] = incoming.map(edge => ({ nodeId: edge.source, role: 'input' }));
      add('write', 'Bind call argument', expression, expression, validLines, incoming.map(edge => edge.label || 'argument'), [...reads, output], 'Bind the caller’s value to this method parameter at this particular call site.');
      continue;
    }
    if (node.flowRole === 'result' && !/\bif\b|\belse\b/.test(expression)) {
      const returned = incoming.filter(edge => edge.kind === 'return');
      const reads: ExecutionCell[] = returned.map(edge => ({ nodeId: edge.source, role: 'input' }));
      add('write', 'Receive method result', expression, expression, validLines, returned.map(edge => edge.label || 'return'), [...reads, output], 'The helper has already produced this value. Its return feeds the caller here, then the caller continues.');
      continue;
    }
    if (!expression) { boundary('Source expression unavailable', [], 'This architecture node has no source-backed expression. Inspect its source mapping.'); continue; }
    // A loop stays a single architecture volume. Show its body at symbolic iteration k.
    if (/^for\s+\w+\s+in\s+range\([^\n]+\):/.test(expression)) {
      const body = expression.split('\n');
      const header = body[0], note = 'Symbolic loop iteration k. The configured iteration count and intermediate values are unresolved; this is not a runtime trace.';
      const statements = body.slice(1).filter(line => line.trim() && !line.trim().startsWith('#'));
      const indent = statements[0]?.match(/^\s*/)?.[0].length;
      if (!statements.length || statements.some(line => line.match(/^\s*/)?.[0].length !== indent || /^(?:for|if|while|else|try|with)\b/.test(line.trim()))) { boundary(expression, validLines, 'Nested control flow or multiline loop statements are unresolved. Inspect the full source block.'); continue; }
      add('boundary', 'Enter source loop', header, header, [validLines[0]], [], [{ nodeId: node.id, role: 'output' }], 'Follow one symbolic body iteration, then return to the loop condition.', note);
      body.slice(1).forEach((line, index) => { if (line.trim() && !line.trim().startsWith('#')) statement(line.trim(), [validLines[0] + index + 1], note); });
      add('boundary', 'Repeat / exit source loop', header, header, [validLines[0]], [], [output], 'Repeat the same body with the previous iteration output until the source loop condition is satisfied.', note);
    } else if (/^(?:if|while|try|with|match|for)\b/.test(expression) || node.id.endsWith(':summary')) {
      boundary(expression, validLines, 'This is an unresolved control block or a summarized method. No branch, loop count, or call order is fabricated.');
    } else statement(expression, validLines);
  }
  if (frames.length) {
    const last = frames.at(-1)!;
    frames.push({ ...last, duration: 800, phase: 'complete', title: 'Source procedure complete', description: 'Replay any operation or pick another output element in this same architecture.', formula: 'Select an operation to inspect its source procedure', highlights: [], transfers: [] });
  }
  return { frames, starts };
}

/** Match only real displayed indices. No wrapping of unresolved / out-of-sample cells. */
export function matchesExecutionCell(highlight: ExecutionCell, nodeId: string, row: number, column: number, depth: number): boolean {
  return highlight.nodeId === nodeId && (highlight.row === undefined || highlight.row === row) && (highlight.column === undefined || highlight.column === column) && (highlight.depth === undefined || highlight.depth === depth);
}

