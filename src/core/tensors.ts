import type { ArchitectureNode, ModelProject, TensorAxis, TensorPreview, TensorSpec } from './types';

type ModuleShape = { kind: 'linear' | 'embedding'; first: TensorAxis; second: TensorAxis; line: number };
type Inferred = { axes: TensorAxis[]; evidence: 'source' | 'symbolic'; explanation: string; notation?: string };
const copyAxes = (axes: TensorAxis[]) => axes.map(axis => ({ ...axis }));
const symbolicAxes = (): TensorAxis[] => [{ label: 'N', size: null }, { label: 'F', size: null }];
const notation = (axes: TensorAxis[]) => axes.length ? `[${axes.map(axis => axis.size ?? axis.label).join(' × ')}]` : 'scalar';

/** Split Python expressions lexically; this never evaluates Python or JavaScript. */
export function splitArguments(value: string): string[] {
  const result: string[] = []; let start = 0; let depth = 0; let quote = ''; let escaped = false;
  for (let i = 0; i < value.length; i++) {
    const char = value[i];
    if (quote) { if (escaped) escaped = false; else if (char === '\\') escaped = true; else if (char === quote) quote = ''; continue; }
    if (char === '"' || char === "'") quote = char;
    else if ('([{'.includes(char)) depth++;
    else if (')]}'.includes(char)) depth--;
    else if (char === ',' && depth === 0) { result.push(value.slice(start, i).trim()); start = i + 1; }
  }
  if (value.slice(start).trim()) result.push(value.slice(start).trim());
  return result;
}
export function callArguments(expression: string, pattern: RegExp): { args: string[]; index: number; endIndex: number; name: string } | null {
  const match = pattern.exec(expression); if (!match) return null;
  const opening = expression.indexOf('(', match.index); if (opening < 0) return null;
  let depth = 1; let quote = ''; let escaped = false;
  for (let i = opening + 1; i < expression.length; i++) {
    const char = expression[i];
    if (quote) { if (escaped) escaped = false; else if (char === '\\') escaped = true; else if (char === quote) quote = ''; continue; }
    if (char === '"' || char === "'") quote = char;
    else if (char === '(') depth++;
    else if (char === ')' && --depth === 0) return { args: splitArguments(expression.slice(opening + 1, i)), index: match.index, endIndex: i + 1, name: match[0].replace(/\s*\($/, '') };
  }
  return null;
}
const keyword = (args: string[], name: string) => args.find(arg => new RegExp(`^${name}\\s*=`).test(arg))?.replace(/^[^=]+=\s*/, '');
const positional = (args: string[]) => args.filter(arg => !/^[A-Za-z_]\w*\s*=/.test(arg));
function axis(value: string | undefined, label: string): TensorAxis {
  if (value && /^\+?\d+$/.test(value.trim())) {
    const size = Number(value); if (Number.isSafeInteger(size) && size >= 0) return { label, size };
  }
  const expression = value?.trim();
  return { label: expression && expression !== '-1' ? expression.replace(/\bself\./g, '').slice(0, 48) : label, size: null };
}
function tupleArguments(value: string): string[] {
  const trimmed = value.trim();
  return splitArguments((trimmed.startsWith('(') && trimmed.endsWith(')')) || (trimmed.startsWith('[') && trimmed.endsWith(']')) ? trimmed.slice(1, -1) : trimmed);
}
function literalListShape(value: string): number[] | null {
  const text = value.trim();
  if (/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(text) || /^(?:True|False)$/.test(text)) return [];
  if (!text.startsWith('[') || !text.endsWith(']')) return null;
  const children = splitArguments(text.slice(1, -1));
  if (!children.length) return [0];
  const shapes = children.map(literalListShape);
  if (shapes.some(shape => shape === null) || shapes.some(shape => JSON.stringify(shape) !== JSON.stringify(shapes[0]))) return null;
  return [children.length, ...shapes[0]!];
}
function rhs(expression: string): string {
  return expression.trim().replace(/^return\s+/, '').replace(/^[A-Za-z_][\w., \[\]'":]*\s*=(?!=)\s*/, '').trim();
}
function moduleShape(expression: string, line: number): ModuleShape | null {
  const found = callArguments(expression, /\b(?:(?:torch\.)?nn\.)?(Linear|Embedding)\s*\(/);
  if (!found) return null;
  const args = positional(found.args);
  const embedding = /Embedding/.test(found.name);
  const first = keyword(found.args, embedding ? 'num_embeddings' : 'in_features') || args[0];
  const second = keyword(found.args, embedding ? 'embedding_dim' : 'out_features') || args[1];
  if (first === undefined || second === undefined) return null;
  return { kind: embedding ? 'embedding' : 'linear', first: axis(first, embedding ? 'vocabulary' : 'input features'), second: axis(second, embedding ? 'embedding width' : 'output features'), line };
}
function literalTensor(expression: string): Inferred | null {
  const value = rhs(expression);
  const parameter = callArguments(value, /^(?:(?:torch\.)?nn\.)?Parameter\s*\(/);
  if (parameter) return literalTensor(positional(parameter.args)[0] || '');
  const call = callArguments(value, /^(?:torch\.)?(zeros|ones|empty|rand|randn|full|eye|tensor|LongTensor|FloatTensor|Tensor)\s*\(/);
  if (!call) return null;
  const args = positional(call.args);
  if (/tensor|LongTensor|FloatTensor/.test(call.name) || (call.name.endsWith('Tensor') && args[0]?.startsWith('['))) {
    const shape = literalListShape(args[0] || keyword(call.args, 'data') || '');
    if (!shape) return null;
    return { axes: shape.map((size, i) => ({ label: `axis ${i}`, size })), evidence: 'source', explanation: 'Dimensions come from a rectangular tensor literal in the imported source. The model has not been executed.' };
  }
  let values = keyword(call.args, 'size') ? tupleArguments(keyword(call.args, 'size')!) : args;
  if (values[0]?.startsWith('(') || values[0]?.startsWith('[')) values = tupleArguments(values[0]);
  if (call.name.endsWith('full')) values = tupleArguments(args[0] || keyword(call.args, 'size') || '');
  if (call.name.endsWith('eye')) { const n = args[0] || keyword(call.args, 'n'); values = [n, args[1] || keyword(call.args, 'm') || n].filter((item): item is string => Boolean(item)); }
  if (!values.length || values.length > 8) return null;
  const axes = values.map((dimension, index) => axis(dimension, `axis ${index}`));
  if (axes.some(a => !a.label)) return null;
  const explicit = values.every(dimension => /^\+?\d+$/.test(dimension) || /^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*|\[['"][^'"]+['"]\])*$/.test(dimension));
  const unresolvedShapeVariable = axes.length === 1 && axes[0].size === null;
  return { axes, evidence: explicit && !unresolvedShapeVariable ? 'source' : 'symbolic', explanation: unresolvedShapeVariable ? 'A source shape variable is unresolved and may itself contain multiple dimensions. The displayed axis is symbolic; actual rank and sizes are not established.' : 'Dimensions are declared by a tensor-construction call in the imported source. Symbol names are unresolved configuration values; these are not runtime measurements.' };
}
function sourceAt(project: ModelProject, node: ArchitectureNode): string {
  const operation = project.staticAnalysis.forwardOperations.find(item => item.id === (node.sourceOperationId || node.id));
  const lines = project.source.code.split('\n');
  if (operation) return lines.slice(operation.line - 1, operation.kind === 'input' ? operation.line : operation.endLine).join('\n').trim();
  const valid = node.sourceLines.filter(line => Number.isInteger(line) && line >= 1 && line <= lines.length);
  if (!valid.length) return '';
  const first = Math.min(...valid);
  const symbol = project.staticAnalysis.symbols.find(item => item.line === first && item.name === node.label);
  if (symbol) {
    // Expand a multiline declaration only until its delimiters close.
    let result = ''; let balance = 0;
    for (const line of lines.slice(first - 1, first + 23)) {
      result += (result ? '\n' : '') + line;
      balance += [...line].filter(c => '([{'.includes(c)).length - [...line].filter(c => ')]}'.includes(c)).length;
      if (balance <= 0) break;
    }
    return result.trim();
  }
  return lines.slice(first - 1, Math.min(lines.length, Math.max(...valid))).join('\n').trim();
}
function modulesFor(project: ModelProject): Map<string, ModuleShape> {
  const modules = new Map<string, ModuleShape>();
  const sourceLines = project.source.code.split('\n');
  for (const symbol of project.staticAnalysis.symbols) {
    const line = sourceLines[symbol.line - 1] || '';
    // The expression must come from actual source, not an LLM node.shape field.
    if (!line.includes(symbol.name) || !line.includes('=')) continue;
    const expression = sourceAt(project, { id: '', label: symbol.name, sourceLines: [symbol.line] } as ArchitectureNode);
    const shape = moduleShape(expression, symbol.line); if (!shape) continue;
    const className = [...project.staticAnalysis.classes].filter(item => item.line <= symbol.line).sort((a, b) => b.line - a.line)[0]?.name || '';
    modules.set(`${className}::${symbol.name}`, shape);
  }
  return modules;
}
function nameFor(project: ModelProject, node: ArchitectureNode): string {
  if (node.tensorName) return node.tensorName;
  const operation = project.staticAnalysis.forwardOperations.find(item => item.id === (node.sourceOperationId || node.id));
  return operation?.output?.split('::').pop()?.replace(/@[^@]*$/, '') || node.label;
}
function uniformEvidence(inputs: TensorSpec[]): 'source' | 'symbolic' { return inputs.length > 0 && inputs.every(input => input.evidence === 'source') ? 'source' : 'symbolic'; }

/** Describe every architecture value, using source declarations or clearly labeled symbolic layouts. */
export function describeTensors(project: ModelProject): TensorSpec[] {
  const modules = modulesFor(project);
  const byId = new Map<string, TensorSpec>();
  const nodeById = new Map(project.architecture.nodes.map(node => [node.id, node]));
  const inputsFor = (id: string) => project.architecture.edges.filter(edge => edge.target === id).map(edge => byId.get(edge.source)).filter((spec): spec is TensorSpec => Boolean(spec));
  const visiting = new Set<string>();
  function describe(node: ArchitectureNode): TensorSpec {
    const cached = byId.get(node.id); if (cached) return cached;
    if (!visiting.has(node.id)) {
      visiting.add(node.id);
      for (const edge of project.architecture.edges.filter(edge => edge.target === node.id)) {
        const predecessor = nodeById.get(edge.source); if (predecessor && !visiting.has(predecessor.id)) describe(predecessor);
      }
    }
    const expression = sourceAt(project, node);
    const value = rhs(expression);
    const inputs = inputsFor(node.id);
    const dataInputs = inputs.filter(input => input.role !== 'parameter');
    const scopeClass = node.stream?.split('.')[0] || [...project.staticAnalysis.classes].filter(item => item.line <= Math.min(...node.sourceLines)).sort((a, b) => b.line - a.line)[0]?.name || '';
    const firstInput = dataInputs[0] || inputs[0];
    const operation = project.staticAnalysis.forwardOperations.find(item => item.id === (node.sourceOperationId || node.id));
    const declaration = project.staticAnalysis.symbols.find(item => node.sourceLines.includes(item.line) && item.name === node.label);
    const role = node.kind === 'input' ? 'input' : node.kind === 'output' ? 'output' : declaration && (declaration.kind === 'parameter' || declaration.kind === 'module') ? 'parameter' : 'intermediate';
    let result: Inferred = { axes: symbolicAxes(), evidence: 'symbolic', explanation: 'Symbolic matrix layout for an unresolved value. Rank and dimensions have not been established from source; this diagram is not a runtime tensor.' };
    const sourceModule = declaration ? moduleShape(expression, declaration.line) : null;
    const literal = literalTensor(expression);
    const primitive = value.replace(/\s*#.*$/, '').trim();
    const isNone = primitive === 'None';
    const isPrimitiveScalar = /^(?:True|False)$/.test(primitive) || /^[+-]?(?:(?:\d[\d_]*(?:\.[\d_]*)?|\.[\d_]+)(?:[eE][+-]?[\d_]+)?)[jJ]?$/.test(primitive);
    if (node.tensorAxes) {
      result = { axes: copyAxes(node.tensorAxes), notation: node.flowRole === 'entry' ? 'input group' : undefined, evidence: node.tensorAxes.every(axis => axis.size !== null) ? 'source' : 'symbolic', explanation: 'Layout derived from the selected source constructor and operator contracts. Symbolic batch, token and image axes are unresolved; no runtime values were captured.' };
    } else if (node.collapsed) {
      result = { axes: symbolicAxes(), notation: 'method result', evidence: 'symbolic', explanation: 'Result of a collapsed conditional local call. Its internal transformations and runtime branch are unresolved in this overview; inspect the method source.' };
    } else if (node.flowRole === 'entry') {
      result = { axes: [], notation: 'input group', evidence: 'symbolic', explanation: 'Logical input boundary grouping the selected entry point’s arguments and model state. This is a structure group, not one tensor.' };
    } else if (node.flowRole === 'argument' && firstInput) {
      result = { axes: copyAxes(firstInput.axes), notation: firstInput.notation, evidence: firstInput.evidence, explanation: 'Argument bound from this exact call site to the local method parameter. No separate model input is invented.' };
    } else if (node.flowRole === 'result' && firstInput && !/\bif\b|\belse\b/.test(expression) && project.architecture.edges.filter(edge => edge.target === node.id && edge.kind === 'return').length === 1) {
      const returned = inputs.find(input => project.architecture.edges.some(edge => edge.source === input.nodeId && edge.target === node.id && edge.kind === 'return'))!;
      result = { axes: copyAxes(returned.axes), notation: returned.notation, evidence: returned.evidence, explanation: 'The result of the source-declared local call is bound here. Follow the return dependency to its producing method.' };
    } else if (isNone) {
      result = { axes: [], notation: 'None', evidence: 'source', explanation: 'The source initializes this value to Python None. This is a structural placeholder, not a tensor or an observed tensor shape. No tensor data exists at this assignment.' };
    } else if (isPrimitiveScalar) {
      result = { axes: [], notation: 'scalar', evidence: 'source', explanation: 'The source assigns a Python numeric or boolean scalar. This structural scalar is not a tensor, and no tensor shape or runtime model value is claimed.' };
    } else if (sourceModule) {
      result = { axes: sourceModule.kind === 'linear' ? [sourceModule.second, sourceModule.first] : [sourceModule.first, sourceModule.second], evidence: 'source',
        explanation: sourceModule.kind === 'linear' ? 'Linear weight declaration: [out_features, in_features]. Configuration symbols remain unresolved. This is a declared parameter layout, not loaded weights.' : 'Embedding weight declaration: [num_embeddings, embedding_dim]. Configuration symbols remain unresolved. No checkpoint weights have been loaded.' };
    } else if (literal) result = literal;
    else if (node.kind === 'input') {
      const outgoing = project.architecture.edges.filter(edge => edge.source === node.id).map(edge => nodeById.get(edge.target)).filter(Boolean);
      const usedAsIndices = outgoing.some(target => {
        const targetExpression = sourceAt(project, target!);
        const call = callArguments(rhs(targetExpression), /\bself\.[A-Za-z_]\w*\s*\(/);
        return call && modules.get(`${target!.stream?.split('.')[0] || ''}::${call.name}`)?.kind === 'embedding';
      });
      if (usedAsIndices) result = { axes: [{ label: 'N', size: null }], evidence: 'symbolic', explanation: 'Symbolic index-sequence layout for an embedding lookup. Actual input rank and sequence length are not provided by the source.' };
    } else {
      const moduleCall = callArguments(value, /\bself\.[A-Za-z_]\w*\s*\(/);
      const module = moduleCall ? modules.get(`${scopeClass}::${moduleCall.name}`) : undefined;
      if (/\bif\b[\s\S]*\belse\b/.test(value)) {
        result = { axes: symbolicAxes(), evidence: 'symbolic', explanation: 'The source contains a conditional expression. Its runtime branch and resulting layout are unresolved, so this block uses symbolic axes.' };
      } else if (module && moduleCall) {
        const argumentLiteral = literalTensor(positional(moduleCall.args)[0] || '');
        const inputAxes = copyAxes(argumentLiteral?.axes || firstInput?.axes || (module.kind === 'embedding' ? [{ label: 'N', size: null }] : symbolicAxes()));
        const axes = module.kind === 'embedding' ? [...inputAxes, { ...module.second }] : [...inputAxes.slice(0, -1), { ...module.second }];
        result = { axes, evidence: argumentLiteral?.evidence || (firstInput?.evidence === 'source' ? 'source' : 'symbolic'), explanation: module.kind === 'embedding' ? 'Embedding lookup appends the source-declared embedding width to the index layout. Unresolved axes remain symbolic; no model execution occurred.' : 'Linear projection replaces the last input axis with the source-declared out_features. Unresolved leading axes remain symbolic; this is shape reasoning, not runtime tracing.' };
      } else if (/^return\s+/.test(expression)) {
        const returned = splitArguments(value.replace(/^\((.*)\)$/s, '$1'));
        if (returned.length > 1) result = { axes: copyAxes(firstInput?.axes || symbolicAxes()), evidence: 'symbolic', notation: `tuple[${returned.length}]`, explanation: `The source returns a tuple of ${returned.length} values. This block is a structural collection, not one tensor. Its cells use a member-layout illustration; inspect each producing operation for its dimensions.` };
        else if (firstInput && /^[A-Za-z_][\w.]*$/.test(value)) result = { axes: copyAxes(firstInput.axes), evidence: firstInput.evidence, notation: firstInput.notation.startsWith('list[') || firstInput.notation.startsWith('tuple[') ? firstInput.notation : undefined, explanation: 'The source returns the preceding value. Its source-declared or symbolic layout is preserved; actual values have not been computed.' };
        else result = inferOperation(expression, value, inputs, result);
      } else if (value.startsWith('[') && value.endsWith(']')) {
        result = { axes: copyAxes(firstInput?.axes || symbolicAxes()), evidence: 'symbolic', notation: `list[${splitArguments(value.slice(1, -1)).length}]`, explanation: 'This assignment creates a Python list, represented as a structural collection rather than a single tensor. Later mutations or loop iterations may change its length.' };
      } else {
        result = inferOperation(expression, value, inputs, result);
      }
    }
    const spec: TensorSpec = { id: node.id, nodeId: node.id, name: nameFor(project, node), role,
      axes: copyAxes(result.axes), notation: result.notation || notation(result.axes), operation: expression || 'Source operation not resolved',
      sourceLines: node.sourceLines.filter(line => Number.isInteger(line) && line >= 1 && line <= project.source.lineCount), evidence: result.evidence, explanation: result.explanation };
    byId.set(node.id, spec); visiting.delete(node.id); return spec;
  }
  return project.architecture.nodes.map(describe);
}

function inferOperation(expression: string, value: string, inputs: TensorSpec[], fallback: Inferred): Inferred {
  const first = inputs.find(input => input.role !== 'parameter') || inputs[0];
  const preserve = (why: string): Inferred => ({ axes: copyAxes(first?.axes || symbolicAxes()), evidence: first?.evidence || 'symbolic', explanation: `${why} Unresolved axes remain symbolic. No tensor values were executed or observed.` });
  if (/^for\b|^while\b/.test(expression)) return { ...preserve('The loop is a structural block; its repeated intermediate tensors are not unrolled.'), evidence: 'symbolic' };
  const transpose = callArguments(value, /^[A-Za-z_][\w.]*\.transpose\s*\(/);
  if (transpose && first) {
    const args = positional(transpose.args).map(Number);
    if (args.length === 2 && args.every(dim => Number.isInteger(dim) && dim >= 0 && dim < first.axes.length)) {
      const axes = copyAxes(first.axes); [axes[args[0]], axes[args[1]]] = [axes[args[1]], axes[args[0]]];
      return { axes, evidence: first.evidence, explanation: 'The source transpose exchanges two axes of the preceding layout. This is source-level shape reasoning, not a runtime tensor.' };
    }
  }
  const reduction = callArguments(value, /^(?:torch\.(?:mean|sum)|[A-Za-z_][\w.]*\.(?:mean|sum))\s*\(/);
  if (reduction && first) {
    const args = positional(reduction.args); const method = !reduction.name.startsWith('torch.');
    const operand = method ? reduction.name.replace(/\.(?:mean|sum)$/, '') : args[0];
    if (operand !== first.name) return { ...fallback, explanation: 'The source reduction contains an unresolved or composed operand. Its output dimensions have not been established.' };
    const dimText = keyword(reduction.args, 'dim') || args[method ? 0 : 1];
    const keep = keyword(reduction.args, 'keepdim') === 'True';
    if (dimText === undefined) return { axes: [], evidence: first.evidence, explanation: 'The source reduction has no dim argument and reduces all axes to a scalar. This is source-level shape reasoning, not an observed value.' };
    const dimValues = tupleArguments(dimText);
    if (dimValues.every(dim => /^-?\d+$/.test(dim))) {
      const dimensions = dimValues.map(Number).map(dim => dim < 0 ? first.axes.length + dim : dim);
      if (dimensions.every(dim => dim >= 0 && dim < first.axes.length)) {
        const axes = first.axes.flatMap((a, i) => dimensions.includes(i) ? keep ? [{ label: a.label, size: 1 }] : [] : [{ ...a }]);
        return { axes, evidence: first.evidence, explanation: 'The source reduction removes its dim axes, or retains unit axes when keepdim=True. Any unresolved input rank remains a symbolic diagram convention.' };
      }
    }
  }
  const resolveOperand = (operand: string) => inputs.find(input => operand.trim() === input.name || operand.trim().startsWith(`${input.name}.`));
  const concat = callArguments(value, /(?:torch\.)?(cat|concat|stack)\s*\(/);
  if (concat) {
    const args = positional(concat.args);
    const literalSequence = /^\s*[[(]/.test(args[0] || '');
    const operands = literalSequence ? tupleArguments(args[0]) : [];
    const count = literalSequence ? operands.length : null;
    const resolved = operands.map(resolveOperand).filter((item): item is TensorSpec => Boolean(item));
    const allResolved = count !== null && resolved.length === count;
    const dimText = keyword(concat.args, 'dim') || args[1] || '0';
    const base = copyAxes(resolved[0]?.axes || first?.axes || symbolicAxes());
    if (/^-?\d+$/.test(dimText)) {
      const stack = concat.name.endsWith('stack');
      const rank = base.length + (stack ? 1 : 0); const dim = Number(dimText) < 0 ? rank + Number(dimText) : Number(dimText);
      if (dim >= 0 && dim < rank) {
        const incompatible = allResolved && resolved.some(input => input.axes.length !== base.length || base.some((a, axisIndex) =>
          (!stack && axisIndex === dim) ? false : a.size !== null && input.axes[axisIndex]?.size !== null && a.size !== input.axes[axisIndex]?.size));
        if (incompatible) return { axes: symbolicAxes(), evidence: 'symbolic', explanation: 'The source operands have incompatible declared dimensions for this concatenation or stack. A valid output layout has not been established.' };
        if (stack) base.splice(dim, 0, { label: 'K', size: count });
        else {
          const sizes = resolved.map(input => input.axes[dim]?.size);
          base[dim] = { label: `${base[dim]?.label || 'F'}_total`, size: allResolved && sizes.every(size => size !== null && size !== undefined) ? sizes.reduce<number>((sum, size) => sum + size!, 0) : null };
        }
        return { axes: base, evidence: allResolved ? uniformEvidence(resolved) : 'symbolic', explanation: stack ? 'Stack introduces a new axis. A literal input sequence provides its count; a variable list uses symbolic K because loop length and mutations are unresolved.' : 'Concatenation combines input sizes along the source dim axis. The combined size remains symbolic unless all source-declared operands are resolved.' };
      }
    }
  }
  const multiply = callArguments(value, /(?:torch\.sparse\.mm|torch\.matmul|torch\.mm|torch\.spmm)\s*\(/);
  if (multiply) {
    const operands = positional(multiply.args);
    const left = resolveOperand(operands[0] || ''), right = resolveOperand(operands[1] || '');
    if (left && right && left.axes.length === 2 && right.axes.length === 2) {
      const rightAxes = copyAxes(right.axes);
      if (/\.transpose\(\s*0\s*,\s*1\s*\)|\.t\(\s*\)|\.T\b/.test(operands[1] || '')) rightAxes.reverse();
      if (left.axes[1].size !== null && rightAxes[0].size !== null && left.axes[1].size !== rightAxes[0].size) {
        return { axes: symbolicAxes(), evidence: 'symbolic', explanation: 'The declared inner dimensions are incompatible for matrix multiplication. A valid output shape has not been established; the model has not been executed.' };
      }
      return { axes: [{ ...left.axes[0] }, { ...rightAxes[1] }], evidence: uniformEvidence([left, right]), explanation: 'Matrix multiplication uses the outer operand axes. Source dimensions are checked when known; unresolved sizes remain symbolic and no tensor values are executed.' };
    }
    return { axes: [{ label: 'N_out', size: null }, { ...(first?.axes.at(-1) || { label: 'F', size: null }) }], evidence: 'symbolic', explanation: 'Matrix multiplication is visible in source, but both operand dimensions are not resolved. This block shows a symbolic output matrix; no numerical multiplication was executed.' };
  }
  if (/\b(?:relu|gelu|sigmoid|tanh|normalize|layer_norm|softmax)\s*\(/.test(value) && first) return preserve('The source activation or normalization preserves its input layout.');
  const reshape = callArguments(value, /\.(?:view|reshape)\s*\(/);
  if (reshape) {
    const args = positional(reshape.args); const values = args[0]?.startsWith('(') ? tupleArguments(args[0]) : args;
    if (values.length && values.length <= 8) return { axes: values.map((dim, i) => axis(dim, `D${i}`)), evidence: values.some(dim => dim === '-1') ? 'symbolic' : 'source', explanation: 'Reshape dimensions are written in source. A -1 inferred dimension remains unresolved; element-count compatibility has not been executed.' };
  }
  if (first && /^[A-Za-z_][\w.]*$/.test(value)) return preserve('This source assignment aliases an existing value.');
  return fallback;
}

/** Local demo numbers only: deterministic, bounded, and independent of model weights. */
export function makeIllustrativePreview(spec: TensorSpec, options: { rows?: number; columns?: number; depth?: number; seed?: number } = {}): TensorPreview {
  function bounded(value: number | undefined, fallback: number, maximum: number): number {
    return typeof value === 'number' && Number.isFinite(value) ? Math.max(1, Math.min(maximum, Math.floor(value))) : fallback;
  }
  const sample = (index: number, requested: number | undefined, maximum: number) => {
    if (index >= spec.axes.length) return 1;
    const size = spec.axes[index].size;
    const fallback = size !== null && Number.isFinite(size) && size >= 0 ? Math.min(maximum, Math.floor(size)) : Math.min(4, maximum);
    const chosen = requested === undefined ? fallback : bounded(requested, fallback, maximum);
    return size !== null && Number.isFinite(size) && size >= 0 ? Math.min(chosen, Math.floor(size)) : chosen;
  };
  const shape: [number, number, number] = [sample(0, options.rows, 8), sample(1, options.columns, 8), sample(2, options.depth, 4)];
  let state = 2166136261;
  const seed = Number.isFinite(options.seed) ? Math.trunc(options.seed!) : 0;
  for (const char of `${spec.id}:${spec.notation}:${seed}`) state = Math.imul(state ^ char.charCodeAt(0), 16777619) >>> 0;
  const values = Array.from({ length: shape[0] * shape[1] * shape[2] }, () => {
    state += 0x6D2B79F5;
    let n = state; n = Math.imul(n ^ (n >>> 15), n | 1); n ^= n + Math.imul(n ^ (n >>> 7), n | 61);
    return Math.round(((((n ^ (n >>> 14)) >>> 0) / 4294967295) * 2 - 1) * 1000) / 1000;
  });
  return { shape, values, provenance: 'illustrative' };
}
