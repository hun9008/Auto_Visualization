import type { ArchitectureEdge, ArchitectureNode, ModelProject, NeuralOperator, NeuralStep, OperationKind, ProgramClass, ProgramExpression as Expr, ProgramMethod, ProgramStatement as Stmt, TensorAxis } from './types';
import type { ModelFlow } from './modelFlow';
import { auditModelFlow } from './graphAudit';

type Tensor = { tag: 'tensor'; id: string; axes: TensorAxis[]; name: string };
type Module = { tag: 'module'; type: string; fields: Map<string, Value>; args: Value[]; options: Record<string, Value>; declaration: Expr };
type Value = number | string | boolean | null | undefined | Value[] | Tensor | Module;
type Env = Map<string, Value>;
const tensor = (v: Value): v is Tensor => !!v && typeof v === 'object' && !Array.isArray(v) && v.tag === 'tensor';
const module = (v: Value): v is Module => !!v && typeof v === 'object' && !Array.isArray(v) && v.tag === 'module';
const axis = (label: string, size: Value = null): TensorAxis => ({ label, size: typeof size === 'number' && Number.isSafeInteger(size) && size >= 0 ? size : null });
const copy = (axes: TensorAxis[]) => axes.map(a => ({ ...a }));
const num = (v: Value, fallback: number) => typeof v === 'number' && Number.isFinite(v) ? v : fallback;
const pair = (v: Value, fallback: number): [number, number] => Array.isArray(v) ? [num(v[0], fallback), num(v[1], fallback)] : [num(v, fallback), num(v, fallback)];
const short = (name: string) => name.split('.').at(-1)!;
const lines = (e: { line: number; endLine: number }) => Array.from({ length: Math.max(1, Math.min(12, e.endLine - e.line + 1)) }, (_, i) => e.line + i);
const kinds: Record<NeuralOperator, OperationKind> = { conv2d: 'linear', batchnorm: 'normalization', layernorm: 'normalization', relu: 'activation', gelu: 'activation', linear: 'linear', maxpool: 'aggregation', avgpool: 'aggregation', flatten: 'operation', add: 'fusion', dropout: 'operation', attention: 'scoring', repeat: 'propagation', reshape: 'operation', softmax: 'activation', matmul: 'linear' };
export function neuralFamily(project: Pick<ModelProject, 'staticAnalysis'>): 'resnet' | 'transformer' | null {
  const classes = project.staticAnalysis.program?.classes || [];
  if (classes.some(c => c.name === 'ResNet' && c.methods._forward_impl && c.methods._make_layer) && classes.some(c => c.name === 'BasicBlock')) return 'resnet';
  if (classes.some(c => c.name === 'Transformer' && c.methods.forward) && classes.some(c => c.name === 'TransformerEncoderLayer' && c.methods._sa_block && c.methods._ff_block)) return 'transformer';
  return null;
}
function walk(statements: Stmt[]): Stmt[] { return statements.flatMap(stmt => [stmt, ...walk(stmt.body || []), ...walk(stmt.otherwise || [])]); }
function variants(project: ModelProject) {
  return Object.values(project.staticAnalysis.program?.functions || {}).filter(fn => /^resnet\d+$/.test(fn.name)).flatMap(fn => {
    const call = walk(fn.body).find(stmt => stmt.type === 'return' && stmt.value?.name === '_resnet')?.value;
    return call?.args?.[0]?.name && call.args[1]?.type === 'list' ? [{ name: fn.name, block: call.args[0].name, layers: call.args[1].items?.map(e => e.value) as number[], line: call.line }] : [];
  });
}
export function neuralEntries(project: ModelProject): string[] {
  const family = neuralFamily(project);
  const roots = family === 'resnet' ? variants(project).map(v => `ResNet.${v.name}`) : family === 'transformer' ? ['Transformer.forward', 'Transformer.forward/pre-norm'] : [];
  return roots.flatMap(root => [root, `${root}/operators`]);
}

/** Interpret a declarative AST, never Python. Only declared tensor operators and bounded constructors are supported. */
export function buildNeuralFlow(project: ModelProject, entry: string): ModelFlow | null {
  const family = neuralFamily(project), program = project.staticAnalysis.program;
  if (!family || !program || !neuralEntries(project).includes(entry)) return null;
  const detailed = entry.endsWith('/operators'), preNorm = entry.includes('/pre-norm');
  const classes = new Map(program.classes.map(c => [c.name, c]));
  const nodes: ArchitectureNode[] = [], edges: ArchitectureEdge[] = [];
  const groups = new Map<string, { label: string; scope: string; source: Expr; count: number }>();
  const notes = new Set<string>();
  let serial = 0, activeGroup: string | undefined, scope = '', depth = 0, constructorSteps = 0;
  const id = (name: string) => `flow:${entry}:${serial++}:${name}`;
  const link = (from: string, to: string, label: string) => { if (from !== to && !edges.some(e => e.source === from && e.target === to)) edges.push({ source: from, target: to, label, kind: 'data' }); };
  const sourceAt = (e: Expr) => lines(e).filter(line => line <= project.source.lineCount);
  const inputId = id('inputs');
  nodes.push({ id: inputId, label: 'Model inputs', kind: 'input', flowRole: 'entry', sourceLines: [classes.get(family === 'resnet' ? 'ResNet' : 'Transformer')!.line], details: 'Source-declared model inputs and inference configuration', description: 'Logical input boundary. Shapes describe valid symbolic inputs, not captured activations.', shape: null, tensorAxes: [] });
  function input(name: string, axes: TensorAxis[], method: ProgramMethod): Tensor {
    const nodeId = id(name); nodes.push({ id: nodeId, label: name, tensorName: name, kind: 'input', flowRole: 'input', sourceLines: [method.line], details: name, description: 'Symbolic method input. Batch and sequence/image extents are not measured.', shape: null, tensorAxes: axes }); link(inputId, nodeId, name); return { tag: 'tensor', id: nodeId, axes, name };
  }
  function emit(operator: NeuralOperator, label: string, inputs: Tensor[], axes: TensorAxis[], e: Expr, parameters: NeuralStep['parameters'] = {}): Tensor {
    const nodeId = id(operator), step: NeuralStep = { operator, label, expression: e.text, sourceLines: sourceAt(e), parameters, axes: copy(axes), inputNames: inputs.map(v => v.name), inputNodeIds: inputs.map(v => v.id), outputNodeId: nodeId };
    nodes.push({ id: nodeId, label, tensorName: label, kind: kinds[operator], stream: scope, callPath: scope, groupId: activeGroup, neural: step, tensorAxes: copy(axes), sourceLines: step.sourceLines, details: e.text, shape: null,
      description: `${label}: source-linked ${operator} semantics. Configuration is shown explicitly; checkpoint values and fused runtime kernels are not executed.` });
    inputs.forEach(value => link(value.id, nodeId, value.name));
    if (!inputs.length) link(inputId, nodeId, 'source prerequisite');
    return { tag: 'tensor', id: nodeId, axes: copy(axes), name: label };
  }
  function lookup(name: string, env: Env, self?: Module): Value {
    if (env.has(name)) return env.get(name);
    if (name === 'self') return self;
    const parts = name.replace(/\[(\d+)\]/g, '.$1').split('.');
    if (parts.length > 1) {
      let value: Value = parts[0] === 'self' ? self : env.get(parts[0]) ?? parts[0];
      for (const part of parts.slice(1)) {
        if (module(value)) value = value.fields.has(part) ? value.fields.get(part) : Object.hasOwn(value.options, part) ? value.options[part] : classes.get(value.type)?.attributes[part] ? evaluate(classes.get(value.type)!.attributes[part], env, value) : undefined;
        else if (Array.isArray(value)) value = value[Number(part)];
        else if (typeof value === 'string' && classes.has(value)) value = evaluate(classes.get(value)!.attributes[part], env, self);
        else return name;
      }
      return value;
    }
    return name;
  }
  function bind(method: ProgramMethod, args: Value[], kwargs: Record<string, Value>, self?: Module): Env {
    const env: Env = new Map();
    for (const [name, expr] of Object.entries(method.defaults)) env.set(name, evaluate(expr, env, self));
    method.parameters.forEach((name, i) => { if (i < args.length) env.set(name, args[i]); if (Object.hasOwn(kwargs, name)) env.set(name, kwargs[name]); });
    return env;
  }
  function assign(name: string, value: Value, env: Env, self?: Module) {
    if (/^self\.\w+$/.test(name) && self) self.fields.set(name.slice(5), value);
    else if (/^[A-Za-z_]\w*$/.test(name)) env.set(name, value);
    else if (name.includes(',') && Array.isArray(value)) name.replace(/[()]/g, '').split(',').forEach((key, i) => env.set(key.trim(), value[i]));
  }
  function execute(body: Stmt[], env: Env, self?: Module, constructing = false): { returned: boolean; value?: Value } {
    for (const stmt of body) {
      if (constructing && ++constructorSteps > 18000) throw new Error('Constructor structure exceeds the supported analysis bound.');
      if (stmt.type === 'assign' && stmt.value) (stmt.targets || []).forEach(name => assign(name, evaluate(stmt.value, env, self, constructing), env, self));
      else if (stmt.type === 'return') return { returned: true, value: evaluate(stmt.value, env, self, constructing) };
      else if (stmt.type === 'if') {
        const condition = evaluate(stmt.test, env, self, constructing);
        if (typeof condition === 'boolean') { const result = execute(condition ? stmt.body || [] : stmt.otherwise || [], env, self, constructing); if (result.returned) return result; }
        // Unknown validation/fast-path dispatch is not a numerical model operation.
        else if (!constructing) notes.add('Uses the unfused operator pathway. Runtime validation and optimized dispatch are not simulated.');
      } else if (stmt.type === 'expression') evaluate(stmt.value, env, self, constructing);
      else if (stmt.type === 'for') {
        const iterable = evaluate(stmt.iterator, env, self, constructing);
        if (!Array.isArray(iterable) || iterable.length > 200) continue;
        const count = !constructing && iterable.length > 2 && iterable.every(module) ? 1 : iterable.length;
        let groupBefore: Set<string> | undefined;
        for (let i = 0; i < count; i++) {
          groupBefore = new Set(groups.keys()); env.set(stmt.target!, iterable[i]);
          const result = execute(stmt.body || [], env, self, constructing); if (result.returned) return result;
        }
        if (count < iterable.length) {
          const changed = [...env.entries()].filter(([, v]) => tensor(v)).at(-1);
          if (changed && tensor(changed[1])) {
            const group = [...groups.keys()].find(key => !groupBefore?.has(key));
            const previousGroup = activeGroup; activeGroup = group;
            if (group) groups.get(group)!.count = iterable.length;
            const e: Expr = { type: 'repeat', text: stmt.text, line: stmt.line, endLine: stmt.endLine };
            env.set(changed[0], emit('repeat', `Repeat layers 2…${iterable.length}`, [changed[1]], changed[1].axes, e, { count: iterable.length, independentWeights: true }));
            activeGroup = previousGroup;
          }
        }
      }
    }
    return { returned: false };
  }
  function runMethod(self: Module, name: string, args: Value[], kwargs: Record<string, Value>, call: Expr, label: string, constructing = false): Value {
    const method = classes.get(self.type)?.methods[name]; if (!method || depth > 22) return undefined;
    const oldScope = scope, oldGroup = activeGroup;
    scope = `${self.type}.${name}`; depth++;
    if (!constructing && name === 'forward' && ['BasicBlock', 'Bottleneck', 'TransformerEncoderLayer', 'TransformerDecoderLayer'].includes(self.type)) {
      activeGroup = id('block'); groups.set(activeGroup, { label: `${label} · ${self.type}`, scope, source: call, count: 1 });
    }
    const result = execute(method.body, bind(method, args, kwargs, self), self, constructing).value;
    activeGroup = oldGroup; scope = oldScope; depth--; return result;
  }
  function makeModule(type: string, args: Value[], kwargs: Record<string, Value>, e: Expr): Module {
    const mod: Module = { tag: 'module', type: short(type), fields: new Map(), args, options: kwargs, declaration: e };
    const cls = classes.get(mod.type);
    if (cls?.methods.__init__) runMethod(mod, '__init__', args, kwargs, e, mod.type, true);
    if (mod.type === 'Sequential' || mod.type === 'ModuleList') mod.fields.set('children', mod.type === 'ModuleList' && Array.isArray(args[0]) ? args[0] : args);
    return mod;
  }
  function primitive(mod: Module, args: Value[], kwargs: Record<string, Value>, e: Expr, label: string): Value {
    const values = args.filter(tensor), x = values[0]; if (!x) return undefined;
    const type = mod.type, get = (name: string, index: number, fallback: Value) => mod.options[name] ?? mod.args[index] ?? fallback;
    if (type === 'MultiheadAttention') {
      const query = x, key = values[1] || x, value = values[2] || key;
      const dModel = get('embed_dim', 0, x.axes.at(-1)?.size ?? 'D'), heads = get('num_heads', 1, 'heads'), dHead = typeof dModel === 'number' && typeof heads === 'number' ? dModel / heads : 'd_head';
      const batchFirst = !!get('batch_first', 99, false), batch = query.axes[batchFirst ? 0 : 1] || axis('N'), qLength = query.axes[batchFirst ? 1 : 0] || axis('L'), kLength = key.axes[batchFirst ? 1 : 0] || axis('S');
      const params = { heads: typeof heads === 'number' ? heads : String(heads), headDimension: typeof dHead === 'number' ? dHead : String(dHead), batchFirst };
      const q = emit('linear', `${label} · Q`, [query], query.axes, e, { ...params, projection: 'WQ', bias: true });
      const k = emit('linear', `${label} · K`, [key], key.axes, e, { ...params, projection: 'WK', bias: true });
      const v = emit('linear', `${label} · V`, [value], value.axes, e, { ...params, projection: 'WV', bias: true });
      const qh = emit('reshape', 'Split query heads', [q], [batch, axis('heads', heads), qLength, axis('d_head', dHead)], e, params);
      const kh = emit('reshape', 'Split key heads', [k], [batch, axis('heads', heads), kLength, axis('d_head', dHead)], e, params);
      const vh = emit('reshape', 'Split value heads', [v], [batch, axis('heads', heads), kLength, axis('d_head', dHead)], e, params);
      const scores = emit('matmul', 'Scaled QKᵀ scores', [qh, kh], [batch, axis('heads', heads), qLength, kLength], e, { ...params, attentionStage: 'scores' });
      const masked = emit('attention', 'Apply attention mask', [scores], scores.axes, e, { ...params, hasMask: kwargs.attn_mask != null || kwargs.key_padding_mask != null, causal: kwargs.is_causal === true });
      const weights = emit('softmax', 'Attention softmax', [masked], scores.axes, e, { dim: -1 });
      const mixed = emit('matmul', 'Weighted values AV', [weights, vh], qh.axes, e, { attentionStage: 'values' });
      const concat = emit('reshape', 'Concatenate heads', [mixed], query.axes, e, { ...params, concatenate: true });
      const output = emit('linear', `${label} · output projection`, [concat], query.axes, e, { projection: 'WO', bias: true });
      return [output, kwargs.need_weights === false ? null : weights];
    }
    if (type === 'Conv2d') {
      const [kh, kw] = pair(get('kernel_size', 2, 1), 1), [sh, sw] = pair(get('stride', 3, 1), 1), [ph, pw] = pair(get('padding', 4, 0), 0), [dh, dw] = pair(get('dilation', 5, 1), 1);
      const axes = copy(x.axes); while (axes.length < 4) axes.push(axis(axes.length === 2 ? 'H' : 'W'));
      axes[1] = axis('C_out', get('out_channels', 1, null));
      [2, 3].forEach((index, i) => { const a = axes[index]; const size = a.size === null ? null : Math.floor((a.size + 2 * [ph, pw][i] - [dh, dw][i] * ([kh, kw][i] - 1) - 1) / [sh, sw][i] + 1); axes[index] = axis(`${index === 2 ? 'H' : 'W'}${serial}`, size); });
      return emit('conv2d', label, [x], axes, e, { kernelH: kh, kernelW: kw, strideH: sh, strideW: sw, paddingH: ph, paddingW: pw, dilationH: dh, dilationW: dw, groups: num(get('groups', 6, 1), 1), bias: get('bias', 7, true) === true });
    }
    if (['BatchNorm2d', 'LayerNorm', 'ReLU', 'GELU', 'Dropout', 'Identity'].includes(type)) {
      return emit(type === 'BatchNorm2d' ? 'batchnorm' : type === 'LayerNorm' ? 'layernorm' : type === 'ReLU' ? 'relu' : type === 'GELU' ? 'gelu' : 'dropout', label, [x], x.axes, e, { eps: num(get('eps', 1, 1e-5), 1e-5), training: false, probability: num(get('p', 0, 0), 0), approximate: String(get('approximate', 0, 'none')), affine: get('elementwise_affine', 2, true) !== false });
    }
    if (['MaxPool2d', 'AvgPool2d', 'AdaptiveAvgPool2d'].includes(type)) {
      const axes = copy(x.axes), adaptive = type === 'AdaptiveAvgPool2d', [kh, kw] = pair(get(adaptive ? 'output_size' : 'kernel_size', 0, 1), 1), [sh, sw] = pair(get('stride', 1, kh), kh), [ph, pw] = pair(get('padding', 2, 0), 0);
      [2, 3].forEach((index, i) => { const a = axes[index] || axis(index === 2 ? 'H' : 'W'); axes[index] = axis(`${index === 2 ? 'H' : 'W'}${serial}`, adaptive ? [kh, kw][i] : a.size === null ? null : Math.floor((a.size + 2 * [ph, pw][i] - [kh, kw][i]) / [sh, sw][i] + 1)); });
      return emit(type === 'MaxPool2d' ? 'maxpool' : 'avgpool', label, [x], axes, e, { kernelH: kh, kernelW: kw, strideH: sh, strideW: sw, paddingH: ph, paddingW: pw, adaptive });
    }
    if (type === 'Linear') { const axes = copy(x.axes); axes[axes.length - 1] = axis('F_out', get('out_features', 1, null)); return emit('linear', label, [x], axes, e, { bias: get('bias', 2, true) !== false, inFeatures: typeof get('in_features', 0, '') === 'number' ? Number(get('in_features', 0, '')) : String(get('in_features', 0, '')) }); }
    notes.add(`Unexpanded imported operator: ${type}`); return emit('reshape', `${label} (unresolved ${type})`, values, x.axes, e, { unresolved: true });
  }
  function callModule(mod: Module, args: Value[], kwargs: Record<string, Value>, e: Expr, label: string): Value {
    if (classes.has(mod.type)) return runMethod(mod, 'forward', args, kwargs, e, label);
    if (mod.type === 'Sequential') {
      const children = mod.fields.get('children'); let value = args[0];
      if (!Array.isArray(children)) return value;
      const count = Math.min(children.length, 2);
      for (let i = 0; i < count; i++) { const child = children[i]; if (module(child)) value = callModule(child, [value], {}, e, `${label}.block${i}`); }
      if (children.length > count && tensor(value)) {
        const lastGroup = [...groups.keys()].at(-1); if (lastGroup) groups.get(lastGroup)!.count = children.length - 1;
        const old = activeGroup; activeGroup = lastGroup;
        value = emit('repeat', `Repeat remaining ${children.length - count} blocks`, [value], value.axes, e, { count: children.length - count, independentWeights: true }); activeGroup = old;
      }
      return value;
    }
    return primitive(mod, args, kwargs, e, label);
  }
  function evaluate(e: Expr | undefined, env: Env, self?: Module, constructing = false): Value {
    if (!e) return undefined;
    if (e.type === 'literal') return e.value;
    if (e.type === 'name') return lookup(e.name!, env, self);
    if (e.type === 'list') return e.items?.map(item => evaluate(item, env, self, constructing));
    if (e.type === 'conditional') return evaluate(typeof evaluate(e.args?.[0], env, self) === 'boolean' && evaluate(e.args?.[0], env, self) ? e.left : e.right, env, self, constructing);
    if (e.type === 'subscript') {
      const value = evaluate(e.left, env, self, constructing), index = evaluate(e.right, env, self, constructing);
      return Array.isArray(value) && typeof index === 'number' ? value[index] : tensor(value) ? value : undefined;
    }
    if (e.type === 'boolean') { const v = e.items?.map(item => evaluate(item, env, self)) || []; if (e.operator === 'And' && v.includes(false)) return false; if (e.operator === 'Or' && v.includes(true)) return true; return v.every(value => typeof value === 'boolean') ? e.operator === 'And' ? v.every(Boolean) : v.some(Boolean) : undefined; }
    if (e.type === 'unary') { const v = evaluate(e.left, env, self); return e.operator === 'Not' && typeof v === 'boolean' ? !v : e.operator === 'USub' && typeof v === 'number' ? -v : undefined; }
    if (e.type === 'binary' || e.type === 'compare') {
      const a = evaluate(e.left, env, self, constructing), b = evaluate(e.right, env, self, constructing);
      if (e.type === 'compare') {
        if (e.operator === 'Is' || e.operator === 'IsNot') return e.operator === 'Is' ? a === b : a !== b;
        if ((typeof a === 'number' || typeof a === 'boolean') && (typeof b === 'number' || typeof b === 'boolean')) return e.operator === 'Eq' ? a === b : e.operator === 'NotEq' ? a !== b : e.operator === 'Lt' ? a < b : e.operator === 'LtE' ? a <= b : e.operator === 'Gt' ? a > b : a >= b;
        return undefined;
      }
      if (tensor(a) && tensor(b) && e.operator === 'Add') return emit('add', 'Residual add', [a, b], a.axes, e);
      if (typeof a === 'number' && typeof b === 'number') return e.operator === 'Add' ? a + b : e.operator === 'Sub' ? a - b : e.operator === 'Mult' ? a * b : e.operator === 'Div' ? a / b : e.operator === 'FloorDiv' ? Math.floor(a / b) : e.operator === 'Mod' ? a % b : undefined;
      return undefined;
    }
    if (e.type !== 'call') return undefined;
    const args = (e.args || []).flatMap(arg => { const value = evaluate(arg.type === 'spread' ? arg.left : arg, env, self, constructing); return arg.type === 'spread' && Array.isArray(value) ? value : [value]; });
    const kwargs = Object.fromEntries(Object.entries(e.keywords || {}).map(([name, expr]) => [name, evaluate(expr, env, self, constructing)]));
    const name = e.name || '', resolved = lookup(name, env, self);
    if (module(resolved)) return callModule(resolved, args, kwargs, e, name.replace(/^self\./, ''));
    const target = typeof resolved === 'string' ? resolved : name;
    if (target === 'isinstance') {
      const value = args[0], expected = args[1];
      if (expected === 'str') return typeof value === 'string' && !/^(?:F\.|torch\.|nn\.)/.test(value);
      if (expected === 'bool') return typeof value === 'boolean';
      if (expected === 'int' || expected === 'float') return typeof value === 'number';
      if (module(value) && typeof expected === 'string') return value.type === short(expected);
      if (tensor(value) && typeof expected === 'string') return expected.endsWith('Tensor');
      return undefined;
    }
    if (target === 'range') { const from = args.length > 1 ? num(args[0], 0) : 0, to = num(args[args.length > 1 ? 1 : 0], 0); return to - from <= 200 && to >= from ? Array.from({ length: to - from }, (_, i) => from + i) : []; }
    if (target === 'int') return num(args[0], 0); if (target === 'len') return Array.isArray(args[0]) ? args[0].length : undefined;
    if (target.endsWith('.append')) { const array = lookup(name.slice(0, -7), env, self); if (Array.isArray(array)) array.push(args[0]); return null; }
    if (target === '_get_clones' && module(args[0])) return Array.from({ length: Math.max(0, Math.min(100, num(args[1], 1))) }, () => args[0]);
    if (target === '_get_activation_fn') return args[0] === 'gelu' ? 'F.gelu' : 'F.relu';
    if (target === '_detect_is_causal_mask') return args[1] === true;
    if (name.startsWith('self.') && self && classes.get(self.type)?.methods[name.slice(5)]) return runMethod(self, name.slice(5), args, kwargs, e, name, constructing);
    if (classes.has(target)) return makeModule(target, args, kwargs, e);
    if (['Conv2d', 'BatchNorm2d', 'LayerNorm', 'ReLU', 'GELU', 'Dropout', 'Linear', 'Sequential', 'ModuleList', 'MaxPool2d', 'AvgPool2d', 'AdaptiveAvgPool2d', 'MultiheadAttention', 'Identity'].includes(short(target))) return makeModule(target, args, kwargs, e);
    if (program!.functions[target] && ['conv1x1', 'conv3x3', '_get_seq_len'].includes(target)) return execute(program!.functions[target].body, bind(program!.functions[target], args, kwargs, self), self, true).value;
    if (/\.(?:dim|size)$/.test(name)) {
      const value = lookup(name.replace(/\.(?:dim|size)$/, ''), env, self);
      if (tensor(value)) { if (name.endsWith('.dim')) return value.axes.length; const i = num(args[0], 0); return value.axes.at(i)?.size ?? value.axes.at(i)?.label; }
    }
    if (/^(?:torch\.)?flatten$/.test(target) && tensor(args[0])) {
      const x = args[0], start = num(args[1] ?? kwargs.start_dim, 0), axes = copy(x.axes.slice(0, start)), rest = x.axes.slice(start);
      axes.push(axis(rest.map(a => a.size ?? a.label).join('·'), rest.every(a => a.size !== null) ? rest.reduce((n, a) => n * a.size!, 1) : null)); return emit('flatten', 'Flatten', [x], axes, e, { startDim: start });
    }
    if (/^(?:F\.)?(?:relu|gelu)$/.test(target) && tensor(args[0])) return emit(target.endsWith('gelu') ? 'gelu' : 'relu', short(target), [args[0]], args[0].axes, e);
    if (!constructing && args.some(tensor) && !/^(?:torch\._|torch\.overrides|F\._|isinstance|hasattr|getattr|any|all)/.test(target)) notes.add(`Source helper remains unresolved: ${target} (${self?.type}; value=${String(resolved)})`);
    return undefined;
  }

  const cls = classes.get(family === 'resnet' ? 'ResNet' : 'Transformer')!, ctor = cls.methods.__init__, call: Expr = { type: 'call', text: `${cls.name}(source defaults)`, line: ctor.line, endLine: ctor.line };
  const variant = family === 'resnet' ? variants(project).find(v => entry.startsWith(`ResNet.${v.name}`))! : null;
  const kwargs: Record<string, Value> = preNorm ? { norm_first: true } : {};
  const root = makeModule(cls.name, variant ? [variant.block, variant.layers] : [], kwargs, call);
  const forward = cls.methods.forward;
  const args: Value[] = family === 'resnet' ? [input('Image', [axis('N'), axis('C', 3), axis('H'), axis('W')], forward)] : [input('Source tokens', [axis('S'), axis('N'), axis('D', root.fields.get('d_model'))], forward), input('Target tokens', [axis('T'), axis('N'), axis('D', root.fields.get('d_model'))], forward)];
  const output = runMethod(root, 'forward', args, {}, { type: 'call', text: `${cls.name}.forward`, line: forward.line, endLine: forward.line }, cls.name);
  if (!tensor(output)) throw new Error(`The declared ${cls.name}.forward output could not be resolved. Last operators: ${nodes.slice(-6).map(n => n.label).join(', ')}. Declared fields: ${[...root.fields].map(([name, value]) => `${name}:${module(value) ? value.type : Array.isArray(value) ? 'list' : typeof value}`).join(', ')}. ${[...notes].join('; ')}`);
  const outputId = id('output'); nodes.push({ id: outputId, label: 'Output', kind: 'output', flowRole: 'output', sourceLines: [forward.endLine], details: project.source.code.split('\n')[forward.endLine - 1]?.trim() || 'return output', shape: null, tensorAxes: output.axes, description: 'Final source-declared output of the selected model configuration.' }); link(output.id, outputId, output.name);
  const keep = new Set<string>(); function ancestors(nodeId: string) { if (keep.has(nodeId)) return; keep.add(nodeId); edges.filter(e => e.target === nodeId).forEach(e => ancestors(e.source)); } ancestors(outputId);
  // AST evaluation records Python call order, which differs from graph layout order.
  nodes.forEach((node, index) => { node.executionOrder = index; });
  let visible = nodes.filter(node => keep.has(node.id)), visibleEdges = edges.filter(e => keep.has(e.source) && keep.has(e.target));
  if (!detailed) {
    const replacements = new Map<string, string>();
    for (const [groupId, group] of groups) {
      const members = visible.filter(node => node.groupId === groupId); if (!members.length) continue;
      const last = members.at(-1)!, steps = members.flatMap(node => node.neural ? [node.neural] : []);
      const blockId = `${groupId}-summary`; members.forEach(node => replacements.set(node.id, blockId));
      visible.push({ id: blockId, executionOrder: members[0].executionOrder, label: `${group.label}${group.count > 1 ? ` × ${group.count}` : ''}`, kind: 'propagation', stream: group.scope, flowRole: 'result', programSteps: steps, tensorAxes: last.tensorAxes, sourceLines: sourceAt(group.source), details: group.source.text, shape: null,
        description: `Source-derived block containing ${steps.length} operator steps. ${group.count > 1 ? 'One representative layer is expanded, followed by the displayed repeat count; each layer has independent parameters.' : 'Play replays its internal operators in this same architecture.'}` });
    }
    visible = visible.filter(node => !replacements.has(node.id));
    for (const node of visible) {
      if (node.neural) node.neural = { ...node.neural, inputNodeIds: node.neural.inputNodeIds?.map(input => replacements.get(input) || input) };
      if (node.programSteps) node.programSteps = node.programSteps.map(step => ({ ...step, inputNodeIds: step.inputNodeIds?.map(input => replacements.get(input) || input) }));
    }
    visibleEdges = visibleEdges.map(e => ({ ...e, source: replacements.get(e.source) || e.source, target: replacements.get(e.target) || e.target })).filter((e, i, all) => e.source !== e.target && all.findIndex(other => other.source === e.source && other.target === e.target) === i);
  }
  visible.sort((a, b) => a.executionOrder! - b.executionOrder!);
  const encoder = root.fields.get('encoder'), decoder = root.fields.get('decoder');
  const configuration = variant ? `${variant.name} · ${variant.block} [${variant.layers.join(', ')}] · source factory` : `d_model=${root.fields.get('d_model')} · heads=${root.fields.get('nhead')} · encoder=${module(encoder) ? encoder.fields.get('num_layers') : '?'} / decoder=${module(decoder) ? decoder.fields.get('num_layers') : '?'} (declared defaults) · ${preNorm ? 'pre-norm override' : 'post-norm default'}`;
  return { entry, architecture: { title: variant?.name || 'Transformer', summary: `${configuration}. ${detailed ? 'Operator tensors' : 'Block overview'} with source-linked internal computation.`, mode: 'static', nodes: visible, edges: visibleEdges, limitations: [
    'Source-derived inference semantics, not execution of downloaded Python or checkpoint weights.',
    'Dropout uses inference identity. Attention expands the PyTorch operator contract; fused kernels and runtime dispatch are not simulated.',
    'Repeated stacks use explicitly labeled representative layers instead of inventing intermediate activation values.', ...notes,
  ] }, returns: [], cachedStates: [], configuration: { family, label: configuration, detail: detailed ? 'operators' : 'blocks', notes: [...notes] }, audit: { inputId, outputId, ...auditModelFlow(visible, visibleEdges, inputId, outputId), excluded: nodes.length - visible.length } };
}
