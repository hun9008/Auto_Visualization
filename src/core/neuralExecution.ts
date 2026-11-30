import type { ArchitectureEdge, ArchitectureNode, NeuralStep, TensorCellSelection } from './types';
import type { ExecutionCell, ExecutionFrame, ExecutionPhase } from './execution';
import { neuralReference } from './neuralMath';

/** Operator contracts expanded at their source call sites. Values remain symbolic. */
export function neuralFrames(node: ArchitectureNode, incoming: ArchitectureEdge[], selected: TensorCellSelection | null): ExecutionFrame[] {
  const frames: ExecutionFrame[] = [], steps = node.programSteps || (node.neural ? [node.neural] : []);
  const output: ExecutionCell = { nodeId: node.id, row: selected?.nodeId === node.id ? selected.row : 0, column: selected?.nodeId === node.id ? selected.column : 0, depth: selected?.nodeId === node.id ? selected.depth : 0, role: 'output' };
  for (const [stepIndex, step] of steps.entries()) {
    const params = step.parameters, inputIds = [...new Set(step.inputNodeIds || (stepIndex > 0 ? [node.id] : incoming.map(e => e.source)))];
    const reads: ExecutionCell[] = inputIds.map(nodeId => ({ nodeId, role: 'input' }));
    const x = step.inputNames[0] || 'X', other = step.inputNames[1] || 'identity', n = output.row!, c = output.column!, h = output.depth!;
    const note = `Source-linked ${step.operator} contract · symbolic values · inference configuration.${node.programSteps ? ' Internal tensors are replayed within this block; choose the operator view to show each tensor separately.' : ''}`;
    function add(phase: ExecutionPhase, title: string, formula: string, description: string, highlights: ExecutionCell[] = [...reads, output]) {
      frames.push({ nodeId: node.id, phase, title: `${step.label} · ${title}`, formula, description, expression: step.expression, sourceLines: step.sourceLines, operands: step.inputNames, highlights, note, operatorStep: step, referenceExample: phase === 'write' ? neuralReference(step) : undefined,
        duration: phase === 'multiply' ? 800 : 900, transfers: ['multiply', 'accumulate', 'write'].includes(phase) ? highlights.filter(cell => cell.role !== 'output').map(from => ({ from, to: output, label: phase === 'multiply' ? '×' : phase === 'accumulate' ? 'Σ' : 'write' })) : [] });
    }
    const write = (formula: string) => add('write', 'write output', formula, 'Finish this operator before the next source operator consumes its result.');
    if (step.operator === 'conv2d') {
      const kh = Number(params.kernelH), kw = Number(params.kernelW), sh = Number(params.strideH), sw = Number(params.strideW), ph = Number(params.paddingH), pw = Number(params.paddingW), dh = Number(params.dilationH), dw = Number(params.dilationW), groups = Number(params.groups);
      add('select', 'select receptive field', `X[n,c,h·${sh} + u·${dh} − ${ph},w·${sw} + v·${dw} − ${pw}]`, `Slide a ${kh} × ${kw} kernel with stride ${sh} × ${sw}, padding ${ph} × ${pw}, dilation ${dh} × ${dw}, and ${groups} group(s). Indices outside the image are zero. The fourth image axis is folded in the 3D display.`);
      for (let term = 0; term < Math.min(3, kh * kw); term++) {
        const u = Math.floor(term / kw), v = term % kw;
        const pair = inputIds.map(nodeId => ({ nodeId, row: n, column: 0, role: 'term' as const }));
        add('multiply', `kernel term (${u},${v})`, `W[${c},0,${u},${v}] × X[${n},0,${h * sh + u * dh - ph},${v * dw - pw}]`, 'Multiply one kernel coefficient by its matching input pixel. Out-of-bounds input coordinates contribute zero.', [...pair, output]);
        add('accumulate', 'accumulate kernel contribution', `s ← s + W[${c},0,${u},${v}] × X[${n},0,${h * sh + u * dh - ph},${v * dw - pw}]`, 'Accumulate products over kernel positions and the input channels belonging to this output group.', [...pair, output]);
      }
      add('accumulate', 'reduce channels and kernel', `Y[n,o,h,w] = Σc∈group Σu<${kh} Σv<${kw} W[o,c,u,v] X[n,c,h·${sh}+u·${dh}−${ph},w·${sw}+v·${dw}−${pw}]${params.bias ? ' + b[o]' : ''}`, 'The first three spatial terms illustrate the index rule; continue through every kernel coefficient and grouped input channel.');
      write(`Y[${n},${c},${h},0] ← completed convolution${params.bias ? ' + bias' : ''}`);
    } else if (step.operator === 'batchnorm') {
      add('read', 'read running statistics', 'μ = running_mean[c]; σ² = running_var[c]', 'Inference BatchNorm reads the stored running statistics for each channel. Batch statistics are not recomputed in this reference configuration.');
      add('accumulate', 'center and normalize', `z = (${x} − μ) / sqrt(σ² + ${params.eps})`, 'Use the channel statistics for every batch and spatial location.');
      add('accumulate', 'scale and shift', 'Y = γ[c] · z + β[c]', 'Apply the channel affine parameters. Their values have not been loaded from a checkpoint.');
      write('Y[n,c,h,w] ← normalized channel value');
    } else if (step.operator === 'layernorm') {
      add('select', 'select normalized features', `row = ${x}[..., :]`, 'LayerNorm reduces the trailing normalized feature axis of each token independently.');
      add('accumulate', 'compute mean', 'μ = (1 / D) Σd X[...,d]', 'Use all features in this token, without mixing batch entries or tokens.');
      add('accumulate', 'compute variance', 'σ² = (1 / D) Σd (X[...,d] − μ)²', 'Use the population (biased) variance, as in PyTorch LayerNorm.');
      add('accumulate', 'normalize and affine', `Y[...,d] = (X[...,d] − μ) / sqrt(σ² + ${params.eps})${params.affine ? ' · γ[d] + β[d]' : ''}`, 'Normalize with epsilon, then apply the source-declared affine parameters when enabled.');
      write('Y[...,d] ← normalized token feature');
    } else if (step.operator === 'linear') {
      const projection = params.projection || 'W';
      add('select', 'select feature row and weight row', `Y[...,j] = Σi ${x}[...,i] ${projection}[j,i]${params.bias ? ' + b[j]' : ''}`, 'PyTorch Linear stores weights as [out_features, in_features]. Leading batch/token axes remain unchanged.');
      for (let k = 0; k < 3; k++) {
        const inputs = inputIds.map(nodeId => ({ nodeId, row: n, column: c, depth: step.axes.length >= 3 ? k : undefined, role: 'term' as const }));
        add('multiply', `projection term i=${k}`, `${x}[...,${k}] × ${projection}[j,${k}]`, 'Multiply one input feature by its coefficient. These are symbolic terms, not imported weight values.', [...inputs, output]);
      }
      add('accumulate', 'sum all feature terms', `s = Σi ${x}[...,i] ${projection}[j,i]`, 'Continue over the complete input-feature dimension after the three displayed example indices.');
      if (params.bias) add('accumulate', 'broadcast bias', 'Y[...,j] = s + b[j]', 'Add the same output-feature bias to every batch/token row.');
      write('Y[...,j] ← affine projection');
    } else if (step.operator === 'matmul') {
      const scores = params.attentionStage === 'scores';
      add('select', scores ? 'select query and key head' : 'select attention row and value column', scores ? 'S[n,head,q,k] = Σd Q[n,head,q,d] K[n,head,k,d]' : 'O[n,head,q,d] = Σk A[n,head,q,k] V[n,head,k,d]', scores ? 'Token pairs are compared within the same batch and head.' : 'Mix value vectors using the attention weights over source positions.');
      for (let k = 0; k < 3; k++) add('multiply', `dot-product term ${k}`, scores ? `Q[n,head,q,${k}] × K[n,head,k,${k}]` : `A[n,head,q,${k}] × V[n,head,${k},d]`, 'Multiply matching entries, then add this product to the output reduction.');
      add('accumulate', 'complete reduction', scores ? 'S = Σd Qd Kd' : 'O = Σk Ak Vk', 'Continue the reduction across the whole head dimension or source-token axis.');
      if (scores) add('accumulate', 'scale scores', `S ← S / sqrt(${params.headDimension})`, 'Scale by the square root of the query/key head width before applying masks or softmax.');
      write(scores ? 'S[n,head,q,k] ← scaled compatibility' : 'O[n,head,q,d] ← weighted value');
    } else if (step.operator === 'attention') {
      add('select', 'inspect masks', params.hasMask || params.causal ? 'M = attention / padding / causal mask' : 'mask = None; no positions are excluded', 'A boolean mask blocks forbidden keys; an additive mask changes logits. Causal masking blocks future keys when enabled.');
      add('accumulate', 'apply mask before softmax', params.hasMask || params.causal ? 'S_masked = S + M; blocked positions use −∞' : 'S_masked = S', 'Mask semantics are expanded from the attention operator contract at the source call. No runtime mask is fabricated.');
      write('S_masked ← logits ready for normalization');
    } else if (step.operator === 'softmax') {
      add('select', 'select key axis', 'm = max_k S[...,k]', 'Normalize source-key positions independently for each query, batch and attention head.');
      add('accumulate', 'subtract maximum', 'z_k = S_k − m', 'Subtract the maximum to avoid exponential overflow.');
      add('accumulate', 'exponentiate and sum', 'e_k = exp(z_k); Z = Σk e_k', 'Masked negative-infinity logits contribute zero probability.');
      write('A_k = e_k / Z');
    } else if (step.operator === 'maxpool' || step.operator === 'avgpool') {
      const average = step.operator === 'avgpool';
      add('select', 'select pooling window', params.adaptive ? 'window boundaries follow the declared output grid' : `window = ${params.kernelH} × ${params.kernelW}; stride = ${params.strideH} × ${params.strideW}`, 'Pooling treats each batch/channel plane separately.');
      add('accumulate', average ? 'sum input window' : 'compare window values', average ? 's = Σ(h,w)∈window X[n,c,h,w]' : 'm = max_(h,w)∈window X[n,c,h,w]', average ? 'Sum all contributing input pixels.' : 'Keep the maximum input value; no learned kernel is used.');
      write(average ? 'Y[n,c,h,w] = s / window_count' : 'Y[n,c,h,w] = m');
    } else if (step.operator === 'add') {
      add('select', 'read main and identity branches', `${x} + ${other}`, 'Both branch outputs feed this addition. A source-declared downsample projection aligns the identity branch when necessary.');
      add('accumulate', 'add corresponding elements', 'Y[index] = main[index] + identity[index]', 'Add matching feature coordinates before the subsequent activation or normalization.');
      write('Y ← residual sum');
    } else if (step.operator === 'relu' || step.operator === 'gelu') {
      add('select', 'read activation input', 'x = X[index]', 'Apply the nonlinearity independently at each feature coordinate.');
      write(step.operator === 'relu' ? 'Y[index] = max(0, x)' : params.approximate === 'tanh' ? 'Y = 0.5x (1 + tanh(√(2/π)(x + 0.044715x³)))' : 'Y = 0.5x (1 + erf(x / √2))');
    } else if (step.operator === 'dropout') {
      add('read', 'inference identity', 'training = false; Y = X', 'The selected inference reference does not sample dropout masks. Training-mode stochastic behavior is not claimed.'); write('Y[index] = X[index]');
    } else if (step.operator === 'repeat') {
      add('read', 'representative repeated layers', `H^(k+1) = Layer_k(H^k); repeat count = ${params.count}`, 'Each repeated layer uses its own declared parameter instance. The architecture shows a representative layer rather than claiming that one parameter set or one activation is shared.'); write('H_final ← output after the declared repetitions');
    } else if (step.operator === 'flatten') {
      add('select', 'preserve batch, flatten features', `flatten(start_dim=${params.startDim})`, 'Preserve the element order while merging the remaining channel and spatial axes.'); write('Y[n, c·H·W + h·W + w] = X[n,c,h,w]');
    } else if (step.operator === 'reshape') {
      add('select', params.concatenate ? 'concatenate attention heads' : 'split heads and permute axes', params.concatenate ? '[N, heads, L, d_head] → token layout [..., D]' : 'token layout [..., D] → [N, heads, L, D / heads]', 'This changes the indexing/layout while preserving the underlying feature values.'); write(`shape = [${step.axes.map(axis => axis.size ?? axis.label).join(' × ')}]`);
    }
  }
  return frames;
}
