/** Tiny deterministic educational operators. These never execute an imported model. */
export type DemoOperation = 'matmul' | 'softmax' | 'mlp' | 'attention';
export type NumericMatrix = number[][];
export interface CellReference { matrix: string; row: number; column: number }
export interface OperationMatrix { id: string; label: string; role: string; values: NumericMatrix; input: boolean }
export interface OperationFrame {
  phase: string;
  description: string;
  formula: string;
  visibleMatrixIds: string[];
  inputs: CellReference[];
  output: CellReference | null;
  reveals: CellReference[];
  calculation?: { left: number; right: number; product: number; accumulator: number; leftCell: CellReference; rightCell: CellReference };
}
export interface OperationDemo {
  id: DemoOperation; title: string; equation: string; explanation: string;
  matrices: OperationMatrix[]; frames: OperationFrame[];
  disclaimer: string;
}

export function validateMatrix(matrix: NumericMatrix, name = 'Matrix'): void {
  if (!Array.isArray(matrix) || !matrix.length || !Array.isArray(matrix[0]) || !matrix[0].length) throw new Error(`${name} must be a nonempty matrix.`);
  const columns = matrix[0].length;
  if (matrix.some(row => !Array.isArray(row) || row.length !== columns || row.some(value => typeof value !== 'number' || !Number.isFinite(value)))) {
    throw new Error(`${name} must be rectangular and contain only finite numbers.`);
  }
}
function finite(matrix: NumericMatrix): NumericMatrix { validateMatrix(matrix, 'Result'); return matrix; }
export function matmul(a: NumericMatrix, b: NumericMatrix): NumericMatrix {
  validateMatrix(a, 'Left matrix'); validateMatrix(b, 'Right matrix');
  if (a[0].length !== b.length) throw new Error('Matrix multiplication requires matching inner dimensions.');
  return finite(a.map(row => b[0].map((_, column) => row.reduce((sum, value, index) => sum + value * b[index][column], 0))));
}
export function transpose(matrix: NumericMatrix): NumericMatrix {
  validateMatrix(matrix); return matrix[0].map((_, column) => matrix.map(row => row[column]));
}
export function addBias(matrix: NumericMatrix, bias: number[]): NumericMatrix {
  validateMatrix(matrix);
  if (!Array.isArray(bias) || bias.length !== matrix[0].length || bias.some(value => !Number.isFinite(value))) throw new Error('Bias must contain one finite value per output column.');
  return finite(matrix.map(row => row.map((value, column) => value + bias[column])));
}
export function relu(matrix: NumericMatrix): NumericMatrix {
  validateMatrix(matrix); return matrix.map(row => row.map(value => Math.max(0, value)));
}
export function stableRowSoftmax(matrix: NumericMatrix): NumericMatrix {
  validateMatrix(matrix);
  return matrix.map(row => {
    const maximum = Math.max(...row);
    const exponentials = row.map(value => Math.exp(value - maximum));
    const total = exponentials.reduce((sum, value) => sum + value, 0);
    return exponentials.map(value => value / total);
  });
}
export function twoLayerMLP(x: NumericMatrix, w1: NumericMatrix, b1: number[], w2: NumericMatrix, b2: number[]) {
  const preactivation = addBias(matmul(x, w1), b1);
  const hidden = relu(preactivation);
  const output = addBias(matmul(hidden, w2), b2);
  return { preactivation, hidden, output };
}
export function scaledDotProductAttention(q: NumericMatrix, k: NumericMatrix, v: NumericMatrix) {
  validateMatrix(q, 'Q'); validateMatrix(k, 'K'); validateMatrix(v, 'V');
  if (q[0].length !== k[0].length) throw new Error('Q and K must have equal feature dimensions.');
  if (k.length !== v.length) throw new Error('K and V must have equal token counts.');
  const scale = Math.sqrt(q[0].length);
  const logits = finite(matmul(q, transpose(k)).map(row => row.map(value => value / scale)));
  const weights = stableRowSoftmax(logits);
  const output = matmul(weights, v);
  return { logits, weights, output, scale };
}
export function formatNumber(value: number): string {
  if (Math.abs(value) < 0.00005) return '0';
  return Number(value.toFixed(4)).toString();
}
const ref = (matrix: string, row: number, column: number): CellReference => ({ matrix, row, column });
const cell = (matrix: string, row: number, column: number) => `${matrix}[${row + 1},${column + 1}]`;
const DEMO_NOTE = 'Educational demo with computed local matrices. These values are not imported model weights or activations. Softmax, MLP and self-attention are not part of LightGCN propagation.';

export function buildOperationDemo(id: DemoOperation): OperationDemo {
  const matrices: OperationMatrix[] = [];
  const frames: OperationFrame[] = [];
  const add = (matrixId: string, values: NumericMatrix, input: boolean, role: string, label = matrixId) => {
    validateMatrix(values); matrices.push({ id: matrixId, label, role, input, values }); return values;
  };
  const values = (matrixId: string) => matrices.find(matrix => matrix.id === matrixId)!.values;
  const frame = (phase: string, description: string, formula: string, visibleMatrixIds: string[], inputs: CellReference[] = [], output: CellReference | null = null, reveals: CellReference[] = [], calculation?: OperationFrame['calculation']) => {
    frames.push({ phase, description, formula, visibleMatrixIds, inputs, output, reveals, calculation });
  };
  function multiply(leftId: string, rightId: string, outputId: string, phase: string, visible: string[], detailed = true, scale = 1) {
    const a = values(leftId), b = values(rightId);
    const result = matmul(a, b).map(row => row.map(value => value / scale));
    add(outputId, result, false, scale === 1 ? 'Matrix product' : 'Scaled scores');
    a.forEach((row, i) => b[0].forEach((_, j) => {
      let sum = 0;
      row.forEach((value, k) => {
        sum += value * b[k][j];
        if (detailed) {
          const final = k === row.length - 1;
          frame(phase, `Multiply term ${k + 1} of ${row.length} for ${cell(outputId, i, j)}. ${final ? 'The completed dot product is now revealed.' : 'The output stays masked until every term is accumulated.'}`,
            `${formatNumber(value)} × ${formatNumber(b[k][j])} = ${formatNumber(value * b[k][j])}; running sum = ${formatNumber(sum)}${scale === 1 ? '' : `; scale = √${row.length}`}`,
            visible, row.map((_, col) => ref(leftId, i, col)).concat(b.map((_, r) => ref(rightId, r, j))), ref(outputId, i, j), final ? [ref(outputId, i, j)] : [],
            { left: value, right: b[k][j], product: value * b[k][j], accumulator: sum, leftCell: ref(leftId, i, k), rightCell: ref(rightId, k, j) });
        }
      });
      if (!detailed) frame(phase, `Compute the dot product for ${cell(outputId, i, j)}${scale === 1 ? '.' : ` and divide by √${a[0].length}.`}`,
        `${row.map((value, k) => `(${formatNumber(value)} × ${formatNumber(b[k][j])})`).join(' + ')}${scale === 1 ? '' : `, then ÷ ${formatNumber(scale)}`} = ${formatNumber(result[i][j])}`,
        visible, row.map((_, col) => ref(leftId, i, col)).concat(b.map((_, r) => ref(rightId, r, j))), ref(outputId, i, j), [ref(outputId, i, j)]);
    }));
    return result;
  }
  function bias(productId: string, biasId: string, outputId: string, phase: string, visible: string[]) {
    const product = values(productId), biases = values(biasId)[0];
    const result = add(outputId, addBias(product, biases), false, 'Preactivation');
    result.forEach((row, i) => row.forEach((value, j) => frame(phase, 'Broadcast the bias across rows. Signed values remain visible before the activation.',
      `${cell(outputId, i, j)} = ${formatNumber(product[i][j])} + (${formatNumber(biases[j])}) = ${formatNumber(value)}`,
      visible, [ref(productId, i, j), ref(biasId, 0, j)], ref(outputId, i, j), [ref(outputId, i, j)])));
    return result;
  }
  function softmax(inputId: string, outputId: string, phase: string, visible: string[]) {
    const input = values(inputId), shiftedId = `${outputId}_shift`, expId = `${outputId}_exp`, sumId = `${outputId}_sum`;
    const maxima = input.map(row => Math.max(...row));
    const shifted = add(shiftedId, input.map((row, i) => row.map(value => value - maxima[i])), false, 'Subtract row maximum', 'Shifted');
    const exps = add(expId, shifted.map(row => row.map(value => Math.exp(value))), false, 'Exponentials', 'exp');
    const sums = add(sumId, exps.map(row => [row.reduce((sum, value) => sum + value, 0)]), false, 'Row totals', 'Row sum');
    const result = add(outputId, stableRowSoftmax(input), false, 'Normalized probabilities');
    const stage = [...visible, shiftedId, expId, sumId, outputId];
    input.forEach((row, i) => {
      frame(`${phase} · maximum`, 'Subtracting the row maximum avoids exponential overflow without changing the probabilities.', `max(row ${i + 1}) = ${formatNumber(maxima[i])}`, stage, row.map((_, j) => ref(inputId, i, j)));
      row.forEach((value, j) => frame(`${phase} · subtract`, 'Center this score by the maximum in its own row.', `${formatNumber(value)} − (${formatNumber(maxima[i])}) = ${formatNumber(shifted[i][j])}`, stage,
        [ref(inputId, i, j)], ref(shiftedId, i, j), [ref(shiftedId, i, j)]));
      row.forEach((_, j) => frame(`${phase} · exponential`, 'Exponentiate a nonpositive centered score.', `exp(${formatNumber(shifted[i][j])}) = ${formatNumber(exps[i][j])}`, stage,
        [ref(shiftedId, i, j)], ref(expId, i, j), [ref(expId, i, j)]));
      frame(`${phase} · row sum`, 'Sum the exponentials in this row only.', `${exps[i].map(formatNumber).join(' + ')} = ${formatNumber(sums[i][0])}`, stage,
        row.map((_, j) => ref(expId, i, j)), ref(sumId, i, 0), [ref(sumId, i, 0)]);
      row.forEach((_, j) => frame(`${phase} · divide`, 'Divide by the row total. The completed probabilities in each row sum to 1.', `${formatNumber(exps[i][j])} ÷ ${formatNumber(sums[i][0])} = ${formatNumber(result[i][j])}`, stage,
        [ref(expId, i, j), ref(sumId, i, 0)], ref(outputId, i, j), [ref(outputId, i, j)]));
    });
    return result;
  }
  let title = '', equation = '', explanation = '';
  if (id === 'matmul') {
    title = 'Matrix multiplication'; equation = 'C = A B'; explanation = 'A row meets a B column. Multiply matching terms and accumulate their sum into one output cell.';
    add('A', [[1, -2, .5], [0, 1, 2]], true, 'Left input · 2 × 3');
    add('B', [[2, 1], [-1, 3], [4, -2]], true, 'Right input · 3 × 2');
    frame('Ready', 'Choose Play or Step to compute the first output cell. No output has been calculated yet.', 'C[i,j] = Σₖ A[i,k] B[k,j]', ['A', 'B', 'C']);
    multiply('A', 'B', 'C', 'Multiply and accumulate', ['A', 'B', 'C']);
  } else if (id === 'softmax') {
    title = 'Stable row softmax'; equation = 'Pᵢⱼ = exp(Xᵢⱼ − max Xᵢ) / Σₖ exp(Xᵢₖ − max Xᵢ)'; explanation = 'Track row maxima, centered logits, exponentials, row totals, and normalized probabilities. Even scores near 1000 stay stable.';
    add('X', [[1000, 1001, 1002], [-1, 0, 1]], true, 'Input scores');
    frame('Ready', 'Each row is normalized independently. No probabilities have been revealed yet.', 'Subtract max → exp → sum → divide', ['X', 'P']);
    softmax('X', 'P', 'Softmax', ['X']);
  } else if (id === 'mlp') {
    title = 'Two-layer MLP'; equation = 'Y = ReLU(X W₁ + b₁) W₂ + b₂'; explanation = 'Follow the first affine transform, signed preactivations, ReLU zeros, and a second affine transform.';
    add('X', [[1, -1], [.5, 2]], true, 'Demo input'); add('W1', [[.5, -1, 1], [1, .5, -.5]], true, 'First weights', 'W₁'); add('b1', [[.1, 0, -.2]], true, 'First bias', 'b₁');
    add('W2', [[1, -.5], [.5, 1], [-1, .75]], true, 'Second weights', 'W₂'); add('b2', [[.2, -.1]], true, 'Second bias', 'b₂');
    frame('Ready', 'A compact two-layer feed-forward example. Weights and inputs are educational constants.', equation, ['X', 'W1', 'b1', 'Z1']);
    multiply('X', 'W1', 'T1', 'First matrix product', ['X', 'W1', 'T1']);
    const preactivation = bias('T1', 'b1', 'Z1', 'First bias', ['T1', 'b1', 'Z1']);
    const hidden = add('H', relu(preactivation), false, 'ReLU activation');
    hidden.forEach((row, i) => row.forEach((value, j) => frame('ReLU', 'Keep positive values and replace negative preactivations with zero.', `max(0, ${formatNumber(preactivation[i][j])}) = ${formatNumber(value)}`, ['Z1', 'H'],
      [ref('Z1', i, j)], ref('H', i, j), [ref('H', i, j)])));
    multiply('H', 'W2', 'T2', 'Second matrix product', ['H', 'W2', 'T2']);
    bias('T2', 'b2', 'Y', 'Output bias', ['T2', 'b2', 'Y']);
  } else {
    title = 'Scaled dot-product self-attention'; equation = 'Q = XWQ · K = XWK · V = XWV · Y = softmax(QKᵀ / √d) V'; explanation = 'Project one token matrix into queries, keys and values, compare tokens, normalize attention rows, and blend value vectors.';
    add('X', [[1, 0], [0, 1], [1, 1]], true, 'Three tokens · two features');
    add('WQ', [[1, .5], [0, 1]], true, 'Query weights', 'WQ'); add('WK', [[.5, 1], [1, -.5]], true, 'Key weights', 'WK'); add('WV', [[1, -1], [.5, 1]], true, 'Value weights', 'WV');
    frame('Ready', 'A single attention head with no mask, residual, normalization or positional encoding. This is not an imported model trace.', equation, ['X', 'WQ', 'WK', 'WV']);
    multiply('X', 'WQ', 'Q', 'Project queries', ['X', 'WQ', 'Q'], false);
    multiply('X', 'WK', 'K', 'Project keys', ['X', 'WK', 'K'], false);
    multiply('X', 'WV', 'V', 'Project values', ['X', 'WV', 'V'], false);
    add('KT', transpose(values('K')), false, 'Transposed keys', 'Kᵀ');
    values('K').forEach((row, i) => row.forEach((_, j) => frame('Transpose keys', 'Move a key feature to its transposed position.', `Kᵀ[${j + 1},${i + 1}] = K[${i + 1},${j + 1}]`, ['K', 'KT'], [ref('K', i, j)], ref('KT', j, i), [ref('KT', j, i)])));
    multiply('Q', 'KT', 'S', 'Scaled token scores', ['Q', 'KT', 'S'], false, Math.sqrt(values('Q')[0].length));
    softmax('S', 'A', 'Attention softmax', ['S']);
    multiply('A', 'V', 'Y', 'Weighted value mixture', ['A', 'V', 'Y']);
  }
  const final = frames.at(-1)!;
  const outputId = id === 'matmul' ? 'C' : id === 'softmax' ? 'P' : 'Y';
  frame('Complete', 'Every displayed output cell is computed. Pick any cell to inspect its value or jump back to its calculation.', `${outputId} is complete`, id === 'attention' ? ['A', 'V', 'Y'] : id === 'mlp' ? ['X', 'Z1', 'H', 'Y'] : final.visibleMatrixIds);
  return { id, title, equation, explanation, matrices, frames, disclaimer: DEMO_NOTE };
}
