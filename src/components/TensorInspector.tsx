import { useMemo, useState } from 'react';
import { Braces, Grid2X2 } from 'lucide-react';
import type { TensorCellSelection, TensorSpec } from '../core/types';
import { makeIllustrativePreview } from '../core/tensors';
interface Props { spec: TensorSpec; cell: TensorCellSelection | null; illustrative: boolean; onCell: (selection: TensorCellSelection) => void }
export default function TensorInspector({ spec, cell, illustrative, onCell }: Props) {
  const preview = useMemo(() => makeIllustrativePreview(spec, { rows: 6, columns: 8, depth: spec.axes.length >= 3 ? 3 : 1 }), [spec]);
  const [slice, setSlice] = useState(0);
  const [rows, columns, depth] = preview.shape;
  const activeSlice = Math.max(0, cell?.nodeId === spec.nodeId ? Math.min(depth - 1, cell.depth) : Math.min(depth - 1, slice));
  const selected = cell?.nodeId === spec.nodeId ? cell : null;
  const value = selected ? preview.values[(selected.depth * rows + selected.row) * columns + selected.column] : null;
  return <section className="tensor-inspector" aria-label="Tensor element inspector">
    <div className="tensor-section-title"><Grid2X2 size={14} /><h3>Tensor inspection</h3><span className={`tensor-evidence ${illustrative ? 'demo' : ''}`}>{illustrative ? 'ILLUSTRATIVE' : spec.evidence === 'source' ? 'SOURCE SHAPE' : 'SYMBOLIC'}</span></div>
    <div className="tensor-shape-equation"><span>{spec.name}</span><code>{spec.notation}</code></div>
    <p className="tensor-explanation">{spec.explanation}</p>
    <div className="tensor-axes">{spec.axes.map((axis, i) => <span key={i}><b>{axis.label}</b>{axis.size === null ? 'unresolved' : axis.size.toLocaleString()}</span>)}</div>
    <div className="tensor-slice-heading"><span>{rows} × {columns} display sample</span>{depth > 1 && <label>Slice <select aria-label="Tensor depth slice" value={activeSlice} onChange={e => { const d = Number(e.target.value); setSlice(d); onCell({ nodeId: spec.nodeId, row: 0, column: 0, depth: d }); }}>{Array.from({ length: depth }, (_, d) => <option key={d} value={d}>{d}</option>)}</select></label>}</div>
    <div className="tensor-heatmap" role="group" aria-label={`${spec.name} tensor slice`} style={{ gridTemplateColumns: `repeat(${Math.max(1, columns)}, minmax(0,1fr))` }}>{preview.values.length === 0 && <span className="tensor-empty">Empty tensor: a source-declared axis has size 0.</span>}{Array.from({ length: depth ? rows * columns : 0 }, (_, i) => {
      const row = Math.floor(i / columns), column = i % columns;
      const v = preview.values[(activeSlice * rows + row) * columns + column];
      const active = selected?.row === row && selected?.column === column && selected?.depth === activeSlice;
      return <button key={i} className={active ? 'active' : ''} aria-pressed={active} aria-label={`Inspect tensor element ${row}, ${column}, ${activeSlice}`} style={{ backgroundColor: illustrative ? v >= 0 ? `rgba(177,132,235,${.14 + Math.abs(v) * .63})` : `rgba(85,183,175,${.14 + Math.abs(v) * .63})` : '#54456566' }} onClick={() => onCell({ nodeId: spec.nodeId, row, column, depth: activeSlice })} title={illustrative ? `${v.toFixed(4)} (illustrative)` : `Index [${row}, ${column}]; value not captured`}>{illustrative ? v.toFixed(1) : '·'}</button>;
    })}</div>
    <div className="tensor-element-detail"><Braces size={16} /><div><span>{selected ? `[${selected.row}, ${selected.column}${depth > 1 ? `, ${selected.depth}` : ''}]` : 'Select an element'}</span><strong>{selected ? illustrative ? value?.toFixed(5) : 'Value not captured' : 'Inspect a cell in either view'}</strong></div></div>
    {spec.axes.length > 3 && <p className="tensor-value-note">The display samples the first three axes. Additional axes are not expanded.</p>}<p className="tensor-value-note">{illustrative ? 'Numbers are deterministic local samples, not model weights or activations.' : 'Cells show tensor structure. No model was executed, so element values are unavailable.'}</p>
  </section>;
}
