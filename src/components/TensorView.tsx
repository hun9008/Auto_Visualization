import { useEffect, useMemo, useRef, useState } from 'react';
import { Crosshair, Focus, Hand, Minus, Move3D, Plus, RotateCcw } from 'lucide-react';
import type { ArchitectureEdge, ArchitectureNode, TensorCellSelection, TensorSpec } from '../core/types';
import { kindColors, layoutGraph } from '../core/layout';
import { makeIllustrativePreview } from '../core/tensors';
import { matchesExecutionCell, type ExecutionCell, type ExecutionFrame } from '../core/execution';
interface Props {
  specs: TensorSpec[]; nodes: ArchitectureNode[]; edges: ArchitectureEdge[]; selected: string | null;
  cell: TensorCellSelection | null; illustrative: boolean; onIllustrative: (value: boolean) => void;
  onSelect: (id: string) => void; onCell: (cell: TensorCellSelection) => void;
  execution?: { frame: ExecutionFrame; progress: number; index: number; playing: boolean; visited: Set<string> };
}
type Vec3 = { x: number; y: number; z: number };
type Vec2 = { x: number; y: number; depth: number };
const CELL = 17;
function project(p: Vec3, yaw: number, pitch: number): Vec2 {
  const x = p.x * Math.cos(yaw) + p.z * Math.sin(yaw);
  const z = -p.x * Math.sin(yaw) + p.z * Math.cos(yaw);
  return { x, y: p.y * Math.cos(pitch) - z * Math.sin(pitch), depth: p.y * Math.sin(pitch) + z * Math.cos(pitch) };
}
function polygon(points: Vec2[]) { return points.map(p => `${p.x.toFixed(2)},${p.y.toFixed(2)}`).join(' '); }
function mean(points: Vec2[]) { return points.reduce((sum, p) => sum + p.depth, 0) / points.length; }
function cellFaces(origin: Vec3, thickness: number, yaw: number, pitch: number) {
  const x0 = origin.x, x1 = x0 + CELL - 1.4, y0 = origin.y, y1 = y0 + CELL - 1.4, z0 = origin.z, z1 = z0 + thickness - 1;
  const face = (points: Vec3[], tone: number) => ({ points: points.map(p => project(p, yaw, pitch)), tone });
  const x = -Math.sin(yaw) * Math.cos(pitch) > 0 ? x1 : x0;
  const y = Math.sin(pitch) > 0 ? y1 : y0;
  const z = Math.cos(yaw) * Math.cos(pitch) > 0 ? z1 : z0;
  return [
    face([{ x, y: y0, z: z0 }, { x, y: y1, z: z0 }, { x, y: y1, z: z1 }, { x, y: y0, z: z1 }], .57),
    face([{ x: x0, y, z: z0 }, { x: x1, y, z: z0 }, { x: x1, y, z: z1 }, { x: x0, y, z: z1 }], .74),
    face([{ x: x0, y: y0, z }, { x: x1, y: y0, z }, { x: x1, y: y1, z }, { x: x0, y: y1, z }], 1),
  ].sort((a, b) => mean(a.points) - mean(b.points));
}
export default function TensorView({ specs, nodes, edges, selected, cell, illustrative, onIllustrative, onSelect, onCell, execution }: Props) {
  const root = useRef<HTMLDivElement>(null);
  const [viewport, setViewport] = useState({ width: 900, height: 550 });
  const [yaw, setYaw] = useState(-.35), [pitch, setPitch] = useState(-.16);
  const [zoom, setZoom] = useState(1), [pan, setPan] = useState({ x: 0, y: 0 });
  const [mode, setMode] = useState<'orbit' | 'pan'>('orbit');
  const [hover, setHover] = useState<{ name: string; row: number; column: number; depth: number; value: number } | null>(null);
  const drag = useRef<{ x: number; y: number; yaw: number; pitch: number; px: number; py: number; mode: 'orbit' | 'pan' } | null>(null);
  useEffect(() => {
    if (!root.current || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(([entry]) => { if (entry.contentRect.width && entry.contentRect.height) setViewport({ width: entry.contentRect.width, height: entry.contentRect.height }); });
    observer.observe(root.current); return () => observer.disconnect();
  }, []);
  const scene = useMemo(() => {
    const layout = layoutGraph(nodes, edges);
    const tensors = specs.map(spec => {
      const position = layout.positions.get(spec.nodeId) || { x: 0, y: 0 };
      const preview = makeIllustrativePreview(spec, { rows: 6, columns: 8, depth: spec.axes.length >= 3 ? 3 : 1 });
      const [rows, columns, depth] = preview.shape;
      const origin = { x: (position.x + 106 - layout.width / 2) * .9 - columns * CELL / 2, y: (position.y + 49 - layout.height / 2) * 1.45 - rows * CELL / 2, z: -depth * CELL * .6 / 2 };
      const thickness = depth > 1 ? CELL * .65 : CELL * .5;
      const corners = [0, 1].flatMap(x => [0, 1].flatMap(y => [0, 1].map(z => project({ x: origin.x + columns * CELL * x, y: origin.y + rows * CELL * y, z: origin.z + depth * thickness * z }, yaw, pitch))));
      const center = project({ x: origin.x + columns * CELL / 2, y: origin.y + rows * CELL / 2, z: origin.z + depth * thickness / 2 }, yaw, pitch);
      const minX = Math.min(...corners.map(p => p.x)), maxX = Math.max(...corners.map(p => p.x));
      const minY = Math.min(...corners.map(p => p.y)), maxY = Math.max(...corners.map(p => p.y));
      const cells = Array.from({ length: rows * columns * depth }, (_, i) => {
        const d = Math.floor(i / (rows * columns)), r = Math.floor(i / columns) % rows, c = i % columns;
        const cellOrigin = { x: origin.x + c * CELL, y: origin.y + r * CELL, z: origin.z + d * thickness };
        return { row: r, column: c, depth: d, value: preview.values[i], center: project({ x: cellOrigin.x + CELL / 2, y: cellOrigin.y + CELL / 2, z: cellOrigin.z + thickness }, yaw, pitch), faces: cellFaces(cellOrigin, thickness, yaw, pitch), order: project(cellOrigin, yaw, pitch).depth };
      }).sort((a, b) => a.order - b.order);
      return { spec, preview, center, minX, maxX, minY, maxY, cells, color: kindColors[nodes.find(n => n.id === spec.nodeId)?.kind || 'operation'] };
    });
    const bounds = { minX: Math.min(0, ...tensors.map(t => t.minX - 70)), maxX: Math.max(1, ...tensors.map(t => t.maxX + 70)), minY: Math.min(0, ...tensors.map(t => t.minY - 45)), maxY: Math.max(1, ...tensors.map(t => t.maxY + 78)) };
    return { tensors: tensors.sort((a, b) => a.center.depth - b.center.depth), bounds };
  }, [specs, nodes, edges, yaw, pitch]);
  const { bounds } = scene;
  const center = { x: (bounds.minX + bounds.maxX) / 2, y: (bounds.minY + bounds.maxY) / 2 };
  const fitScale = Math.min((viewport.width - 60) / (bounds.maxX - bounds.minX), (viewport.height - 105) / (bounds.maxY - bounds.minY), 1.4);
  const scale = Math.max(.05, fitScale) * zoom;
  const offset = { x: viewport.width / 2 - center.x * scale + pan.x, y: viewport.height / 2 - center.y * scale + pan.y - 8 };
  const index = new Map(scene.tensors.map(t => [t.spec.nodeId, t]));
  const connected = new Set(edges.filter(e => e.source === selected || e.target === selected).flatMap(e => [e.source, e.target]));
  function focusSelection() {
    const tensor = selected ? index.get(selected) : scene.tensors[0]; if (!tensor) return;
    const nextZoom = Math.min(6, Math.max(1, 1.25 / Math.max(.05, fitScale)));
    const nextScale = Math.max(.05, fitScale) * nextZoom;
    setZoom(nextZoom); setPan({ x: (center.x - tensor.center.x) * nextScale, y: (center.y - tensor.center.y) * nextScale });
  }
  useEffect(() => {
    if (zoom <= 1.1 || !selected) return;
    const tensor = index.get(selected); if (tensor) setPan({ x: (center.x - tensor.center.x) * scale, y: (center.y - tensor.center.y) * scale });
    // Follow walkthrough selection without changing a manually chosen camera scale.
  }, [selected]);
  function fitAll() { setZoom(1); setPan({ x: 0, y: 0 }); }
  function locate(reference: ExecutionCell) {
    const tensor = index.get(reference.nodeId); if (!tensor) return null;
    const matching = tensor.cells.filter(c => matchesExecutionCell(reference, tensor.spec.nodeId, c.row, c.column, c.depth));
    if (!matching.length) return null;
    return { x: matching.reduce((sum, c) => sum + c.center.x, 0) / matching.length, y: matching.reduce((sum, c) => sum + c.center.y, 0) / matching.length };
  }
  // Geometry and cell markup change on source steps, selection or camera edits.
  // Per-frame progress only moves packets, keeping large operator views responsive.
  const tensorElements = useMemo(() => scene.tensors.map(tensor => {
            const active = selected === tensor.spec.nodeId;
            const flowRole = nodes.find(node => node.id === tensor.spec.nodeId)?.flowRole;
            const displayRole = flowRole === 'entry' ? 'INPUT GROUP' : flowRole === 'return' ? 'METHOD RESULT' : flowRole === 'argument' ? 'BOUND ARGUMENT' : flowRole === 'output' ? 'FINAL OUTPUT' : flowRole === 'state' ? 'MODEL STATE' : tensor.spec.role === 'intermediate' && !edges.some(edge => edge.target === tensor.spec.nodeId) ? 'INPUT STATE' : tensor.spec.role.toUpperCase();
            const labelScale = Math.max(.15, scale);
            const compact = scale < .7;
            const computing = execution?.frame.nodeId === tensor.spec.nodeId;
            return <g key={tensor.spec.nodeId} data-tensor-id={tensor.spec.nodeId} data-execution-state={computing ? execution?.frame.phase : execution?.visited.has(tensor.spec.nodeId) ? 'visited' : 'pending'} className={`tensor-volume ${active ? 'selected' : ''} ${computing ? 'execution-current' : ''}`} opacity={!selected || active || connected.has(tensor.spec.nodeId) ? 1 : .76}>
              {computing && <g className="tensor-compute-halo"><rect x={tensor.minX - 7} y={tensor.minY - 7} width={tensor.maxX - tensor.minX + 14} height={tensor.maxY - tensor.minY + 14} rx="5" fill="#efb36b" fillOpacity=".035" stroke="#eab974" strokeWidth={1 / scale} strokeOpacity=".65" /><text className="tensor-compute-label" x={tensor.center.x} y={tensor.minY - 25 / labelScale} textAnchor="middle" fontSize={9 / labelScale}>{execution.frame.phase.toUpperCase()}</text></g>}
              {tensor.cells.length === 0 && <g><rect x={tensor.center.x - 20} y={tensor.center.y - 15} width="40" height="30" fill="none" stroke={tensor.color} strokeDasharray="3 2" /><text x={tensor.center.x} y={tensor.center.y + 3} textAnchor="middle" fill={tensor.color} fontSize="9">empty</text></g>}
              {tensor.cells.map(c => {
                const picked = cell?.nodeId === tensor.spec.nodeId && cell.row === c.row && cell.column === c.column && cell.depth === c.depth;
                const highlights = execution?.frame.highlights.filter(reference => matchesExecutionCell(reference, tensor.spec.nodeId, c.row, c.column, c.depth)) || [];
                const role = highlights.some(h => h.role === 'term') ? 'term' : highlights.some(h => h.role === 'output') ? 'output' : highlights.length ? 'input' : null;
                const fill = role === 'term' ? '#ffe4ab' : role === 'output' ? '#f5b96d' : role === 'input' ? '#80d4cf' : illustrative ? c.value >= 0 ? '#ba92fa' : '#68c6bd' : tensor.color;
                const intensity = role ? .95 : illustrative ? .22 + Math.abs(c.value) * .72 : active ? .65 : .48;
                return <g key={`${c.row}-${c.column}-${c.depth}`} data-cell-index={`${c.row},${c.column},${c.depth}`} className={`tensor-cell ${picked ? 'picked' : ''} ${role ? `execution-${role}` : ''}`} role="button" tabIndex={-1} aria-label={`${tensor.spec.name} element ${c.row}, ${c.column}, ${c.depth}`} onPointerDown={e => e.stopPropagation()} onClick={e => { e.stopPropagation(); onSelect(tensor.spec.nodeId); onCell({ nodeId: tensor.spec.nodeId, row: c.row, column: c.column, depth: c.depth }); }} onMouseEnter={() => setHover({ name: tensor.spec.name, row: c.row, column: c.column, depth: c.depth, value: c.value })} onMouseLeave={() => setHover(null)}>
                  {c.faces.map((face, j) => <polygon key={j} points={polygon(face.points)} fill={fill} fillOpacity={intensity * face.tone} stroke={picked ? '#fff1ca' : fill} strokeOpacity={picked ? 1 : .22} strokeWidth={picked ? 1.7 : .45} />)}
                  <title>{`${tensor.spec.name}[${c.row}, ${c.column}${tensor.preview.shape[2] > 1 ? `, ${c.depth}` : ''}]${illustrative ? ` = ${c.value.toFixed(4)} (illustrative)` : ' · value not captured'}`}</title>
                </g>;
              })}
              <g className="tensor-label" role="button" tabIndex={0} aria-label={`Select tensor ${tensor.spec.name}`} aria-pressed={active} onPointerDown={e => e.stopPropagation()} onClick={() => onSelect(tensor.spec.nodeId)} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect(tensor.spec.nodeId); } }}>
                {(!compact || active) && <text x={tensor.center.x} y={tensor.minY - 12 / labelScale} textAnchor="middle" fill={tensor.color} fontSize={9 / labelScale} fontFamily="monospace" letterSpacing=".8">{displayRole}</text>}
                <text className="tensor-name" x={tensor.center.x} y={tensor.maxY + 17 / labelScale} textAnchor="middle" fill={active ? '#f4e9ff' : '#c2b9d3'} fontSize={12 / labelScale} fontWeight={active ? 650 : 450}>{tensor.spec.name.length > (compact && !active ? 9 : 25) ? tensor.spec.name.slice(0, compact && !active ? 8 : 24) + '…' : tensor.spec.name}</text>
                {(!compact || active) && <text x={tensor.center.x} y={tensor.maxY + 32 / labelScale} textAnchor="middle" fill={active ? '#c0a1e5' : '#80738f'} fontSize={10 / labelScale} fontFamily="monospace">{tensor.spec.notation.length > (compact ? 14 : 34) ? tensor.spec.notation.slice(0, compact ? 13 : 33) + '…' : tensor.spec.notation}</text>}
                {!compact && <text x={tensor.center.x} y={tensor.maxY + 47 / labelScale} textAnchor="middle" fill="#72657f" fontSize={9 / labelScale} fontFamily="monospace">{tensor.spec.sourceLines.length ? `L${tensor.spec.sourceLines[0]} · ` : ''}{tensor.spec.operation.slice(0, 23)}</text>}
              </g>
            </g>;
          }), [scene, edges, selected, cell, illustrative, scale, execution?.frame, execution?.index, onSelect, onCell]);
  return <div className="tensor-workspace">
    <div className="tensor-mode-bar"><div><span className={`tensor-provenance ${illustrative ? 'illustrative' : ''}`}><span className="tiny-dot" />{illustrative ? 'ILLUSTRATIVE VALUES' : execution ? 'SOURCE PROCEDURE' : 'SYMBOLIC TENSOR VIEW'}</span><span className="tensor-mode-detail">{illustrative ? 'Independent samples · animation follows symbolic indices' : execution ? 'Symbolic indices · exact source · no runtime values' : 'Source dimensions when available · unknown axes stay symbolic'}</span></div><label className="illustrative-toggle"><input type="checkbox" checked={illustrative} onChange={e => onIllustrative(e.target.checked)} /><span />Illustrative values</label></div>
    <div className="tensor-scene" ref={root}>
      <div className="tensor-scene-heading"><span>{execution ? 'TENSOR ARCHITECTURE · SOURCE REPLAY' : 'TENSOR PIPELINE'}</span><span>{specs.length} tensors / {edges.length} dependencies</span></div>
      <svg viewBox={`0 0 ${viewport.width} ${viewport.height}`} className="tensor-svg" role="group" aria-label="Interactive 3D tensor pipeline" onPointerDown={e => {
        if (e.button !== 0) return;
        drag.current = { x: e.clientX, y: e.clientY, yaw, pitch, px: pan.x, py: pan.y, mode: e.shiftKey ? 'pan' : mode };
        e.currentTarget.setPointerCapture(e.pointerId);
      }} onPointerMove={e => {
        const start = drag.current; if (!start) return;
        if (start.mode === 'pan') setPan({ x: start.px + e.clientX - start.x, y: start.py + e.clientY - start.y });
        else { setYaw(Math.max(-1.25, Math.min(1.25, start.yaw + (e.clientX - start.x) * .005))); setPitch(Math.max(-1.1, Math.min(.7, start.pitch + (e.clientY - start.y) * .005))); }
      }} onPointerUp={() => { drag.current = null; }} onPointerCancel={() => { drag.current = null; }}>
        <defs>
          <pattern id="tensor-dots" width="22" height="22" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r=".75" fill="#3b3b505e" /></pattern>
          <radialGradient id="tensor-glow"><stop offset="0" stopColor="#575484" stopOpacity=".14" /><stop offset="1" stopColor="#161722" stopOpacity="0" /></radialGradient>
          <marker id="tensor-edge-tip" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6" fill="#7f739a" /></marker>
        </defs>
        <rect width={viewport.width} height={viewport.height} fill="url(#tensor-dots)" /><ellipse cx={viewport.width / 2} cy={viewport.height / 2} rx={viewport.width * .5} ry={viewport.height * .5} fill="url(#tensor-glow)" />
        <g transform={`translate(${offset.x} ${offset.y}) scale(${scale})`}>
          {edges.map((edge, i) => {
            const from = index.get(edge.source), to = index.get(edge.target); if (!from || !to) return null;
            const active = execution ? edge.target === execution.frame.nodeId && execution.frame.highlights.some(cell => cell.nodeId === edge.source) : edge.source === selected || edge.target === selected;
            const sx = from.maxX + 8, sy = from.center.y, tx = to.minX - 9, ty = to.center.y;
            const bend = Math.max(30, Math.abs(tx - sx) * .45);
            return <path key={`${edge.source}-${edge.target}-${i}`} className={active && !execution ? 'tensor-flow-active' : ''} d={`M${sx},${sy} C${sx + bend},${sy} ${tx - bend},${ty} ${tx},${ty}`} stroke={active ? '#bc9ef3' : edge.kind === 'return' ? '#78c9b7' : '#585469'} strokeDasharray={edge.kind === 'state' ? '5 4' : undefined} strokeWidth={active ? 1.8 : 1.2} fill="none" opacity={selected && !active ? .3 : .8} markerEnd="url(#tensor-edge-tip)"><title>{edge.label || 'Observed source dependency'}</title></path>;
          })}
          {tensorElements}
          {execution?.frame.transfers.map((transfer, i) => {
            const from = locate(transfer.from), to = locate(transfer.to); if (!from || !to) return null;
            const t = execution.progress, same = transfer.from.nodeId === transfer.to.nodeId;
            const bend = same ? 40 : Math.max(25, Math.abs(to.x - from.x) * .35);
            const c1 = { x: from.x + bend, y: from.y - (same ? 45 : 0) }, c2 = { x: to.x - bend, y: to.y - (same ? 45 : 0) };
            const point = { x: (1-t)**3 * from.x + 3*(1-t)**2*t*c1.x + 3*(1-t)*t*t*c2.x + t**3*to.x, y: (1-t)**3 * from.y + 3*(1-t)**2*t*c1.y + 3*(1-t)*t*t*c2.y + t**3*to.y };
            return <g className="tensor-packet" data-testid="tensor-computation-packet" key={`${execution.index}-${i}`} transform={`translate(${point.x} ${point.y})`}><circle r={5 / Math.max(.3, scale)} fill="#ffd79a" stroke="#fff0c9" strokeWidth={1 / scale} /><text x={9 / scale} y={-6 / scale} fontSize={11 / scale} fill="#ffe1ac" fontFamily="monospace">{transfer.label}</text></g>;
          })}
        </g>
        <g className="tensor-axis" transform={`translate(32 ${viewport.height - 45})`}>
          {[{ p: { x: 25, y: 0, z: 0 }, label: 'x', color: '#ac8cda' }, { p: { x: 0, y: -25, z: 0 }, label: 'y', color: '#78b0d1' }, { p: { x: 0, y: 0, z: 25 }, label: 'z', color: '#7cbca3' }].map(axis => { const p = project(axis.p, yaw, pitch); return <g key={axis.label}><line x1="0" y1="0" x2={p.x} y2={p.y} stroke={axis.color} /><text x={p.x + 5} y={p.y + 3} fill={axis.color} fontSize="10">{axis.label}</text></g>; })}
        </g>
      </svg>
      <div className="tensor-hover" aria-live="polite">{hover ? <><code>{hover.name}[{hover.row}, {hover.column}{specs.find(s => s.name === hover.name)?.axes.length === 3 ? `, ${hover.depth}` : ''}]</code><span>{illustrative ? `${hover.value.toFixed(4)} · illustrative` : 'Value not captured'}</span></> : <span>Drag to {mode === 'orbit' ? 'rotate' : 'pan'} · click a cell to inspect · Shift-drag to pan</span>}</div>
      <div className="tensor-camera-controls"><div className="camera-modes"><button className={mode === 'orbit' ? 'active' : ''} onClick={() => setMode('orbit')} aria-label="Rotate tensors" aria-pressed={mode === 'orbit'}><Move3D size={16} /></button><button className={mode === 'pan' ? 'active' : ''} onClick={() => setMode('pan')} aria-label="Pan tensors" aria-pressed={mode === 'pan'}><Hand size={16} /></button></div><i /><button aria-label="Zoom tensors out" onClick={() => setZoom(z => Math.max(.5, z - .3))}><Minus size={16} /></button><span>{Math.round(scale * 100)}%</span><button aria-label="Zoom tensors in" onClick={() => setZoom(z => Math.min(6, z + .3))}><Plus size={16} /></button><i /><button aria-label="Focus selected tensor" onClick={focusSelection}><Crosshair size={16} /></button><button aria-label="Fit all tensors" onClick={fitAll}><Focus size={16} /></button><button aria-label="Reset tensor camera" onClick={() => { setYaw(-.35); setPitch(-.16); fitAll(); }}><RotateCcw size={15} /></button></div>
    </div>
    <div className={`tensor-legend ${illustrative ? 'numeric' : ''}`}><span className="tensor-legend-colors"><i />{illustrative ? '−1' : 'Input'}<i />{illustrative ? '0' : 'Hidden'}<i />{illustrative ? '+1' : 'Output'}</span><span>{illustrative ? 'Synthetic values for inspection only' : 'Sampled diagram extents; no runtime values'}</span></div>
  </div>;
}
