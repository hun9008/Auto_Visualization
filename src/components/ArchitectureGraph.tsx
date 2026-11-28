import { useEffect, useMemo, useRef, useState } from 'react';
import { Focus, Minus, Plus, MousePointer2 } from 'lucide-react';
import type { ArchitectureEdge, ArchitectureNode } from '../core/types';
import { kindColors, kindLabels, layoutGraph } from '../core/layout';
interface Props { nodes: ArchitectureNode[]; edges: ArchitectureEdge[]; selected: string | null; onSelect: (id: string) => void }
export default function ArchitectureGraph({ nodes, edges, selected, onSelect }: Props) {
  const { positions, width, height } = useMemo(() => layoutGraph(nodes, edges), [nodes, edges]);
  const [zoom, setZoom] = useState(1), [pan, setPan] = useState({ x: 0, y: 0 });
  const container = useRef<HTMLDivElement>(null);
  const [viewport, setViewport] = useState({ width: 850, height: 550 });
  useEffect(() => {
    if (!container.current || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry.contentRect.width && entry.contentRect.height) setViewport({ width: entry.contentRect.width, height: entry.contentRect.height });
    });
    observer.observe(container.current); return () => observer.disconnect();
  }, []);
  useEffect(() => {
    const position = selected ? positions.get(selected) : null;
    if (position) setPan({ x: viewport.width / 2 - (position.x + 106) * zoom, y: viewport.height / 2 - (position.y + 49) * zoom });
    // Selection changes reveal the selected operation at the current zoom.
    // Zoom and drag remain user controlled between selections.
  }, [selected, positions, viewport]);
  function changeZoom(delta: number) {
    const next = Math.max(.2, Math.min(3, zoom + delta)); const ratio = next / zoom;
    setPan(p => ({ x: viewport.width / 2 + (p.x - viewport.width / 2) * ratio, y: viewport.height / 2 + (p.y - viewport.height / 2) * ratio }));
    setZoom(next);
  }
  function fitGraph() {
    const fit = Math.min(1, (viewport.width - 50) / width, (viewport.height - 100) / height);
    setZoom(fit); setPan({ x: (viewport.width - width * fit) / 2, y: (viewport.height - height * fit) / 2 });
  }
  const drag = useRef<{ x: number; y: number; px: number; py: number } | null>(null);
  const svg = useRef<SVGSVGElement>(null);
  const connected = useMemo(() => new Set(edges.filter(e => e.source === selected || e.target === selected).flatMap(e => [e.source, e.target])), [edges, selected]);
  return <div className="graph-canvas" ref={container}>
    <div className="canvas-caption"><span className="tiny-dot" /> SOURCE STRUCTURE <span className="caption-separator">/</span> {nodes.length} nodes · {edges.length} dependencies</div>
    <svg ref={svg} className="architecture-svg" viewBox={`0 0 ${viewport.width} ${viewport.height}`} aria-label="Model operation dependency graph" onPointerDown={e => {
      if (e.button !== 0) return;
      drag.current = { x: e.clientX, y: e.clientY, px: pan.x, py: pan.y }; e.currentTarget.setPointerCapture(e.pointerId);
    }} onPointerMove={e => {
      if (!drag.current || !svg.current) return;
      const ratio = viewport.width / svg.current.getBoundingClientRect().width;
      setPan({ x: drag.current.px + (e.clientX - drag.current.x) * ratio, y: drag.current.py + (e.clientY - drag.current.y) * ratio });
    }} onPointerUp={() => { drag.current = null; }} onPointerCancel={() => { drag.current = null; }}>
      <defs>
        <pattern id="grid" width="24" height="24" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r="0.9" fill="#343642" /></pattern>
        <marker id="edge-tip" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7" fill="#656279" /></marker>
        <marker id="edge-tip-active" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7" fill="#b8a6ff" /></marker>
        <filter id="card-shadow"><feDropShadow dx="0" dy="6" stdDeviation="9" floodColor="#000" floodOpacity=".18" /></filter>
      </defs>
      <rect width={viewport.width} height={viewport.height} fill="url(#grid)" />
      <g transform={`translate(${pan.x} ${pan.y}) scale(${zoom})`}>
        {edges.map((edge, i) => {
          const from = positions.get(edge.source), to = positions.get(edge.target); if (!from || !to) return null;
          const active = edge.source === selected || edge.target === selected;
          const x1 = from.x + 212, y1 = from.y + 49, x2 = to.x - 1, y2 = to.y + 49;
          const bend = Math.max(40, Math.abs(x2 - x1) * .45);
          const d = edge.source === edge.target
            ? `M${from.x + 160},${from.y} C${from.x + 260},${from.y - 70} ${from.x - 50},${from.y - 70} ${from.x + 52},${from.y}`
            : `M${x1},${y1} C${x1 + bend},${y1} ${x2 - bend},${y2} ${x2},${y2}`;
          return <path key={`${edge.source}-${edge.target}-${i}`} d={d} fill="none" stroke={active ? '#b8a6ff' : edge.kind === 'return' ? '#78c9b7' : '#4d4c60'} strokeDasharray={edge.kind === 'state' ? '5 4' : undefined} strokeWidth={active ? 2.2 : 1.4} opacity={selected && !active ? .3 : .85} markerEnd={`url(#edge-tip${active ? '-active' : ''})`}><title>{edge.label || `${edge.source} → ${edge.target}`}</title></path>;
        })}
        {nodes.map((node) => {
          const position = positions.get(node.id)!; const active = node.id === selected; const color = kindColors[node.kind];
          return <g key={node.id} transform={`translate(${position.x} ${position.y})`} className={`graph-node ${active ? 'is-selected' : ''}`} role="button" tabIndex={0} aria-label={`${node.label}, ${kindLabels[node.kind]}`} aria-pressed={active}
            onPointerDown={e => e.stopPropagation()} onClick={() => onSelect(node.id)} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect(node.id); } }} style={{ opacity: selected && !active && !connected.has(node.id) ? .45 : 1 }}>
            <rect className="node-outline" width="212" height="98" rx="12" fill={active ? '#29243c' : '#1c1e28'} stroke={active ? color : '#393b49'} strokeWidth={active ? 1.6 : 1} filter="url(#card-shadow)" />
            <rect x="0" y="23" width="3" height="52" rx="1.5" fill={color} />
            <rect x="15" y="14" width="23" height="23" rx="6" fill={color} fillOpacity=".13" />
            <g stroke={color} fill="none" strokeWidth="1.2"><path d="M21 20h11v11H21z M21 25.5h11 M26.5 20v11" /></g>
            <text x="46" y="29" fill={color} fontSize="11" fontFamily="monospace">{kindLabels[node.kind].toUpperCase()}</text>
            <text x="16" y="58" fill="#f2f0fa" fontSize="14" fontWeight="600">{node.label.length > 25 ? node.label.slice(0, 24) + '…' : node.label}</text>
            <text x="16" y="80" fill="#8c8d9f" fontSize="10.5" fontFamily="monospace">{node.sourceLines.length ? `L${node.sourceLines[0]}${node.sourceLines.length > 1 ? `–${node.sourceLines.at(-1)}` : ''}` : 'source input'}{node.shape ? ` · ${node.shape.slice(0, 19)}` : ''}</text>
            <circle cx="0" cy="49" r="3" fill="#22232e" stroke={active ? color : '#646075'} />
            <circle cx="212" cy="49" r="3" fill="#22232e" stroke={active ? color : '#646075'} />
            <title>{node.label + '\n' + node.description}</title>
          </g>;
        })}
      </g>
    </svg>
    <div className="canvas-help"><MousePointer2 size={13} /> Select an operation to inspect its source <span>·</span> Drag the background to pan</div>
    <div className="zoom-controls"><button aria-label="Zoom out" onClick={() => changeZoom(-.15)}><Minus size={16} /></button><span>{Math.round(zoom * 100)}%</span><button aria-label="Zoom in" onClick={() => changeZoom(.15)}><Plus size={16} /></button><i /><button aria-label="Fit graph" onClick={fitGraph}><Focus size={17} /></button></div>
  </div>;
}
