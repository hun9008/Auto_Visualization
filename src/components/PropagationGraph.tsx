import { useMemo } from 'react';
import type { PropagationFrame, PropagationRun } from '../core/types';
import { receptiveField } from '../core/propagation';
import './PropagationGraph.css';

export interface PropagationGraphProps {
  run: PropagationRun;
  frame: PropagationFrame;
  progress: number;
  selectedNode: number;
  onSelectNode: (index: number) => void;
}
type Point = { x: number; y: number };
const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const decimal = (n: number) => Math.abs(n) < .0005 ? '0.00' : n.toFixed(2);

/** Every moving packet is located by the player's progress, so pause and seek are exact. */
export default function PropagationGraph({ run, frame, progress, selectedNode, onSelectNode }: PropagationGraphProps) {
  const fraction = Number.isFinite(progress) ? Math.max(0, Math.min(1, progress)) : 0;
  const target = frame.targetIndex ?? selectedNode;
  const layer = run.layers[Math.max(0, frame.layer - 1)];
  const maxLayer = run.layers.length;
  const showingFinal = frame.phase === 'score' || frame.phase === 'complete';
  const normalizing = frame.phase === 'normalize';
  const messages = layer?.messages.filter(message => message.targetIndex === target) || [];
  const incoming = new Set(messages.map(message => message.sourceIndex));
  const travelling = frame.phase === 'message';
  const gathering = frame.phase === 'aggregate';
  const committing = frame.phase === 'commit';
  const graphFocus = travelling || gathering || frame.phase === 'transform' || frame.phase === 'activate';
  const hops = Math.max(0, Math.min(maxLayer, frame.layer));
  const field = new Set(receptiveField(run.graph, target, hops));
  const positions = useMemo(() => {
    const users = run.graph.nodes.map((node, index) => ({ node, index })).filter(item => item.node.kind === 'user');
    const items = run.graph.nodes.map((node, index) => ({ node, index })).filter(item => item.node.kind === 'item');
    const rows = Math.max(users.length, items.length, 1);
    const height = Math.max(390, rows * 70 + 100);
    const points = new Map<number, Point>();
    for (const [group, x] of [[users, 89], [items, 351]] as const) {
      group.forEach((item, i) => points.set(item.index, { x, y: group.length === 1 ? (height + 15) / 2 : 95 + i * (height - 185) / (group.length - 1) }));
    }
    return { points, height };
  }, [run.graph]);
  const values = useMemo(() => {
    const initial = run.embeddings[0] || run.graph.nodes.map(node => node.features);
    if (showingFinal) return run.finalEmbeddings;
    if (frame.phase === 'input' || normalizing) return initial;
    if (committing && layer) return layer.input.map((row, index) => row.map((value, feature) => mix(value, layer.output[index][feature], fraction)));
    if (frame.phase === 'combine') {
      const current = run.embeddings.at(-1) || initial;
      const frameIndex = run.frames.findIndex(item => item.id === frame.id);
      const completed = new Set(run.frames.slice(0, Math.max(0, frameIndex)).filter(item => item.phase === 'combine').map(item => item.targetIndex));
      const revealed = Math.min(run.embeddings.length, Math.floor(fraction * (run.embeddings.length + 1)));
      return current.map((row, index) => completed.has(index) ? run.finalEmbeddings[index] : index === target ? row.map((_, feature) => {
        let sum = 0;
        for (let k = 0; k < revealed; k++) sum += run.combineWeights[k] * run.embeddings[k][index][feature];
        return sum;
      }) : row);
    }
    return layer?.input || initial;
  }, [run, layer, frame, target, fraction, showingFinal, normalizing, committing]);
  const featureMaximum = Math.max(1, ...values.flat().map(Math.abs));
  function connection(source: number, destination: number) {
    const a = positions.points.get(source)!, b = positions.points.get(destination)!;
    const dx = b.x - a.x, dy = b.y - a.y, length = Math.max(1, Math.hypot(dx, dy));
    const start = { x: a.x + dx / length * 22, y: a.y + dy / length * 22 };
    const end = { x: b.x - dx / length * 22, y: b.y - dy / length * 22 };
    return { start, end, path: `M${start.x},${start.y} L${end.x},${end.y}`, middle: { x: (start.x + end.x) / 2, y: (start.y + end.y) / 2 } };
  }
  const nodeIndex = new Map(run.graph.nodes.map((node, index) => [node.id, index]));
  const displayedLayer = showingFinal || frame.phase === 'combine' ? maxLayer : frame.phase === 'input' || normalizing ? 0 : Math.max(0, frame.layer - (committing && fraction === 1 ? 0 : 1));
  const phaseText = travelling ? 'Weighted messages are travelling to the highlighted node.' : gathering ? 'Incoming messages are summed before the layer update.' : committing ? 'Transition preview: all nodes commit their computed embeddings together.' : frame.phase === 'combine' ? 'Accumulate the revealed weighted layer contributions for the highlighted node.' : showingFinal ? 'Final computed demo embeddings.' : 'Select a node to inspect its neighborhood.';
  return <div className="pg-root">
    <div className="pg-header"><span className="pg-section-label">MESSAGE PASSING</span><span className="pg-layer-badge">{showingFinal ? 'Final embedding' : frame.phase === 'combine' ? 'Layer combination' : `Layer ${Math.min(frame.layer, maxLayer)} / ${maxLayer}`}</span></div>
    <svg className="pg-svg" viewBox={`0 0 440 ${positions.height}`} role="group" aria-label="Animated graph layer propagation">
      <defs>
        <pattern id="pg-grid" width="22" height="22" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r=".65" fill="#52456844" /></pattern>
        <linearGradient id="pg-packet" x1="0" x2="1"><stop stopColor="#9be4ce" /><stop offset="1" stopColor="#d4b0ff" /></linearGradient>
      </defs>
      <rect width="440" height={positions.height} fill="url(#pg-grid)" />
      <text className="pg-group-title" x="89" y="32" textAnchor="middle">USERS</text><text className="pg-group-title" x="351" y="32" textAnchor="middle">ITEMS</text>
      <text className="pg-state-label" x="220" y="51" textAnchor="middle">{committing ? `H(${frame.layer - 1}) → H(${frame.layer})` : showingFinal ? 'Final H' : frame.phase === 'combine' ? 'Layer combination' : `H(${displayedLayer})`}</text>
      {run.graph.edges.map((edge, i) => {
        const source = nodeIndex.get(edge.source), destination = nodeIndex.get(edge.target);
        if (source === undefined || destination === undefined) return null;
        const active = (destination === target && incoming.has(source)) || (source === target && incoming.has(destination));
        const points = connection(source, destination);
        const weight = destination === target ? run.normalizedAdjacency[destination][source] : source === target ? run.normalizedAdjacency[source][destination] : run.normalizedAdjacency[destination][source];
        const visibleWeight = normalizing || graphFocus && active;
        return <g key={i} className="pg-edge" opacity={graphFocus && !active ? .18 : 1}>
          <path d={points.path} stroke={active && graphFocus ? '#bda1ee' : '#514560'} strokeWidth={active && graphFocus ? 2.1 : 1.25} fill="none" />
          {visibleWeight && <g transform={`translate(${points.middle.x} ${points.middle.y})`}><rect x="-21" y="-8" width="42" height="16" rx="4" fill="#251930" stroke="#5d436c" strokeWidth=".5" /><text textAnchor="middle" y="3" className="pg-weight-label">{weight.toFixed(3)}</text></g>}
        </g>;
      })}
      {run.family === 'gcn' && frame.phase !== 'input' && run.graph.nodes.map((_, index) => {
        const point = positions.points.get(index)!;
        const active = target === index && graphFocus;
        const weight = run.normalizedAdjacency[index][index];
        return <g key={`self-${index}`} opacity={graphFocus && !active ? .15 : .65}>
          <path d={`M${point.x - 12},${point.y - 18} C${point.x - 49},${point.y - 65} ${point.x + 49},${point.y - 65} ${point.x + 12},${point.y - 18}`} fill="none" stroke={active ? '#c7a1f3' : '#62506d'} strokeWidth={active ? 1.8 : 1} />
          {(active || normalizing) && <text x={point.x} y={point.y - 43} textAnchor="middle" className="pg-weight-label">{weight.toFixed(3)}</text>}
        </g>;
      })}
      {travelling && messages.map((message, i) => {
        const from = positions.points.get(message.sourceIndex)!;
        let p: Point;
        if (message.sourceIndex === message.targetIndex) {
          const start = { x: from.x - 12, y: from.y - 18 }, end = { x: from.x + 12, y: from.y - 18 };
          const t = fraction, q = 1 - t;
          p = { x: q ** 3 * start.x + 3 * q ** 2 * t * (from.x - 49) + 3 * q * t ** 2 * (from.x + 49) + t ** 3 * end.x, y: q ** 3 * start.y + 3 * q ** 2 * t * (from.y - 65) + 3 * q * t ** 2 * (from.y - 65) + t ** 3 * end.y };
        } else {
          const path = connection(message.sourceIndex, message.targetIndex);
          p = { x: mix(path.start.x, path.end.x, fraction), y: mix(path.start.y, path.end.y, fraction) };
        }
        return <g key={`packet-${i}`} className="pg-message-packet" transform={`translate(${p.x} ${p.y})`} data-source={message.sourceIndex} data-target={message.targetIndex}>
          <circle r="10" fill="#ba8ee5" opacity=".14" /><rect x="-5" y="-5" width="10" height="10" rx="2" fill="url(#pg-packet)" stroke="#f0ddff" strokeWidth=".7" /><path d="M-2,-2 V2 M0,-2 V2 M2,-2 V2" stroke="#332344" strokeWidth=".65" />
          <title>{`${run.graph.nodes[message.sourceIndex].label} → ${run.graph.nodes[message.targetIndex].label}; weight ${message.weight.toFixed(4)}`}</title>
        </g>;
      })}
      {run.graph.nodes.map((node, index) => {
        const point = positions.points.get(index)!;
        const active = index === target, neighbor = incoming.has(index);
        const color = node.kind === 'user' ? '#8cd3b9' : '#b59ae8';
        const row = values[index] || node.features;
        const displayedDegree = run.family === 'gcn' && frame.phase === 'input' ? run.adjacency[index].reduce((sum, value) => sum + value, 0) : run.degrees[index];
        const dim = graphFocus && !active && !neighbor;
        return <g key={node.id} role="button" tabIndex={0} aria-label={`Select demo node ${node.label}`} aria-pressed={active} className={`pg-node ${active ? 'pg-node-active' : ''}`} transform={`translate(${point.x} ${point.y})`} opacity={dim ? .28 : 1} onClick={() => onSelectNode(index)} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelectNode(index); } }}>
          {field.has(index) && !active && <circle r="28" fill="none" stroke={color} strokeDasharray="3 4" opacity=".4" />}
          {active && <circle r={gathering ? 29 + fraction * 7 : committing ? 27 + fraction * 6 : 29} fill={color} fillOpacity={gathering ? .12 + fraction * .16 : .1} stroke={color} strokeOpacity=".52" strokeWidth="1" />}
          <circle r="21" fill={active ? '#3c2b4d' : '#201c2b'} stroke={color} strokeWidth={active ? 2 : 1.2} />
          <text className="pg-node-label" textAnchor="middle" y="4">{node.id.length > 5 ? node.id.slice(0, 4) + '…' : node.id.toUpperCase()}</text>
          <text className="pg-degree" x={node.kind === 'user' ? -34 : 34} y="3" textAnchor={node.kind === 'user' ? 'end' : 'start'}>d={displayedDegree}</text>
          <g transform="translate(-43 31)">{row.slice(0, 3).map((value, feature) => <g key={feature} transform={`translate(${feature * 29} 0)`}>
            <rect width="27" height="17" rx="3" fill={value >= 0 ? '#574071' : '#2b625e'} fillOpacity={.3 + Math.min(1, Math.abs(value) / featureMaximum) * .6} stroke={committing ? '#e0b9ff' : '#71607e'} strokeOpacity={committing ? .4 + .5 * fraction : .25} strokeWidth=".6" />
            <text x="13.5" y="11.8" textAnchor="middle" className="pg-feature-value">{decimal(value)}</text>
          </g>)}</g>
          <title>{`${node.label}; degree ${displayedDegree}; embedding [${row.map(value => value.toFixed(4)).join(', ')}]`}</title>
        </g>;
      })}
      <text x="220" y={positions.height - 22} textAnchor="middle" className="pg-neighborhood-label">{hops}-hop receptive field · {field.size} reachable {field.size === 1 ? 'node' : 'nodes'}</text>
    </svg>
    <div className="pg-status"><span className="pg-status-dot" /><p>{phaseText}</p></div>
    <div className="pg-legend"><span><i className="pg-user-key" />User</span><span><i className="pg-item-key" />Item</span><span><i className="pg-message-key" />Weighted message</span><span className="pg-neighbor-count">{messages.length} incoming</span></div>
  </div>;
}
