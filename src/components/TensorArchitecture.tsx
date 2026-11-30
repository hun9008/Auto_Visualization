import { Fragment, useId, useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { Eye, EyeOff } from 'lucide-react';
import type { ArchitectureEdge, ArchitectureNode, TensorSpec } from '../core/types';
import { kindColors, kindLabels } from '../core/layout';
import { fmt, heat } from './ExplorerParts';
import ArchitectureScene3D from './ArchitectureScene3D';
import type { SceneComputation, SceneGraph } from '../core/scene3d';

export interface TensorSnapshot { values: number[][]; label: string }
interface Props {
  nodes: ArchitectureNode[]; edges: ArchitectureEdge[]; specs: TensorSpec[];
  selected: string | null; progress: number; playing: boolean;
  snapshot: (node: ArchitectureNode) => TensorSnapshot | undefined;
  onSelect: (id: string, row?: number, column?: number) => void;
  children: ReactNode; compact?: boolean; computation?:SceneComputation; sceneGraph?:SceneGraph; onSceneSelect?:(id:string,row?:number,column?:number)=>void;
}
type Point = { x: number; y: number };
type Wire = { id: string; source: string; target: string; a: Point; b: Point; bend: number };

/** The source graph, tensor values and selected calculation share one scroll surface. */
export default function TensorArchitecture({ nodes, edges, specs, selected, progress, playing, snapshot, onSelect, children, compact = false, computation, sceneGraph, onSceneSelect }: Props) {
  const overview=useRef<HTMLDivElement>(null);
  const [referenceOpen,setReferenceOpen]=useState(false);
  const [sceneHidden,setSceneHidden]=useState(false);
  const root = useRef<HTMLDivElement>(null), cards = useRef(new Map<string, HTMLElement>()), marker = useId().replace(/:/g, '');
  const [expanded,setExpanded]=useState(true);
  const [columns, setColumns] = useState(3), [wires, setWires] = useState<Wire[]>([]), [height, setHeight] = useState(0), [follow, setFollow] = useState(true);
  const index = new Map(nodes.map((node, i) => [node.id, i])), activeIndex = index.get(selected || '') ?? 0;
  const activeRow = Math.floor(activeIndex / columns), rows = Array.from({ length: Math.ceil(nodes.length / columns) }, (_, row) => nodes.slice(row * columns, (row + 1) * columns));
  const active = nodes[activeIndex];
  const lastSelection = useRef(selected);
  const pendingSelection = useRef<string | null>(null);
  const [focusRequest,setFocusRequest] = useState(0);
  useLayoutEffect(()=>{
    if(compact)return;const element=overview.current,scroll=element?.closest<HTMLElement>('.ex-content');if(!element||!scroll)return;
    const previous=scroll.style.scrollPaddingTop;
    const measure=()=>{scroll.style.scrollPaddingTop=`${element.offsetHeight+16}px`;};measure();
    const observer=typeof ResizeObserver==='undefined'?null:new ResizeObserver(measure);observer?.observe(element);
    return()=>{observer?.disconnect();scroll.style.scrollPaddingTop=previous;};
  },[compact]);
  useLayoutEffect(() => {
    const element = root.current; if (!element) return;
    const measure = () => {
      const bounds = element.getBoundingClientRect(), width = element.clientWidth;
      if (width) setColumns(Math.max(1, Math.min(compact ? 4 : 4, Math.floor((width - 40) / (compact ? 205 : 265)))));
      const next = edges.flatMap((edge, i) => {
        const from = cards.current.get(edge.source)?.getBoundingClientRect(), to = cards.current.get(edge.target)?.getBoundingClientRect();
        if (!from || !to) return [];
        const sameRow = Math.abs(from.top - to.top) < 20;
        return [{ id: `${edge.source}-${edge.target}-${i}`, source: edge.source, target: edge.target,
          a: { x: (sameRow ? from.right : from.left + from.width / 2) - bounds.left, y: (sameRow ? from.top + 48 : from.bottom) - bounds.top },
          b: { x: (sameRow ? to.left : to.left + to.width / 2) - bounds.left, y: (sameRow ? to.top + 48 : to.top) - bounds.top }, bend: sameRow ? 0 : 1 }];
      });
      setWires(old => JSON.stringify(old) === JSON.stringify(next) ? old : next); setHeight(element.offsetHeight);
    };
    measure();
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(measure);
    observer?.observe(element); window.addEventListener('resize', measure);
    return () => { observer?.disconnect(); window.removeEventListener('resize', measure); };
  }, [nodes, edges, selected, columns, compact]);
  useLayoutEffect(() => {
    const changed=lastSelection.current!==selected; lastSelection.current=selected;
    const requested=pendingSelection.current===selected && pendingSelection.current!==null;
    if ((changed && follow) || requested) {
      if (!expanded) { pendingSelection.current=selected; setExpanded(true); return; }
      pendingSelection.current=null;
      const detail=root.current?.querySelector('.ta-compact .ta-inline')||root.current?.querySelector(':scope > .ta-inline');
      const scroll=detail?.closest<HTMLElement>('.ex-content'),sticky=scroll?.querySelector<HTMLElement>('.ta-overview');
      if(detail&&scroll&&sticky)scroll.scrollTop+=detail.getBoundingClientRect().top-scroll.getBoundingClientRect().top-sticky.offsetHeight-12;
      else detail?.scrollIntoView?.({block:'start',behavior:'instant'});
    }
  }, [selected, focusRequest, follow, expanded]);
  function choose(id: string, row?: number, column?: number) { pendingSelection.current=id; setExpanded(true); onSelect(id,row,column); setFocusRequest(request=>request+1); }
  function toggleScene() {
    setSceneHidden(value=>!value);setReferenceOpen(false);
    if(expanded){pendingSelection.current=selected;setFocusRequest(request=>request+1);}
  }
  const miniColumns = nodes.length>50?18:nodes.length>24?12:10, miniWidth = 100, miniRows = Math.ceil(nodes.length / miniColumns), miniHeight = miniRows * 32 + 12;
  const miniPoint = (id: string) => { const i = index.get(id) || 0; return { x: 24 + (i % miniColumns) * miniWidth, y: 18 + Math.floor(i / miniColumns) * 32 }; };
  return <section className={`tensor-architecture ${compact ? 'ta-compact' : ''}`} aria-label={compact ? 'Tensors inside selected block' : 'Complete model architecture'}>
    {!compact && <div ref={overview} className={`ta-overview ${sceneHidden?'ta-overview-collapsed':''}`}><div className="ta-overview-title"><div>{sceneHidden?<span className="ex-eyebrow">3D ARCHITECTURE HIDDEN</span>:<><span className="ex-eyebrow">INPUT → TENSORS → OUTPUT</span><strong>{nodes.length} source tensors · {edges.length} dependencies</strong></>}</div>{!sceneHidden&&<><label><input type="checkbox" checked={follow} onChange={event => setFollow(event.target.checked)} />Follow playback</label><button className="ta-reference-toggle" aria-expanded={referenceOpen} onClick={()=>setReferenceOpen(value=>!value)}>Reference map</button></>}<button className="ta-visibility-toggle" aria-label={sceneHidden?'Show 3D architecture':'Hide 3D architecture'} aria-expanded={!sceneHidden} onClick={toggleScene}>{sceneHidden?<Eye size={14}/>:<EyeOff size={14}/>} {sceneHidden?'Show 3D':'Hide 3D'}</button></div>
      <div hidden={sceneHidden}>
      <ArchitectureScene3D nodes={sceneGraph?.nodes||nodes} edges={sceneGraph?.edges||edges} specs={specs} selected={sceneGraph?.selected||selected} progress={progress} playing={playing} follow={follow} computation={computation} snapshot={snapshot} onPick={(id,row,column)=>{
        if(!onSceneSelect){choose(id,row,column);return;}
        pendingSelection.current=nodes.some(node=>node.id===id)?id:selected;
        setExpanded(true);onSceneSelect(id,row,column);setFocusRequest(request=>request+1);
      }}/>
      {referenceOpen&&<div className="ta-reference-map"><svg className="ta-minimap" viewBox={`0 0 ${miniColumns * miniWidth} ${miniHeight}`} style={{ height: Math.min(142, miniHeight + 8) }} aria-label="Entire architecture navigator">
        {edges.map((edge, i) => { const a = miniPoint(edge.source), b = miniPoint(edge.target); return <path key={i} d={`M${a.x},${a.y} L${b.x},${b.y}`} stroke={edge.target === selected || edge.source === selected ? '#f4cc94' : '#63738c'} strokeWidth="1" opacity={edge.target === selected || edge.source === selected ? 1 : .4} />; })}
        {nodes.map((node, i) => { const p = miniPoint(node.id); return <g key={node.id} role="button" tabIndex={0} aria-label={`Jump to tensor ${i + 1} ${node.label}`} onClick={() => choose(node.id)} onKeyDown={event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); choose(node.id); } }}><rect x={p.x - 23} y={p.y - 11} width="94" height="23" rx="4" fill={node.id === selected ? '#f4cc94' : '#202d40'} stroke={kindColors[node.kind]} /><text x={p.x-18} y={p.y + 4} textAnchor="start" fill={node.id === selected ? '#20202a' : '#dfe7f4'}>{i+1} {node.label.replace(/mod · Transformer(Encoder|Decoder)Layer/,'$1').replace(/ · /g,' ').slice(0,12)}</text><title>{node.label} · {specs.find(spec => spec.nodeId === node.id)?.notation || node.shape || 'Symbolic shape'}</title></g>; })}
      </svg><div className="ta-current"><b>{String(activeIndex + 1).padStart(2, '0')} · {active?.label}</b><span>Click a tensor or value to trace its operands.</span></div></div>}<div className="ta-scene-footer"><span><b>{String(activeIndex+1).padStart(2,'0')} · {active?.label}</b>Source dimensions · connected example slices</span><button onClick={()=>setExpanded(value=>!value)}>{expanded?'Collapse calculation':'Show calculation'}</button></div>
      </div>
    </div>}
    <div ref={root} className="ta-canvas">
      <svg className="ta-wires" width="100%" height={height} aria-hidden="true"><defs><marker id={marker} markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7" fill="#bfa7e8" /></marker></defs>{wires.map(wire => {
        const linked = wire.target === selected || wire.source === selected, { a, b } = wire;
        const c1 = wire.bend ? { x: a.x, y: a.y + 20 } : { x: a.x + 16, y: a.y }, c2 = wire.bend ? { x: b.x, y: b.y - 20 } : { x: b.x - 16, y: b.y };
        const t = progress, u = 1 - t, x = u ** 3 * a.x + 3 * u ** 2 * t * c1.x + 3 * u * t ** 2 * c2.x + t ** 3 * b.x, y = u ** 3 * a.y + 3 * u ** 2 * t * c1.y + 3 * u * t ** 2 * c2.y + t ** 3 * b.y;
        return <g key={wire.id} data-source={wire.source} data-target={wire.target}><path d={`M${a.x},${a.y} C${c1.x},${c1.y} ${c2.x},${c2.y} ${b.x},${b.y}`} fill="none" stroke={linked ? '#cfb5ff' : '#63738c'} strokeWidth={linked ? 2 : 1} opacity={linked ? .9 : .22} markerEnd={`url(#${marker})`} />{wire.target === selected && <circle data-testid="architecture-packet" cx={x} cy={y} r="4" fill="#ffda9f" />}</g>;
      })}</svg>
      {rows.map((row, ri) => <Fragment key={ri}><div className="ta-row" style={{ gridTemplateColumns: `repeat(${columns},minmax(0,1fr))` }}>{row.map(node => {
        const spec = specs.find(item => item.nodeId === node.id), shape=spec?.notation||node.shape||(node.tensorAxes?.length?`[${node.tensorAxes.map(axis=>axis.size??axis.label).join(' × ')}]`:'shape not resolved'), sample = snapshot(node), values = sample?.values, allRows = values?.length || 0, allCols = values?.[0]?.length || 0;
        const visible = values?.slice(0, compact ? 2 : 4).map(row => row.slice(0, compact ? 4 : 4));
        const externalInputs=node.neural?.inputNames.filter((_,i)=>!index.has(node.neural?.inputNodeIds?.[i]||''))||[];
        return <article key={node.id} ref={element => { if (element) cards.current.set(node.id, element); else cards.current.delete(node.id); }} className={`ta-tensor ${selected === node.id ? 'selected' : ''}`} style={{ '--tensor-color': kindColors[node.kind] } as React.CSSProperties} data-node-id={node.id}>
          <button className="ta-tensor-heading" aria-label={`Select tensor ${node.label}`} aria-pressed={selected === node.id} onClick={() => choose(node.id)}><span>{String((index.get(node.id) || 0) + 1).padStart(2, '0')} · {kindLabels[node.kind]}</span><strong>{node.label}</strong><code title={shape}>{shape}</code></button>
          <div className="ta-preview" style={{ gridTemplateColumns: `repeat(${visible?.[0]?.length || 4},minmax(0,1fr))` }}>{visible ? visible.flatMap((row, r) => row.map((value, c) => <button key={`${r}-${c}`} aria-label={`${node.label} tensor row ${r} column ${c}`} onClick={() => choose(node.id, r, c)} title={`Example [${r}, ${c}] = ${fmt(value)}`} style={{ background: heat(value, Math.max(.1, ...values!.flat().map(Math.abs))) }}>{fmt(value)}</button>)) : Array.from({ length: 8 }, (_, i) => <span key={i}>·</span>)}</div>
          <small className="ta-evidence">{sample ? `${sample.label} · ${allRows} × ${allCols}${allRows > (compact ? 2 : 4) || allCols > 4 ? ' · cropped' : ''}` : 'Symbolic tensor · values not captured'}</small>
          <div className="ta-inputs"><span>←</span>{edges.filter(edge => edge.target === node.id).map((edge, i) => <button key={i} title={nodes.find(node => node.id === edge.source)?.label} onClick={() => choose(edge.source)}>#{(index.get(edge.source) || 0) + 1}</button>)}{externalInputs.map((name,i)=><span className="ta-external-input" key={i} title="Input from the parent architecture">↖ {name}</span>)}{!edges.some(edge => edge.target === node.id) && !externalInputs.length && <span>source input</span>}</div>
          {!!node.programSteps?.length && <button className="ta-unfold" onClick={() => choose(node.id)}>{node.programSteps.length} internal operators ↘</button>}
        </article>;
      })}</div>{ri === activeRow && expanded && <div className="ta-inline" data-testid={compact ? 'internal-tensor-calculation' : 'inline-tensor-calculation'}><div className="ta-inline-anchor"><span>↳</span><strong>{active?.label}</strong><small>Operands → calculation → output tensor</small></div>{children}</div>}</Fragment>)}
    </div>
  </section>;
}
