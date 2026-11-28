import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { BookOpen, ChevronLeft, ChevronRight, Pause, Play, RotateCcw } from 'lucide-react';
import type { ArchitectureEdge, ArchitectureNode, ModelProject, TensorCellSelection, TensorSpec } from '../core/types';
import { buildExecutionPlan } from '../core/execution';
import { useTimeline } from '../core/useTimeline';
import TensorView from './TensorView';
import './TensorExecution.css';

interface Props {
  project: ModelProject; nodes: ArchitectureNode[]; edges: ArchitectureEdge[]; specs: TensorSpec[];
  selected: string | null; cell: TensorCellSelection | null; active: boolean; illustrative: boolean;
  onIllustrative: (value: boolean) => void; onSelect: (id: string) => void; onCell: (cell: TensorCellSelection) => void;
  onSource: (lines: number[]) => void; onSourceLines: (lines: number[]) => void;
}
const phaseLabels = { read: 'READ', select: 'SELECT', multiply: 'MULTIPLY', accumulate: 'ACCUMULATE', write: 'WRITE', boundary: 'SOURCE BOUNDARY', complete: 'COMPLETE' };

export default function TensorExecution({ project, nodes, edges, specs, selected, cell, active, illustrative, onIllustrative, onSelect, onCell, onSource, onSourceLines }: Props) {
  const [focusCell, setFocusCell] = useState(cell);
  useEffect(() => { if (cell) setFocusCell(cell); }, [cell]);
  const plan = useMemo(() => buildExecutionPlan(project, nodes, edges, specs, focusCell), [project, nodes, edges, specs, focusCell]);
  const player = useTimeline(plan.frames), frame = player.frame;
  const selection = useRef(selected);
  const callbacks = useRef({ onSelect, onSourceLines }); callbacks.current = { onSelect, onSourceLines };
  // Selection changes from the structure list seek within the existing shared timeline.
  useEffect(() => {
    if (selected !== selection.current && selected) {
      selection.current = selected;
      const start = plan.starts.get(selected);
      if (start !== undefined) player.seek(player.offsets[start] || 0);
    }
  }, [selected, plan]);
  useEffect(() => {
    if (!frame || !active) return;
    selection.current = frame.nodeId;
    callbacks.current.onSelect(frame.nodeId);
    callbacks.current.onSourceLines(frame.sourceLines);
  }, [frame, active]);
  useEffect(() => { if (!active) player.pause(); }, [active]);
  // Picking an output rebuilds the procedure with that exact index, then starts at its producer.
  useEffect(() => {
    if (!focusCell) return;
    const start = plan.starts.get(focusCell.nodeId);
    if (start !== undefined) player.seek(player.offsets[start] || 0);
  }, [focusCell, plan]);
  const select = useCallback((id: string) => {
    selection.current = id;
    const start = plan.starts.get(id);
    if (start !== undefined) player.seek(player.offsets[start] || 0);
    onSelect(id);
  }, [plan, player.offsets, player.seek, onSelect]);
  const visited = useMemo(() => new Set(plan.frames.slice(0, player.index).filter(step => step.phase === 'write').map(step => step.nodeId)), [plan, player.index]);
  return <div className="tensor-execution">
    <TensorView specs={specs} nodes={nodes} edges={edges} selected={selected} cell={cell} illustrative={illustrative} onIllustrative={onIllustrative} onSelect={select} onCell={onCell}
      execution={frame ? { frame, progress: player.progress, index: player.index, playing: player.playing, visited } : undefined} />
    {frame ? <section className="te-dock" aria-label="Architecture computation replay">
      <div className="te-step-heading"><div><span className={`te-phase ${frame.phase}`}>{phaseLabels[frame.phase]}</span><h2>{frame.title}</h2></div><button className="te-source-button" disabled={!frame.sourceLines.length} onClick={() => onSource(frame.sourceLines)}><BookOpen size={14} /><span>{frame.sourceLines.length ? `L${frame.sourceLines[0]}${frame.sourceLines.length > 1 ? `–${frame.sourceLines.at(-1)}` : ''}` : 'Source'}</span></button></div>
      <div className="te-calculation"><code data-testid="tensor-execution-formula">{frame.formula}</code><div className="te-description">{frame.description}</div></div>
      <div className="te-source-expression"><span>SOURCE</span><code data-testid="tensor-execution-source">{frame.expression}</code></div>
      {frame.referenceExample && <div className="te-reference"><span>COMPUTED TOY REFERENCE · NOT MODEL VALUES</span><code>{frame.referenceExample}</code></div>}
      {frame.note && <p className="te-boundary-note">{frame.note}</p>}
      <div className="te-player"><div className="te-buttons"><button aria-label="Reset tensor execution" onClick={player.reset}><RotateCcw size={15} /></button><button aria-label="Previous tensor calculation" disabled={player.index === 0} onClick={() => player.step(-1)}><ChevronLeft size={18} /></button><button className="te-play" aria-label={player.playing ? 'Pause tensor execution' : 'Play tensor execution'} onClick={player.toggle}>{player.playing ? <Pause size={17} /> : <Play size={17} />}</button><button aria-label="Next tensor calculation" disabled={player.index === plan.frames.length - 1} onClick={() => player.step(1)}><ChevronRight size={18} /></button></div>
        <label className="te-timeline"><span><b>Source procedure</b><small>{player.index + 1} / {plan.frames.length}</small></span><input type="range" aria-label="Tensor execution timeline" aria-valuetext={`${frame.title}, step ${player.index + 1} of ${plan.frames.length}`} min="0" max={player.total} step="1" value={player.position} onChange={event => player.seek(Number(event.target.value))} /></label>
        <label className="te-speed"><span>Speed</span><select aria-label="Tensor execution speed" value={player.speed} onChange={event => player.setSpeed(Number(event.target.value))}>{[.5, 1, 2, 4].map(speed => <option key={speed} value={speed}>{speed}×</option>)}</select></label>
      </div>
    </section> : <p className="te-empty">No source-backed operations in this method.</p>}
  </div>;
}
