import { useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import { ChevronLeft, ChevronRight, Pause, Play, RotateCcw, X } from 'lucide-react';
import { buildOperationDemo, formatNumber, type CellReference, type DemoOperation } from '../core/operations';
import './OperationLab.css';

export interface OperationLabProps { initialOperation?: DemoOperation; onClose?: () => void; active?: boolean }
const modes: { id: DemoOperation; label: string; notation: string }[] = [
  { id: 'matmul', label: 'Matrix multiplication', notation: 'AB' },
  { id: 'softmax', label: 'Softmax', notation: 'σ' },
  { id: 'mlp', label: 'MLP', notation: 'ƒ' },
  { id: 'attention', label: 'Self-attention', notation: 'QKV' },
];
const key = (cell: CellReference) => `${cell.matrix}:${cell.row}:${cell.column}`;

export default function OperationLab({ initialOperation = 'matmul', onClose, active = true }: OperationLabProps) {
  const [operation, setOperation] = useState<DemoOperation>(initialOperation);
  const [cursor, setCursor] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [picked, setPicked] = useState<CellReference | null>(null);
  const cursorRef = useRef(0);
  const demo = useMemo(() => buildOperationDemo(operation), [operation]);
  const lastFrame = demo.frames.length - 1;
  const frameIndex = Math.min(lastFrame, Math.floor(cursor));
  const progress = cursor - frameIndex;
  // Integer positions are completed steps. Between them, animate the upcoming
  // operation while retaining only results from completed steps.
  const inFlight = progress > 0.000001 && frameIndex < lastFrame;
  const frame = demo.frames[Math.min(lastFrame, frameIndex + (inFlight ? 1 : 0))];
  function seek(value: number) {
    const next = Math.max(0, Math.min(lastFrame, value));
    cursorRef.current = next; setCursor(next); setPlaying(false);
  }
  useEffect(() => {
    setOperation(initialOperation); cursorRef.current = 0; setCursor(0); setPlaying(false); setPicked(null);
  }, [initialOperation]);
  useEffect(() => { if (!active) setPlaying(false); }, [active]);
  useEffect(() => {
    if (!playing || !active) return;
    let request = 0;
    let previous: number | null = null;
    let cancelled = false;
    const tick = (timestamp: number) => {
      if (cancelled) return;
      if (previous !== null) {
        const delta = Math.min(250, Math.max(0, timestamp - previous));
        const next = Math.min(lastFrame, cursorRef.current + delta * speed / 1000);
        cursorRef.current = next; setCursor(next);
        if (next >= lastFrame) { setPlaying(false); return; }
      }
      previous = timestamp;
      request = requestAnimationFrame(tick);
    };
    request = requestAnimationFrame(tick);
    return () => { cancelled = true; cancelAnimationFrame(request); };
  }, [playing, speed, lastFrame, operation, active]);

  const revealed = useMemo(() => {
    const cells = new Set<string>();
    for (const step of demo.frames.slice(0, frameIndex + 1)) for (const cell of step.reveals) cells.add(key(cell));
    return cells;
  }, [demo, frameIndex]);
  const inputKeys = new Set(frame.inputs.map(key));
  const outputKey = frame.output ? key(frame.output) : null;
  const pickedMatrix = picked ? demo.matrices.find(matrix => matrix.id === picked.matrix) : null;
  const pickedVisible = !!picked && !!pickedMatrix && (pickedMatrix.input || revealed.has(key(picked)));
  const pickedFrame = picked ? demo.frames.findIndex(step => step.reveals.some(cell => key(cell) === key(picked))) : -1;
  function choose(id: DemoOperation) { setOperation(id); cursorRef.current = 0; setCursor(0); setPlaying(false); setPicked(null); }
  function togglePlay() {
    if (!active) return;
    if (playing) { setPlaying(false); return; }
    if (cursorRef.current >= lastFrame) { cursorRef.current = 0; setCursor(0); }
    setPlaying(true);
  }
  return <section className="oplab" aria-label="Numerical operator lab">
    <header className="oplab-header"><div><span className="oplab-eyebrow">COMPUTE · INSPECT · REPLAY</span><h2>Operator lab</h2></div><span className="oplab-demo-badge">EDUCATIONAL DEMO</span>{onClose && <button className="oplab-close" aria-label="Close operator lab" onClick={onClose}><X size={18} /></button>}</header>
    <p className="oplab-disclaimer">{demo.disclaimer}</p>
    <div className="oplab-tabs" role="tablist" aria-label="Choose numerical operation">{modes.map(mode => <button key={mode.id} role="tab" aria-selected={operation === mode.id} onClick={() => choose(mode.id)}><span aria-hidden="true">{mode.notation}</span>{mode.label}</button>)}</div>
    <div className="oplab-intro"><div><h3>{demo.title}</h3><p>{demo.explanation}</p></div><code>{demo.equation}</code></div>
    <div className="oplab-stage" aria-label="Computed demo matrices">
      <div className="oplab-stage-heading"><span><i className={playing ? 'playing' : ''} />{frame.phase}</span><span>STEP {frameIndex} / {lastFrame}</span></div>
      <div className="oplab-matrices">{frame.visibleMatrixIds.map(matrixId => {
        const matrix = demo.matrices.find(value => value.id === matrixId);
        if (!matrix) return null;
        const maximum = Math.max(1, ...matrix.values.flat().map(Math.abs));
        return <div className={`oplab-matrix ${matrix.input ? 'input' : 'derived'}`} key={matrixId}>
          <div className="oplab-matrix-title"><strong>{matrix.label}</strong><span>{matrix.values.length} × {matrix.values[0].length}</span></div>
          <div className="oplab-grid" role="group" aria-label={`${matrix.label} matrix`} style={{ gridTemplateColumns: `repeat(${matrix.values[0].length}, minmax(39px, 1fr))` }}>
            {matrix.values.flatMap((row, i) => row.map((value, j) => {
              const cell = { matrix: matrix.id, row: i, column: j }, cellKey = key(cell);
              const visible = matrix.input || revealed.has(cellKey);
              const activeInput = inputKeys.has(cellKey), activeOutput = outputKey === cellKey;
              const multiplying = frame.calculation && [key(frame.calculation.leftCell), key(frame.calculation.rightCell)].includes(cellKey);
              return <button key={cellKey} aria-label={`${matrix.label} row ${i + 1} column ${j + 1}: ${visible ? formatNumber(value) : 'not computed'}`} aria-pressed={picked ? key(picked) === cellKey : false}
                className={`oplab-cell ${visible ? value >= 0 ? 'positive' : 'negative' : 'masked'} ${activeInput ? 'operand' : ''} ${activeOutput ? 'result' : ''} ${multiplying ? 'multiplying' : ''} ${picked && key(picked) === cellKey ? 'picked' : ''}`}
                style={{ '--op-intensity': visible ? Math.min(1, Math.abs(value) / maximum) : 0 } as CSSProperties}
                onClick={() => setPicked(cell)} title={`${matrix.label}[${i + 1}, ${j + 1}]`}>
                {visible ? formatNumber(value) : '·'}
              </button>;
            }))}
          </div><span className="oplab-matrix-role">{matrix.role}</span>
        </div>;
      })}</div>
      <div className={`oplab-calculation ${playing ? 'running' : ''} ${inFlight ? 'inflight' : ''}`} style={{ '--op-progress': progress } as CSSProperties}>
        {frame.calculation ? <div className="oplab-term"><span>{formatNumber(frame.calculation.left)}</span><i>×</i><span>{formatNumber(frame.calculation.right)}</span><i>=</i><span>{formatNumber(frame.calculation.product)}</span><i>{inFlight ? 'sum before term' : 'completed sum'}</i><strong data-testid="operation-accumulator">Σ {formatNumber(inFlight ? frame.calculation.accumulator - frame.calculation.product : frame.calculation.accumulator)}</strong><b className="oplab-transfer" aria-hidden="true">{frame.calculation.product >= 0 ? '+' : ''}{formatNumber(frame.calculation.product)}</b></div> : <span className="oplab-phase-label">{frame.phase === 'Ready' ? 'Outputs stay masked until computed' : frame.phase}</span>}
        <code data-testid="operation-formula">{inFlight && frame.calculation ? `${formatNumber(frame.calculation.left)} × ${formatNumber(frame.calculation.right)} = ${formatNumber(frame.calculation.product)}; sum before = ${formatNumber(frame.calculation.accumulator - frame.calculation.product)}; sum after = ${formatNumber(frame.calculation.accumulator)}` : frame.formula}</code>
        <p aria-live="polite">{inFlight ? 'This step is in progress. Derived cells are revealed only when the step finishes.' : frame.description}</p>
      </div>
    </div>
    <div className="oplab-transport"><div className="oplab-buttons"><button aria-label="Previous computation step" disabled={frameIndex === 0} onClick={() => seek(frameIndex - 1)}><ChevronLeft size={18} /></button><button className="oplab-play" disabled={!active} aria-label={playing ? 'Pause computation' : 'Play computation'} onClick={togglePlay}>{playing ? <Pause size={17} /> : <Play size={17} />}</button><button aria-label="Next computation step" disabled={frameIndex === lastFrame} onClick={() => seek(frameIndex + 1)}><ChevronRight size={18} /></button><button aria-label="Reset computation" onClick={() => { seek(0); setPicked(null); }}><RotateCcw size={16} /></button></div>
      <label className="oplab-scrubber"><span>{frameIndex === lastFrame ? 'Complete' : playing ? 'Playing' : 'Paused'}<small>{frameIndex} / {lastFrame}</small></span><input type="range" aria-label="Computation timeline" min="0" max={lastFrame} step="0.01" value={cursor} aria-valuetext={`Step ${frameIndex} of ${lastFrame}: ${frame.phase}`} onChange={event => seek(Number(event.target.value))} /></label>
      <label className="oplab-speed">Speed<select aria-label="Computation playback speed" value={speed} onChange={event => setSpeed(Number(event.target.value))}><option value="0.5">0.5×</option><option value="1">1×</option><option value="2">2×</option><option value="4">4×</option></select></label>
    </div>
    {picked && pickedMatrix ? <div className="oplab-picked" aria-live="polite"><div><span>SELECTED CELL</span><code>{pickedMatrix.label}[{picked.row + 1}, {picked.column + 1}]</code><strong>{pickedVisible ? formatNumber(pickedMatrix.values[picked.row][picked.column]) : 'Not computed at this step'}</strong></div>{pickedFrame > 0 && <button onClick={() => seek(pickedFrame)}>Jump to calculation</button>}</div> : <div className="oplab-pick-hint">Pick a matrix cell to inspect it. Outlined inputs feed the highlighted output; cell color encodes its actual signed demo value.</div>}
  </section>;
}
