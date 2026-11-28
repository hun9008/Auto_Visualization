import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
export function timelineAt(durations: number[], time: number) {
  let start = 0;
  for (let i = 0; i < durations.length; i++) {
    const duration = Math.max(1, durations[i]);
    if (time < start + duration || i === durations.length - 1) return { index: i, progress: Math.max(0, Math.min(1, (time - start) / duration)) };
    start += duration;
  }
  return { index: 0, progress: 0 };
}
/** A single time source drives packets, arithmetic, highlights, seeking and pause. */
export function useTimeline<T extends { duration: number }>(frames: T[]) {
  const durations = useMemo(() => frames.map(f => Math.max(1, f.duration)), [frames]);
  const offsets = useMemo(() => { let t = 0; return durations.map(d => { const start = t; t += d; return start; }); }, [durations]);
  const total = useMemo(() => durations.reduce((sum, d) => sum + d, 0), [durations]);
  const [position, setPosition] = useState(0), [playing, setPlaying] = useState(false), [speed, setSpeed] = useState(1);
  const current = useRef(0);
  useEffect(() => { current.current = 0; setPosition(0); setPlaying(false); }, [frames]);
  useEffect(() => {
    if (!playing || !total) return;
    let raf = 0, last: number | null = null;
    function tick(timestamp: number) {
      const delta = last === null ? 0 : Math.max(0, timestamp - last); last = timestamp;
      current.current = Math.min(total, current.current + delta * speed); setPosition(current.current);
      if (current.current >= total) { setPlaying(false); return; }
      raf = requestAnimationFrame(tick);
    }
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, total, speed]);
  const seek = useCallback((time: number) => { setPlaying(false); current.current = Math.max(0, Math.min(total, time)); setPosition(current.current); }, [total]);
  const location = timelineAt(durations, position);
  function toggle() { if (!playing && current.current >= total) { current.current = 0; setPosition(0); } setPlaying(p => !p); }
  function step(direction: number) { seek(offsets[Math.max(0, Math.min(frames.length - 1, location.index + direction))] || 0); }
  return { ...location, frame: frames[location.index], position, total, offsets, playing, speed, setSpeed, toggle, pause: () => setPlaying(false), seek, step, reset: () => seek(0) };
}
