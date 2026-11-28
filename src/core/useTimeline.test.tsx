// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { timelineAt, useTimeline } from './useTimeline';
afterEach(() => vi.unstubAllGlobals());
it('resolves boundaries exactly, including the final completed frame', () => {
  expect(timelineAt([1000, 500], 999)).toEqual({ index: 0, progress: .999 });
  expect(timelineAt([1000, 500], 1000)).toEqual({ index: 1, progress: 0 });
  expect(timelineAt([1000, 500], 1500)).toEqual({ index: 1, progress: 1 });
});
it('uses one clock for speed, pause, seek and final completion', () => {
  let callback: FrameRequestCallback | null = null;
  vi.stubGlobal('requestAnimationFrame', vi.fn((next: FrameRequestCallback) => { callback = next; return 1; }));
  vi.stubGlobal('cancelAnimationFrame', vi.fn(() => { callback = null; }));
  const frames = [{ duration: 1000 }, { duration: 500 }];
  const { result } = renderHook(() => useTimeline(frames));
  const tick = (time: number) => act(() => { const next = callback; callback = null; next?.(time); });
  act(() => { result.current.setSpeed(2); result.current.toggle(); }); tick(0); tick(250);
  expect(result.current.position).toBe(500); expect(result.current.progress).toBe(.5);
  act(() => result.current.pause()); expect(callback).toBeNull(); expect(result.current.position).toBe(500);
  act(() => result.current.seek(1200)); expect(result.current.index).toBe(1); expect(result.current.progress).toBe(.4);
  act(() => result.current.toggle()); tick(1000); tick(1200);
  expect(result.current.position).toBe(1500); expect(result.current.playing).toBe(false);
  act(() => result.current.reset()); expect(result.current.position).toBe(0);
});
