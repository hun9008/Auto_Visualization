// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import OperationLab from './OperationLab';

beforeEach(() => {
  vi.useFakeTimers();
  let timestamp = 0;
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => setTimeout(() => { timestamp += 16; callback(timestamp); }, 16));
  vi.stubGlobal('cancelAnimationFrame', (id: ReturnType<typeof setTimeout>) => clearTimeout(id));
});
afterEach(() => { cleanup(); vi.useRealTimers(); vi.unstubAllGlobals(); });
const scrub = () => screen.getByRole('slider', { name: 'Computation timeline' }) as HTMLInputElement;

describe('numerical operator lab', () => {
  it('does not autoplay and reveals a matrix product only after its full dot product', () => {
    render(<OperationLab />);
    expect(screen.getByRole('button', { name: 'C row 1 column 1: not computed' })).toBeTruthy();
    act(() => { vi.advanceTimersByTime(2000); });
    expect(scrub().value).toBe('0');
    fireEvent.click(screen.getByRole('button', { name: 'Next computation step' }));
    expect(screen.getByTestId('operation-formula').textContent).toContain('running sum = 2');
    expect(screen.getByRole('button', { name: 'C row 1 column 1: not computed' })).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Next computation step' }));
    fireEvent.click(screen.getByRole('button', { name: 'Next computation step' }));
    expect(screen.getByRole('button', { name: 'C row 1 column 1: 6' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'C row 1 column 2: not computed' })).toBeTruthy();
  });
  it('animates fractional progress, pauses reliably, scrubs, and resets computed outputs', () => {
    render(<OperationLab />);
    fireEvent.click(screen.getByRole('button', { name: 'Play computation' }));
    act(() => { vi.advanceTimersByTime(1250); });
    expect(Number(scrub().value)).toBeGreaterThan(1);
    expect(Number(scrub().value) % 1).not.toBe(0);
    fireEvent.click(screen.getByRole('button', { name: 'Pause computation' }));
    const paused = scrub().value;
    act(() => { vi.advanceTimersByTime(3000); });
    expect(scrub().value).toBe(paused);
    fireEvent.change(scrub(), { target: { value: scrub().max } });
    expect(screen.getByRole('button', { name: 'C row 2 column 1: 7' })).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Reset computation' }));
    expect(scrub().value).toBe('0');
    expect(screen.getByRole('button', { name: 'C row 2 column 1: not computed' })).toBeTruthy();
  });
  it('supports speed selection, stepping while playing and RAF cleanup on unmount', () => {
    const view = render(<OperationLab />);
    fireEvent.change(screen.getByRole('combobox', { name: 'Computation playback speed' }), { target: { value: '4' } });
    fireEvent.click(screen.getByRole('button', { name: 'Play computation' }));
    act(() => { vi.advanceTimersByTime(1250); });
    expect(Number(scrub().value)).toBeGreaterThan(4);
    fireEvent.click(screen.getByRole('button', { name: 'Next computation step' }));
    expect(screen.getByRole('button', { name: 'Play computation' })).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Play computation' }));
    expect(vi.getTimerCount()).toBeGreaterThan(0);
    view.unmount();
    expect(vi.getTimerCount()).toBe(0);
  });
  it('pauses hidden mounted labs, cancels RAF, and preserves the exact playback position', () => {
    const view = render(<OperationLab active />);
    fireEvent.click(screen.getByRole('button', { name: 'Play computation' }));
    act(() => { vi.advanceTimersByTime(1250); });
    const position = scrub().value;
    view.rerender(<OperationLab active={false} />);
    expect(vi.getTimerCount()).toBe(0);
    act(() => { vi.advanceTimersByTime(3000); });
    expect(scrub().value).toBe(position);
    view.rerender(<OperationLab active />);
    expect(screen.getByRole('button', { name: 'Play computation' })).toBeTruthy();
    act(() => { vi.advanceTimersByTime(1500); });
    expect(scrub().value).toBe(position);
  });
  it('does not reveal a final dot product or accumulator before the animated term arrives', () => {
    render(<OperationLab />);
    fireEvent.click(screen.getByRole('button', { name: 'Play computation' }));
    act(() => { vi.advanceTimersByTime(2600); });
    expect(Number(scrub().value)).toBeGreaterThan(2);
    expect(Number(scrub().value)).toBeLessThan(3);
    expect(screen.getByRole('button', { name: 'C row 1 column 1: not computed' })).toBeTruthy();
    expect(screen.getByTestId('operation-accumulator').textContent).toBe('Σ 4');
    act(() => { vi.advanceTimersByTime(600); });
    expect(screen.getByRole('button', { name: 'C row 1 column 1: 6' })).toBeTruthy();
  });
  it('switches all four modes and inspects a selected computed probability', () => {
    render(<OperationLab />);
    fireEvent.click(screen.getByRole('tab', { name: 'Softmax' }));
    expect(screen.getByRole('heading', { name: 'Stable row softmax' })).toBeTruthy();
    expect(scrub().value).toBe('0');
    fireEvent.change(scrub(), { target: { value: scrub().max } });
    const probability = screen.getByRole('button', { name: 'P row 1 column 3: 0.6652' });
    fireEvent.click(probability);
    expect(probability.getAttribute('aria-pressed')).toBe('true');
    fireEvent.click(screen.getByRole('button', { name: 'Jump to calculation' }));
    expect(screen.getByTestId('operation-formula').textContent).toContain('0.6652');
    fireEvent.click(screen.getByRole('tab', { name: 'MLP' }));
    expect(screen.getByRole('heading', { name: 'Two-layer MLP' })).toBeTruthy();
    fireEvent.click(screen.getByRole('tab', { name: 'Self-attention' }));
    expect(screen.getByRole('heading', { name: 'Scaled dot-product self-attention' })).toBeTruthy();
    expect(screen.getByText(/not part of LightGCN/)).toBeTruthy();
    expect(within(screen.getByRole('group', { name: 'X matrix' })).getAllByRole('button')).toHaveLength(6);
  });
  it('honors its initial mode and optional close callback', () => {
    const close = vi.fn(); render(<OperationLab initialOperation="mlp" onClose={close} />);
    expect(screen.getByRole('tab', { name: 'MLP' }).getAttribute('aria-selected')).toBe('true');
    fireEvent.click(screen.getByRole('button', { name: 'Close operator lab' }));
    expect(close).toHaveBeenCalledOnce();
  });
});
