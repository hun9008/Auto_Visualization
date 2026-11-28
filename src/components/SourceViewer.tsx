import { useEffect, useRef } from 'react';
interface Props { code: string; lines: number[]; compact?: boolean }
// Tokenization is for display only. React escapes every source token.
function tokens(line: string) {
  const regex = /(#.*$|"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|\b(?:def|class|return|for|in|if|else|elif|import|from|as|self|None|True|False|with|while|not|and|or|super|range)\b|\b\d+(?:\.\d+)?\b)/g;
  return line.split(regex).map((text, i) => {
    const kind = text.startsWith('#') ? 'comment' : /^["']/.test(text) ? 'string' : /^\d/.test(text) ? 'number' : /^(def|class|return|for|in|if|else|elif|import|from|as|self|None|True|False|with|while|not|and|or|super|range)$/.test(text) ? 'keyword' : '';
    return <span key={i} className={kind ? `syntax-${kind}` : undefined}>{text}</span>;
  });
}
export default function SourceViewer({ code, lines, compact = false }: Props) {
  const root = useRef<HTMLDivElement>(null);
  const allLines = code.split('\n'); const first = lines[0];
  const start = compact && first ? Math.max(0, first - 4) : 0;
  const end = compact && first ? Math.min(allLines.length, Math.max(...lines) + 4, start + 40) : allLines.length;
  useEffect(() => { if (!compact) root.current?.querySelector('.source-line.highlight')?.scrollIntoView({ block: 'center', behavior: 'smooth' }); }, [first, compact]);
  return <div ref={root} className={`source-viewer ${compact ? 'compact' : ''}`} aria-label="Original Python source">
    {allLines.slice(start, end).map((line, index) => {
      const n = index + start + 1; return <div key={n} className={`source-line ${lines.includes(n) ? 'highlight' : ''}`}><span className="line-number">{n}</span><code>{tokens(line) || ' '}</code></div>;
    })}
  </div>;
}
