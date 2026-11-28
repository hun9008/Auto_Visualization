import { useState } from 'react';
import { AlertCircle, BookOpen, LoaderCircle, Send, Sparkles } from 'lucide-react';
import type { ModelProject, ProviderStatus, ResearchAnswer } from '../core/types';
import { api } from '../core/api';
interface Props { project: ModelProject; selected: string | null; status: ProviderStatus | null; onSelect: (id: string) => void }
export default function Copilot({ project, selected, status, onSelect }: Props) {
  const [question, setQuestion] = useState('');
  const [messages, setMessages] = useState<{ question: string; response: ResearchAnswer }[]>([]);
  const [busy, setBusy] = useState(false), [error, setError] = useState('');
  async function ask(value: string) {
    if (!value.trim() || busy) return;
    setBusy(true); setError('');
    try {
      const history = messages.slice(-3).flatMap(m => [{ role: 'user' as const, content: m.question }, { role: 'assistant' as const, content: m.response.answer }]);
      const response = await api.ask(project.id, { question: value.trim(), selectedNode: selected, history });
      setMessages(m => [...m, { question: value, response }]); setQuestion('');
    } catch (e) { setError(e instanceof Error ? e.message : 'The analysis request failed.'); }
    finally { setBusy(false); }
  }
  const prompts = ['Explain message passing in this model using source evidence.', 'What should I inspect when comparing this implementation with other GNNs?', 'Which settings and files are missing for reproducing an experiment?'];
  return <div className="copilot">
    <div className="copilot-intro"><span className="copilot-icon"><Sparkles size={20} /></span><h3>A research partner for your code</h3><p>Ask about this source and the selected operation. Follow each answer back to its code evidence.</p></div>
    {!status?.configured && <div className="provider-guide"><AlertCircle size={17} /><div><strong>Connect an LLM to continue</strong><p>Add <code>LLM_MODEL</code> and <code>LLM_API_KEY</code> to <code>.env</code> in the project root, then restart the server. Use <code>LLM_BASE_URL</code> to connect a local model.</p><span>API keys remain on the server.</span></div></div>}
    {messages.length === 0 && <div className="suggested-prompts">{prompts.map(p => <button key={p} disabled={!status?.configured || busy} onClick={() => void ask(p)}><Sparkles size={13} /><span>{p}</span></button>)}</div>}
    {messages.map((message, i) => <div key={i} className="conversation-turn"><div className="user-question">{message.question}</div><div className="assistant-answer"><span className="answer-label"><Sparkles size={13} /> {message.response.model}</span><p>{message.response.answer}</p>{message.response.evidence.map((e, j) => <div className="evidence" key={j}><BookOpen size={13} /><span><b>L{e.lines.join(', L')}</b> {e.explanation}</span></div>)}{message.response.suggestedNodeIds.map(id => { const node = project.architecture.nodes.find(n => n.id === id); return node ? <button key={id} className="text-button" onClick={() => onSelect(id)}>{node.label} — inspect operation</button> : null; })}{message.response.caveats.length > 0 && <div className="answer-caveats">{message.response.caveats.join('\n')}</div>}</div></div>)}
    {error && <div className="error-banner" role="alert"><AlertCircle size={16} />{error}</div>}
    <form className="question-form" onSubmit={e => { e.preventDefault(); void ask(question); }}><label className="sr-only" htmlFor="research-question">Question about the model</label><textarea id="research-question" placeholder={status?.configured ? 'Ask a question about this model…' : 'Configure an LLM to ask questions'} value={question} disabled={busy || !status?.configured} onChange={e => setQuestion(e.target.value)} maxLength={4000} rows={3} /><div><span>{selected ? 'The selected operation is included' : 'The model source is included'}</span><button className="icon-button send-button" type="submit" disabled={busy || !status?.configured || !question.trim()} aria-label="Send question">{busy ? <LoaderCircle className="spin" size={16} /> : <Send size={16} />}</button></div></form>
    <p className="ai-footnote">Verify AI interpretations against the source. These answers do not report measured runtime results.</p>
  </div>;
}
