import type { ModelFlow } from '../core/modelFlow';
import './ModelFlowSummary.css';

export default function ModelFlowSummary({ flow }: { flow: ModelFlow }) {
  const connected = !flow.audit.disconnected.length && !flow.audit.cycles;
  const output = flow.architecture.nodes.find(node => node.id === flow.audit.outputId)!;
  return <section className="model-flow-summary" aria-label="Input to output connectivity">
    <div className="mf-status"><span className={connected ? 'mf-connected' : 'mf-incomplete'}>{connected ? 'CONNECTED FLOW' : 'CHECK FLOW'}</span><code>{flow.entry}</code><span>1 input group · 1 output · {flow.audit.disconnected.length} disconnected</span></div>
    {flow.configuration && <p className="mf-configuration">{flow.configuration.label}<span>Inference semantics · {flow.configuration.detail === 'blocks' ? 'Blocks with internal operator replay' : 'Individual operator tensors'}</span></p>}
    <details><summary>{flow.configuration ? 'Final source output' : `Return consumers (${flow.returns.length})`}<span>{output.details}</span></summary><div className="mf-return-list">
      {flow.returns.map((usage, i) => <p key={i}><code>{usage.method}</code><span>returns <code>{usage.values.join(', ')}</code> to <code>{usage.caller}</code> at L{usage.line}{usage.conditional ? ' (conditional call)' : ''}</span></p>)}
      {flow.cachedStates.map((state, i) => <p key={`state-${i}`}><code>{state.name}</code><span>stored by <code>{state.producer}</code>, read by <code>{state.consumer}</code> in a later invocation</span></p>)}
      <p><code>Final output</code><span>{output.details}</span></p>
      {!flow.configuration && flow.audit.excluded > 0 && <p><code>{flow.audit.excluded} excluded</code><span>Unused statements and returns do not contribute to this entry point’s output.</span></p>}
    </div></details>
  </section>;
}
