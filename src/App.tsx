import { useEffect, useMemo, useState } from 'react';
import { Activity, AlertCircle, Box, Braces, Check, ChevronDown, ChevronRight, Code2, Copy, Download, ExternalLink, FileCode2, FolderGit2, GitBranch, Layers3, LoaderCircle, Network, Plus, RefreshCw, Sparkles, Terminal, X } from 'lucide-react';
import type { ArchitectureNode, ModelProject, ProjectSummary, ProviderStatus, RepositoryInput } from './core/types';
import { api, downloadFile } from './core/api';
import { layoutGraph } from './core/layout';
import { describeTensors } from './core/tensors';
import { buildModelFlow, modelFlowEntries } from './core/modelFlow';
import ModelExplorer from './components/ModelExplorer';
import SourceViewer from './components/SourceViewer';
import Copilot from './components/Copilot';
function Logo({ compact = false }: { compact?: boolean }) { return <span className="brand"><span className="brand-mark"><Network size={23} strokeWidth={1.8} /></span>{!compact && <><strong>Auto <span>Visualization</span></strong><span className="beta-tag">BETA</span></>}</span>; }
function projectIdFromPath() { return location.pathname.match(/^\/v\/([A-Za-z0-9-]+)\/?$/)?.[1] || null; }
const examples: { title: string; type: string; path: string; description: string; icon: typeof Box; color: string; repoUrl?: string }[] = [
  { title: 'LightGCN', type: 'Collaborative filtering', path: 'src/models/lightgcn.py', description: 'Lightweight propagation and layer combination', icon: Layers3, color: 'purple' },
  { title: 'MMGCN', type: 'Multimodal recommendation', path: 'src/models/mmgcn.py', description: 'Message passing with visual and text features', icon: Network, color: 'pink' },
  { title: 'Transformer', type: 'Encoder–decoder attention', path: 'torch/nn/modules/transformer.py', repoUrl: 'https://github.com/pytorch/pytorch', description: 'Multi-head attention, normalization and feed-forward blocks', icon: Layers3, color: 'blue' },
  { title: 'ResNet', type: 'Convolutional vision model', path: 'torchvision/models/resnet.py', repoUrl: 'https://github.com/pytorch/vision', description: 'Convolutions, residual paths and source-defined variants', icon: Box, color: 'pink' },
  { title: 'LATTICE', type: 'Item–item graph', path: 'src/models/lattice.py', description: 'Connections in a multimodal item graph', icon: Box, color: 'blue' },
];
export default function App() {
  const [project, setProject] = useState<ModelProject | null>(null), [projectId, setProjectId] = useState(projectIdFromPath);
  const [projects, setProjects] = useState<ProjectSummary[]>([]), [status, setStatus] = useState<ProviderStatus | null>(null);
  const [loading, setLoading] = useState(Boolean(projectId)), [error, setError] = useState(''), [showImport, setShowImport] = useState(false);
  const [input, setInput] = useState<RepositoryInput>({ repoUrl: 'https://github.com/enoche/MMRec', modelPath: 'src/models/lightgcn.py', ref: '' });
  const [selected, setSelected] = useState<string | null>(null), [stream, setStream] = useState('all');
  const [drawer, setDrawer] = useState<'source' | 'copilot' | null>(null);
  const [activeSourceLines,setActiveSourceLines] = useState<number[]>([]);
  const [copied, setCopied] = useState(false);
  function refreshList() { void api.projects().then(r => setProjects(r.projects)).catch(() => {}); }
  useEffect(() => { void api.status().then(setStatus).catch(() => setStatus({ configured: false, provider: '', model: '', message: 'Cannot reach the API server. Start it with npm run dev.' })); refreshList(); }, []);
  useEffect(() => { const pop = () => { setProjectId(projectIdFromPath()); setError(''); }; window.addEventListener('popstate', pop); return () => window.removeEventListener('popstate', pop); }, []);
  function acceptProject(value: ModelProject) { const primaryStream = modelFlowEntries(value)[0] ? `flow:${modelFlowEntries(value)[0]}` : value.architecture.nodes.find(n => n.stream?.endsWith('.forward'))?.stream || 'all'; setProject(value); setSelected(value.architecture.nodes.find(n => primaryStream === 'all' || n.stream === primaryStream)?.id || null); setStream(primaryStream); setDrawer(null); setActiveSourceLines([]); }
  useEffect(() => {
    if (!projectId) { setProject(null); setLoading(false); return; }
    if (project?.id === projectId) return;
    let cancelled = false; setLoading(true); setError('');
    api.project(projectId).then(r => { if (!cancelled) acceptProject(r.project); }).catch(e => { if (!cancelled) setError(e.message); }).finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [projectId, project?.id]);
  function navigate(path: string) { history.pushState({}, '', path); setProjectId(projectIdFromPath()); setError(''); setShowImport(false); }
  async function createProject(value = input) {
    setLoading(true); setError('');
    try { const result = await api.create(value); acceptProject(result.project); navigate(result.url); refreshList(); }
    catch (e) { setError(e instanceof Error ? e.message : 'Could not import the model.'); }
    finally { setLoading(false); }
  }
  const flowEntries = useMemo(() => project ? modelFlowEntries(project) : [], [project]);
  const flowResult = useMemo(() => { try { return { flow: project && stream.startsWith('flow:') ? buildModelFlow(project, stream.slice(5)) : null, error: '' }; } catch (error) { return { flow: null, error: error instanceof Error ? error.message : 'Could not resolve this source program.' }; } }, [project, stream]);
  const flow = flowResult.flow;
  const architecture = flow?.architecture || project?.architecture;
  const visualProject = useMemo(() => project && architecture ? { ...project, architecture } : null, [project, architecture]);
  const streams = useMemo(() => [...new Set(project?.architecture.nodes.map(n => n.stream).filter((s): s is string => Boolean(s)))], [project]);
  const nodes = useMemo(() => {
    const filtered = architecture?.nodes.filter(n => !!flow || !!flowResult.error || stream === 'all' || n.stream === stream) || [];
    if (flow?.configuration) return filtered;
    const layout = layoutGraph(filtered, architecture?.edges || []);
    return [...filtered].sort((a, b) => { const pa = layout.positions.get(a.id)!, pb = layout.positions.get(b.id)!; return pa.x - pb.x || pa.y - pb.y; });
  }, [architecture, stream, flow, flowResult.error]);
  const nodeIds = useMemo(() => new Set(nodes.map(n => n.id)), [nodes]);
  const edges = useMemo(() => architecture?.edges.filter(e => nodeIds.has(e.source) && nodeIds.has(e.target)) || [], [architecture, nodeIds]);
  const selectedNode = architecture?.nodes.find(n => n.id === selected);
  const allTensors = useMemo(() => visualProject ? describeTensors(visualProject) : [], [visualProject]);
  const tensors = useMemo(() => allTensors.filter(t => nodeIds.has(t.nodeId)), [allTensors, nodeIds]);
  async function recoverProject() {
    if (!projectId) return; setLoading(true); setError('');
    try { const result = await api.reanalyze(projectId); acceptProject(result.project); refreshList(); }
    catch (e) { setError(e instanceof Error ? e.message : 'Could not reanalyze this saved project.'); }
    finally { setLoading(false); }
  }
  useEffect(() => { if (nodes.length && !nodes.some(n => n.id === selected)) setSelected(nodes[0].id); }, [nodes, selected]);
  async function reanalyze() { if (!project) return; setLoading(true); setError(''); try { const r = await api.reanalyze(project.id); acceptProject(r.project); refreshList(); } catch (e) { setError(e instanceof Error ? e.message : 'Could not reanalyze the saved source.'); } finally { setLoading(false); } }
  function exportProject(format: 'json' | 'md') {
    if (!project) return;
    const filename = project.architecture.title.replace(/[^a-zA-Z0-9_-]/g, '_');
    if (format === 'json') downloadFile(`${filename}.json`, JSON.stringify(project, null, 2), 'application/json');
    else downloadFile(`${filename}.md`, `# ${project.architecture.title}\n\n${project.architecture.summary}\n\nRepository: ${project.source.repoUrl}\nModel: ${project.source.modelPath}\nCommit: ${project.source.commitSha}\nAnalysis: ${project.architecture.mode}\n\n` + project.architecture.nodes.map(n => `## ${n.label}\n\n${n.description}\n\nSource lines: ${n.sourceLines.join(', ')}\n\n\`\`\`python\n${n.details}\n\`\`\`\n`).join('\n') + '\n## Limitations\n\n' + project.architecture.limitations.map(l => `- ${l}`).join('\n'), 'text/markdown');
  }
  const importForm = <form className="import-form" onSubmit={e => { e.preventDefault(); void createProject(); }}>
    <div className="form-field"><label htmlFor="repo-url"><FolderGit2 size={15} /> GitHub repository</label><input id="repo-url" type="url" required placeholder="https://github.com/owner/repository" value={input.repoUrl} disabled={loading} onChange={e => setInput({ ...input, repoUrl: e.target.value })} /></div>
    <div className="form-row"><div className="form-field model-path-field"><label htmlFor="model-path"><FileCode2 size={15} /> Model file</label><input id="model-path" required pattern=".*\.py" placeholder="src/models/model.py" value={input.modelPath} disabled={loading} onChange={e => setInput({ ...input, modelPath: e.target.value })} /></div><div className="form-field ref-field"><label htmlFor="git-ref"><GitBranch size={15} /> Ref <span>optional</span></label><input id="git-ref" placeholder="default branch" value={input.ref} disabled={loading} onChange={e => setInput({ ...input, ref: e.target.value })} /></div></div>
    {error && <div className="error-banner" role="alert"><AlertCircle size={17} /><span>{error}</span></div>}
    <div className="form-bottom"><span><span className="tiny-dot green" /> Public repositories · Python source analysis</span><button className="primary-button" type="submit" disabled={loading}>{loading ? <><LoaderCircle className="spin" size={17} /> Analyzing model…</> : <><Network size={17} /> Visualize model</>}</button></div>
  </form>;
  return <div className={`app ${project ? 'has-project' : 'home'} ${project ? 'explore-mode' : ''}`}>
    <header className="topbar"><button className="logo-button" onClick={() => navigate('/')} aria-label="Auto Visualization home"><Logo /></button><nav><span className="nav-active">Model explorer</span><a href={project?.source.repoUrl || "https://github.com/enoche/MMRec"} target="_blank" rel="noreferrer">{project ? 'Repository' : 'MMRec'} <ExternalLink size={12} /></a></nav><div className="topbar-right"><span className={`provider-pill ${status?.configured ? 'connected' : ''}`} title={status?.message}><span className="tiny-dot" />{status?.configured ? status.model : 'Static analysis'}</span><span className="local-tag"><Terminal size={13} /> LOCAL WORKSPACE</span></div></header>
    {!project ? <main className="home-main">
      <div className="home-content"><div className="hero-kicker"><span className="mini-square"><Braces size={14} /></span> FROM SOURCE TO STRUCTURE</div><h1>From model code<br /><span>to visible tensors.</span></h1><p className="hero-description">Connect a repository and a Python model file.<br />Follow tensors from input to output, alongside the code.</p>
        {projectId && error && <div className="recovery-card"><strong>This workspace needs reanalysis</strong><p>The saved source is retained. Regenerate its architecture to use the current English interface.</p><button className="secondary-button" disabled={loading} onClick={() => void recoverProject()}>Reanalyze saved source</button></div>}<div className="import-card"><div className="card-heading"><span className="section-icon"><FolderGit2 size={19} /></span><div><h2>Import a model</h2><p>Start with source code. No training setup required.</p></div></div>{importForm}</div>
        <div className="examples-heading"><span>Explore a model</span><span>Official source implementations</span></div><div className="example-grid">{examples.map(example => <button className={`example-card ${example.color}`} key={example.title} disabled={loading} onClick={() => { const value = { repoUrl: example.repoUrl || 'https://github.com/enoche/MMRec', modelPath: example.path, ref: '' }; setInput(value); void createProject(value); }}><span className="example-top"><example.icon size={19} /><span>{example.type}</span><Plus size={14} /></span><strong>{example.title}</strong><p>{example.description}</p><code>{example.path.split('/').at(-1)}</code></button>)}</div>
        {projects.length > 0 && <div className="recent-section"><div className="examples-heading"><span>Recent workspaces</span><span>Saved locally</span></div>{projects.slice(0, 4).map(p => <button key={p.id} className="recent-project" onClick={() => navigate(`/v/${p.id}`)}><FileCode2 size={17} /><span><strong>{p.title}</strong><small>{p.modelPath}</small></span><span className="mode-tag">{p.mode}</span><ChevronRight size={16} /></button>)}</div>}
      </div><aside className="hero-visual" aria-label="An example of code becoming a tensor pipeline"><div className="orbit orbit-one" /><div className="orbit orbit-two" /><div className="visual-badge"><span className="tiny-dot green" /> Source-grounded exploration</div><div className="hero-code-window"><div className="window-header"><span /><span /><span /><code>your_model.py</code><FileCode2 size={13} /></div><div className="hero-code"><span className="syntax-keyword">def</span> <span className="syntax-number">forward</span>(self):<br />&nbsp;&nbsp;h = self.embedding(x)<br />&nbsp;&nbsp;<span className="syntax-keyword">for</span> layer <span className="syntax-keyword">in</span> self.layers:<br />&nbsp;&nbsp;&nbsp;&nbsp;h = layer(h, edges)<br />&nbsp;&nbsp;<span className="syntax-keyword">return</span> self.readout(h)</div></div><div className="hero-wire wire-one" /><div className="hero-wire wire-two" /><div className="hero-node node-a"><span className="node-icon lavender"><Layers3 size={20} /></span><div><small>EMBEDDING</small><strong>Node representations</strong><code>self.embedding(x)</code></div></div><div className="hero-node node-b"><span className="node-icon blue"><Network size={20} /></span><div><small>PROPAGATION</small><strong>Message passing</strong><code>layer(h, edges)</code></div><span className="loop-tag">for loop</span></div><div className="hero-node node-c"><span className="node-icon mint"><Activity size={20} /></span><div><small>OUTPUT</small><strong>Readout</strong><code>self.readout(h)</code></div></div><div className="visual-footer"><Code2 size={14} /><span>Source-backed structure · Unknown values stay explicit</span></div></aside>
      <footer className="home-footer"><span><Network size={14} /> A clearer view of graph learning.</span><span>GNN · Transformer · ResNet · Multimodal models</span><span>Static analysis without executing source</span></footer>
    </main> : <>
      <div className="project-bar"><div className="project-identity"><span className="project-icon"><Network size={23} /></span><div><div className="breadcrumb"><span>{project.source.repoUrl.replace('https://github.com/', '')}</span><ChevronRight size={12} /><span>{project.source.modelPath.split('/').at(-1)}</span></div><div className="title-row"><h1>{architecture!.title}</h1><span className={`mode-tag ${architecture!.mode}`}>{architecture!.mode === 'llm' ? 'AI + SOURCE' : 'STATIC'}</span></div></div></div><div className="project-actions"><button className="secondary-button" onClick={() => setShowImport(true)}><Plus size={15} /> New model</button><details className="export-menu"><summary className="secondary-button"><Download size={15} /><span>Export</span><ChevronDown size={12} /></summary><div><button onClick={() => exportProject('json')}>Project JSON</button><button onClick={() => exportProject('md')}>Research notes (Markdown)</button></div></details><button className="icon-button" title="Reanalyze the saved commit without downloading source again" aria-label="Reanalyze saved source" disabled={loading} onClick={() => void reanalyze()}><RefreshCw size={16} /></button></div></div>
      {error && !showImport && <div className="workspace-error error-banner" role="alert"><AlertCircle size={16} />{error}<button className="icon-button" aria-label="Dismiss error" onClick={() => setError('')}><X size={14} /></button></div>}
      <main className="workspace explorer-layout">
        <section className="visual-panel"><div className="visual-toolbar unified-toolbar"><div className="unified-view-label"><Network size={16}/><strong>Architecture & tensors</strong><span>One connected calculation</span></div>{streams.length > 0 && <div className="select-wrap"><select aria-label="Filter by method" value={stream} onChange={e => { setStream(e.target.value); }}>{flowEntries.length > 0 && <optgroup label="Input to output">{flowEntries.map(entry => <option key={entry} value={`flow:${entry}`}>End-to-end · {entry.endsWith('/operators') ? entry.split('.').at(-1)!.replace('/operators', ' · operator tensors') : entry.split('.').at(-1)}</option>)}</optgroup>}<optgroup label="Source method details"><option value="all">All source methods</option>{streams.map(s => <option key={s} value={s}>{s}</option>)}</optgroup></select><ChevronDown size={12} /></div>}<div className="unified-tools"><button className="secondary-button" onClick={()=>setDrawer('source')}><Code2 size={14}/> Source</button><button className="secondary-button" onClick={()=>setDrawer('copilot')}><Sparkles size={14}/> Research AI</button></div></div>
          {flowResult.error && <div className="error-banner" role="alert">{flowResult.error} Source method details remain available; this program has not been verified.</div>}
          <div className="explorer-host active"><ModelExplorer key={project.id + stream} project={visualProject!} nodes={nodes} edges={edges} specs={tensors} selected={selected} active={drawer === null} configuration={flow?.configuration?.label} entry={stream.startsWith('flow:') ? stream.slice(5) : null} onSourceLines={setActiveSourceLines} onSelect={id => setSelected(id)} /></div>
          <div className="canvas-status"><span><span className="tiny-dot green" /> Pinned commit · Source citations</span><span>Source shapes · Connected reduced examples</span></div>
        </section>
        {drawer && <div className="workspace-drawer-backdrop" onClick={()=>setDrawer(null)}><aside className="workspace-drawer" role="dialog" aria-modal="true" aria-label={drawer==='source'?'Model source':'Research AI'} onClick={event=>event.stopPropagation()}><div className="workspace-drawer-title"><strong>{drawer==='source'?project.source.modelPath:'Research AI'}</strong><button className="icon-button" aria-label="Close drawer" onClick={()=>setDrawer(null)}><X size={19}/></button></div>{drawer==='source'?<div className="full-source"><SourceViewer code={project.source.code} lines={activeSourceLines.length?activeSourceLines:selectedNode?.sourceLines || []}/></div>:<Copilot key={project.id + stream} project={visualProject!} selected={selected} status={status} onSelect={id=>{setSelected(id);setDrawer(null);}}/>}</aside></div>}
      </main><footer className="workspace-footer"><span>Auto Visualization <i> / </i> Local research workspace</span><button onClick={() => { void navigator.clipboard.writeText(location.href).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1800); }).catch(() => setError('Could not copy the URL. Use the address in your browser.')); }}>{copied ? <Check size={12} /> : <Copy size={12} />}{copied ? 'Copied' : 'Copy local URL'}</button></footer>
    </>}
    {showImport && <div className="modal-backdrop" onClick={() => { if (!loading) { setShowImport(false); setError(''); } }}><div className="import-modal" role="dialog" aria-modal="true" aria-labelledby="import-title" onClick={e => e.stopPropagation()}><div className="modal-heading"><h2 id="import-title">Import a model</h2><button className="icon-button" disabled={loading} aria-label="Close" onClick={() => { setShowImport(false); setError(''); }}><X size={20} /></button></div><p>Explore a model from another repository in the same way.</p>{importForm}</div></div>}
    {loading && <div className="loading-overlay" role="status" aria-live="polite"><div><span className="loading-network"><Network size={30} /></span><h3>Reading the model structure</h3><p>Fetching source · Python AST analysis{status?.configured ? ' · AI architecture synthesis' : ''}</p><LoaderCircle className="spin" size={21} /><small>Imported model code is never executed</small></div></div>}
  </div>;
}
