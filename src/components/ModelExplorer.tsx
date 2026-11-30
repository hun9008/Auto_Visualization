import type { ArchitectureEdge, ArchitectureNode, ModelProject, TensorSpec } from '../core/types';
import { neuralFamily } from '../core/neuralFlow';
import GnnExplorer from './GnnExplorer';
import NeuralExplorer from './NeuralExplorer';
import './ModelExplorer.css';
interface Props { project: ModelProject; nodes: ArchitectureNode[]; edges: ArchitectureEdge[]; specs: TensorSpec[]; selected: string | null; entry: string | null; active: boolean; configuration?: string; onSourceLines?: (lines:number[])=>void; onSelect: (id: string)=>void }
export default function ModelExplorer(props:Props){const family=neuralFamily(props.project);return <div className="model-explorer">{props.configuration&&<div className="ex-source-config"><span>SOURCE CONFIGURATION</span>{props.configuration}</div>}{family?<NeuralExplorer {...props}/>:<GnnExplorer {...props}/>}</div>;}
