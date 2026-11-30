export interface RepositoryInput { repoUrl: string; modelPath: string; ref?: string }
export interface SourceDocument {
  repoUrl: string; modelPath: string; ref: string; commitSha: string;
  rawUrl: string; code: string; lineCount: number;
}
export type OperationKind = 'input' | 'embedding' | 'linear' | 'propagation' | 'activation' | 'aggregation' | 'fusion' | 'normalization' | 'scoring' | 'output' | 'operation';
export interface SourceOperation {
  id: string; label: string; expression: string; line: number; endLine: number;
  kind: OperationKind; inputs: string[]; output: string | null;
  writes?: string[];
  callables?: string[];
  calls?: SourceCall[];
  returns?: string[];
  returnSites?: { expression: string; values: string[]; line: number; endLine: number }[];
}
export interface SourceCall {
  key?: string;
  target: string; expression: string; line: number; endLine: number;
  arguments: { parameter: string; expression: string; inputs: string[]; calls?: string[] }[];
  conditional: boolean;
}
export interface StaticAnalysis {
  version?: number;
  classes: { name: string; line: number; bases: string[] }[];
  methods: { name: string; line: number; endLine: number }[];
  symbols: { name: string; expression: string; line: number; kind: 'module' | 'parameter' | 'operation' }[];
  forwardOperations: SourceOperation[];
  warnings: string[];
  program?: SourceProgram;
}
export interface ProgramExpression {
  type: string; text: string; line: number; endLine: number;
  name?: string; value?: string | number | boolean | null; operator?: string;
  args?: ProgramExpression[]; keywords?: Record<string, ProgramExpression>;
  left?: ProgramExpression; right?: ProgramExpression; items?: ProgramExpression[];
}
export interface ProgramStatement {
  type: string; text: string; line: number; endLine: number; targets?: string[];
  value?: ProgramExpression; test?: ProgramExpression; body?: ProgramStatement[]; otherwise?: ProgramStatement[];
  iterator?: ProgramExpression; target?: string;
}
export interface ProgramMethod { name: string; line: number; endLine: number; parameters: string[]; defaults: Record<string, ProgramExpression>; body: ProgramStatement[] }
export interface ProgramClass { name: string; line: number; endLine: number; attributes: Record<string, ProgramExpression>; methods: Record<string, ProgramMethod> }
export interface SourceProgram { classes: ProgramClass[]; functions: Record<string, ProgramMethod> }
export type NeuralOperator = 'conv2d' | 'batchnorm' | 'layernorm' | 'relu' | 'gelu' | 'linear' | 'maxpool' | 'avgpool' | 'flatten' | 'add' | 'dropout' | 'attention' | 'repeat' | 'reshape' | 'softmax' | 'matmul';
export interface NeuralStep { operator: NeuralOperator; label: string; expression: string; sourceLines: number[]; parameters: Record<string, string | number | boolean>; axes: TensorAxis[]; inputNames: string[]; inputNodeIds?: string[]; outputNodeId?: string }
export interface ArchitectureNode {
  id: string; label: string; kind: OperationKind; description: string;
  sourceLines: number[]; details: string; shape: string | null; stream?: string;
  sourceOperationId?: string;
  flowRole?: 'entry' | 'input' | 'state' | 'argument' | 'return' | 'result' | 'output';
  callPath?: string;
  returnTo?: string;
  collapsed?: boolean;
  neural?: NeuralStep;
  programSteps?: NeuralStep[];
  tensorAxes?: TensorAxis[];
  tensorName?: string;
  groupId?: string;
  executionOrder?: number;
}
export interface ArchitectureEdge { source: string; target: string; label?: string; kind?: 'data' | 'argument' | 'return' | 'state' }
export interface Architecture {
  title: string; summary: string; nodes: ArchitectureNode[]; edges: ArchitectureEdge[];
  limitations: string[]; mode: 'static' | 'llm'; provider?: string; model?: string;
}
export interface ModelProject {
  id: string; createdAt: string; input: RepositoryInput; source: SourceDocument;
  staticAnalysis: StaticAnalysis; architecture: Architecture;
}
export interface ProjectSummary {
  id: string; title: string; repoUrl: string; modelPath: string; createdAt: string; mode: 'static' | 'llm';
}
export interface ProviderStatus { configured: boolean; provider: string; model: string; message: string }
export interface ResearchRequest { question: string; selectedNode: string | null; history?: { role: 'user' | 'assistant'; content: string }[] }
export interface ResearchAnswer { answer: string; evidence: { lines: number[]; explanation: string }[]; caveats: string[]; suggestedNodeIds: string[]; provider: string; model: string }

/** A source-backed or explicitly symbolic tensor representation, never a runtime claim. */
export interface TensorAxis { label: string; size: number | null }
export interface TensorSpec {
  id: string;
  nodeId: string;
  name: string;
  role: 'input' | 'parameter' | 'intermediate' | 'output';
  axes: TensorAxis[];
  notation: string;
  operation: string;
  sourceLines: number[];
  evidence: 'source' | 'symbolic';
  explanation: string;
}
export interface TensorPreview {
  shape: [number, number, number];
  values: number[];
  provenance: 'illustrative';
}
export interface TensorCellSelection { nodeId: string; row: number; column: number; depth: number }

export type PropagationFamily = 'lightgcn' | 'gcn' | 'mean';
export interface DemoGraphNode { id: string; label: string; kind: 'user' | 'item'; features: number[] }
export interface DemoGraphEdge { source: string; target: string }
export interface DemoGraph { name: string; nodes: DemoGraphNode[]; edges: DemoGraphEdge[] }
export interface NeighborMessage { sourceIndex: number; targetIndex: number; weight: number; input: number[]; weighted: number[] }
export interface PropagationLayer {
  index: number; input: number[][]; aggregated: number[][]; transformed: number[][]; output: number[][];
  messages: NeighborMessage[];
}
export type PropagationPhase = 'input' | 'normalize' | 'message' | 'aggregate' | 'transform' | 'activate' | 'commit' | 'combine' | 'score' | 'complete';
export interface PropagationFrame {
  id: string; phase: PropagationPhase; layer: number; targetIndex: number | null; featureIndex: number | null;
  title: string; description: string; duration: number;
}
export interface PropagationRun {
  family: PropagationFamily; graph: DemoGraph; adjacency: number[][]; normalizedAdjacency: number[][]; degrees: number[];
  weightMatrix: number[][]; layers: PropagationLayer[]; embeddings: number[][][]; finalEmbeddings: number[][];
  combineWeights: number[]; scores: { userIndex: number; itemIndex: number; value: number; seen: boolean }[];
  frames: PropagationFrame[];
}
