import { randomUUID } from 'node:crypto';
import type { Architecture, ModelProject, RepositoryInput, SourceDocument, StaticAnalysis } from '../src/core/types.js';
import type { ProviderConfig } from './config.js';
import { fetchSource, analyzeSource, buildStaticArchitecture } from './source.js';
import { generateArchitecture } from './llm.js';
import { ProjectStore } from './store.js';
import { neuralFamily } from '../src/core/neuralFlow.js';

export interface SourcePipeline {
  fetchSource: (input: RepositoryInput) => Promise<SourceDocument>;
  analyzeSource: (source: SourceDocument) => Promise<StaticAnalysis>;
  buildStaticArchitecture: (source: SourceDocument, analysis: StaticAnalysis) => Architecture;
}
export const defaultSourcePipeline: SourcePipeline = { fetchSource, analyzeSource, buildStaticArchitecture };

export class ProjectService {
  constructor(readonly store: ProjectStore, readonly config: ProviderConfig,
    readonly source: SourcePipeline = defaultSourcePipeline, readonly fetcher: typeof fetch = fetch) {}

  async create(input: RepositoryInput): Promise<ModelProject> {
    const source = await this.source.fetchSource(input);
    const staticAnalysis = await this.source.analyzeSource(source);
    const architecture = this.config.configured && !neuralFamily({ staticAnalysis })
      ? await generateArchitecture(source, staticAnalysis, this.config, this.fetcher)
      : this.source.buildStaticArchitecture(source, staticAnalysis);
    const project: ModelProject = { id: randomUUID(), createdAt: new Date().toISOString(),
      input: { repoUrl: source.repoUrl, modelPath: source.modelPath, ...(input.ref ? { ref: input.ref } : {}) },
      source, staticAnalysis, architecture };
    await this.store.save(project);
    return project;
  }

  async get(id: string): Promise<ModelProject> {
    const project = await this.store.get(id);
    let refreshedAnalysis = false;
    const hasLegacyLanguage = (values: string[]) => values.some(value => /[\uac00-\ud7a3]/u.test(value));
    const sourceViewForLegacyAI = project.architecture.mode === 'llm' && hasLegacyLanguage([
      project.architecture.summary, ...project.architecture.nodes.map(node => node.description), ...project.architecture.limitations,
    ]);
    // Only generated descriptions/warnings are inspected. Imported code, labels and
    // expressions remain exact source data, whatever language their author used.
    if (project.architecture.mode === 'static' && hasLegacyLanguage([
      ...project.architecture.nodes.map(node => node.description),
      ...project.architecture.limitations, ...project.staticAnalysis.warnings,
    ])) {
      project.staticAnalysis = await this.source.analyzeSource(project.source);
      refreshedAnalysis = true;
      project.architecture = this.source.buildStaticArchitecture(project.source, project.staticAnalysis);
      await this.store.save(project);
    }
    // Upgrade source metadata locally, without re-requesting or replacing an LLM interpretation.
    if (!refreshedAnalysis && project.staticAnalysis.version !== 4) {
      project.staticAnalysis = await this.source.analyzeSource(project.source);
      await this.store.save(project);
    }
    if (sourceViewForLegacyAI) {
      const architecture = this.source.buildStaticArchitecture(project.source, project.staticAnalysis);
      return { ...project, architecture: { ...architecture, limitations: [...architecture.limitations,
        'An earlier AI interpretation is retained in project storage. This source view opens without regenerating it; Reanalyze updates that interpretation explicitly.'] } };
    }
    return project;
  }

  async reanalyze(id: string): Promise<ModelProject> {
    const project = await this.store.get(id);
    project.staticAnalysis = await this.source.analyzeSource(project.source);
    project.architecture = this.config.configured && !neuralFamily(project)
      ? await generateArchitecture(project.source, project.staticAnalysis, this.config, this.fetcher)
      : this.source.buildStaticArchitecture(project.source, project.staticAnalysis);
    await this.store.save(project);
    return project;
  }
}
