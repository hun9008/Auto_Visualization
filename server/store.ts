import { mkdir, readFile, readdir, rename, writeFile } from 'node:fs/promises';
import { resolve, join } from 'node:path';
import { randomUUID } from 'node:crypto';
import type { ModelProject, ProjectSummary } from '../src/core/types.js';
import { AppError } from './errors.js';

const ID_PATTERN = /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/;
export class ProjectStore {
  readonly directory: string;
  // Preserve the original data location so existing saved workspace URLs still resolve.
  constructor(directory = resolve('.graphlab/projects')) { this.directory = directory; }

  private path(id: string): string {
    if (!ID_PATTERN.test(id)) throw new AppError('Invalid project ID.', 400);
    return join(this.directory, `${id}.json`);
  }

  async save(project: ModelProject): Promise<void> {
    const path = this.path(project.id);
    await mkdir(this.directory, { recursive: true });
    const temporaryPath = `${path}.${randomUUID()}.tmp`;
    await writeFile(temporaryPath, JSON.stringify(project, null, 2), { encoding: 'utf8', mode: 0o600 });
    await rename(temporaryPath, path);
  }

  async get(id: string): Promise<ModelProject> {
    const path = this.path(id);
    try { return JSON.parse(await readFile(path, 'utf8')) as ModelProject; }
    catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') throw new AppError('Saved project not found.', 404);
      throw new AppError('Could not read the saved project.', 500);
    }
  }

  async list(): Promise<ProjectSummary[]> {
    let files: string[];
    try { files = await readdir(this.directory); }
    catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') return [];
      throw error;
    }
    const projects = await Promise.all(files.filter(file => file.endsWith('.json')).map(async file => {
      try {
        const project = await this.get(file.slice(0, -5));
        return { id: project.id, title: project.architecture.title, repoUrl: project.source.repoUrl,
          modelPath: project.source.modelPath, createdAt: project.createdAt, mode: project.architecture.mode } satisfies ProjectSummary;
      } catch { return null; }
    }));
    return projects.filter((project): project is ProjectSummary => project !== null)
      .sort((a, b) => b.createdAt.localeCompare(a.createdAt));
  }
}
