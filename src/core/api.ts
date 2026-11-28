import type { ModelProject, ProjectSummary, ProviderStatus, RepositoryInput, ResearchAnswer, ResearchRequest } from './types';
async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, { ...options, headers: { 'Content-Type': 'application/json', ...options?.headers } });
  const body = await response.json().catch(() => ({ error: 'Cannot read the server response. Check that the API server is running.' }));
  if (!response.ok) throw new Error(body.error || `Request failed (${response.status}).`);
  return body as T;
}
export const api = {
  status: () => request<ProviderStatus>('/api/health'),
  projects: () => request<{ projects: ProjectSummary[] }>('/api/projects'),
  project: (id: string) => request<{ project: ModelProject }>(`/api/projects/${encodeURIComponent(id)}`),
  create: (input: RepositoryInput) => request<{ project: ModelProject; url: string }>('/api/projects', { method: 'POST', body: JSON.stringify({ ...input, ref: input.ref?.trim() || undefined }) }),
  reanalyze: (id: string) => request<{ project: ModelProject }>(`/api/projects/${encodeURIComponent(id)}/reanalyze`, { method: 'POST', body: '{}' }),
  ask: (id: string, input: ResearchRequest) => request<ResearchAnswer>(`/api/projects/${encodeURIComponent(id)}/ask`, { method: 'POST', body: JSON.stringify(input) }),
};
export function downloadFile(filename: string, content: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const anchor = document.createElement('a'); anchor.href = url; anchor.download = filename; anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
