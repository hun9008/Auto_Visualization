import type { ProviderStatus } from '../src/core/types.js';

export interface ProviderConfig {
  baseUrl: string;
  apiKey: string;
  model: string;
  provider: string;
  configured: boolean;
  timeoutMs: number;
}

export function readProviderConfig(env: NodeJS.ProcessEnv = process.env): ProviderConfig {
  const baseUrl = (env.LLM_BASE_URL?.trim() || 'https://api.openai.com/v1').replace(/\/+$/, '');
  const model = env.LLM_MODEL?.trim() || '';
  const apiKey = env.LLM_API_KEY?.trim() || '';
  let provider = 'OpenAI-compatible';
  let local = false;
  try {
    const url = new URL(baseUrl);
    local = ['localhost', '127.0.0.1', '[::1]'].includes(url.hostname);
    provider = url.hostname === 'api.openai.com' ? 'OpenAI' : local ? 'Local / Ollama' : url.hostname;
    if (!['http:', 'https:'].includes(url.protocol)) return { baseUrl, apiKey, model, provider, configured: false, timeoutMs: 60_000 };
  } catch {
    return { baseUrl, apiKey, model, provider, configured: false, timeoutMs: 60_000 };
  }
  return { baseUrl, apiKey, model, provider, configured: !!model && (!!apiKey || local), timeoutMs: 60_000 };
}

export function providerStatus(config: ProviderConfig): ProviderStatus {
  return {
    configured: config.configured,
    provider: config.provider,
    model: config.model,
    message: config.configured
      ? 'LLM configuration is ready. An analysis request will verify the connection.'
      : 'Static analysis mode. Set LLM_MODEL and LLM_API_KEY in .env, or connect a local Ollama model.',
  };
}

export function loadEnvironment(): void {
  try { process.loadEnvFile('.env'); }
  catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
  }
}
