import express, { type ErrorRequestHandler } from 'express';
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { z } from 'zod';
import { readProviderConfig, providerStatus, type ProviderConfig } from './config.js';
import { ProjectStore } from './store.js';
import { ProjectService, type SourcePipeline } from './service.js';
import { answerResearch } from './llm.js';
import { AppError } from './errors.js';

const repositoryInput = z.object({
  repoUrl: z.string().trim().url().max(500), modelPath: z.string().trim().min(1).max(500), ref: z.string().trim().min(1).max(200).optional(),
}).strict();
const researchInput = z.object({
  question: z.string().trim().min(1).max(4000), selectedNode: z.string().min(1).max(200).nullable().default(null),
  history: z.array(z.object({ role: z.enum(['user', 'assistant']), content: z.string().max(8000) }).strict()).max(10).optional(),
}).strict();

export interface AppOptions {
  config?: ProviderConfig; store?: ProjectStore; source?: SourcePipeline; fetcher?: typeof fetch; distDirectory?: string;
}

export function createApp(options: AppOptions = {}) {
  const app = express();
  app.disable('x-powered-by');
  const config = options.config ?? readProviderConfig();
  const store = options.store ?? new ProjectStore();
  const service = new ProjectService(store, config, options.source, options.fetcher);
  app.locals.service = service;
  app.use((req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'no-referrer');
    res.setHeader('Cache-Control', 'no-store');
    // The service is loopback-only. Reject browser cross-site writes, including file:// origins.
    const origin = req.get('origin');
    if (origin && !['GET', 'HEAD', 'OPTIONS'].includes(req.method)) {
      try {
        const host = new URL(origin).hostname;
        if (!['localhost', '127.0.0.1', '[::1]'].includes(host)) throw new Error('cross-site');
      } catch { next(new AppError('Write requests from external websites are not allowed.', 403)); return; }
    }
    next();
  });
  app.use(express.json({ limit: '64kb' }));
  app.get('/api/health', (_req, res) => { res.json(providerStatus(config)); });
  app.get('/api/projects', async (_req, res) => { res.json({ projects: await store.list() }); });
  app.post('/api/projects', async (req, res) => {
    const result = repositoryInput.safeParse(req.body);
    if (!result.success) throw new AppError('Check the repository URL, model .py path, and optional ref.');
    const project = await service.create(result.data);
    res.status(201).json({ project, url: `/v/${project.id}` });
  });
  app.get('/api/projects/:id', async (req, res) => { res.json({ project: await service.get(req.params.id) }); });
  app.post('/api/projects/:id/reanalyze', async (req, res) => { res.json({ project: await service.reanalyze(req.params.id) }); });
  app.post('/api/projects/:id/ask', async (req, res) => {
    const result = researchInput.safeParse(req.body);
    if (!result.success) throw new AppError('Questions must contain 1–4000 characters, with at most 10 history messages.');
    const project = await service.get(req.params.id);
    res.json(await answerResearch(project, result.data, config, options.fetcher));
  });
  app.use('/api', (_req, _res, next) => { next(new AppError('API endpoint not found.', 404)); });

  const distDirectory = options.distDirectory ?? resolve('dist');
  if (existsSync(resolve(distDirectory, 'index.html'))) {
    app.use(express.static(distDirectory, { index: false, dotfiles: 'deny' }));
    app.get(/^\/(?:v\/[a-f0-9-]+)?$/, (_req, res) => { res.sendFile(resolve(distDirectory, 'index.html')); });
  } else {
    app.get('/', (_req, res) => {
      res.status(503).json({ error: 'Web build not found. Run npm run dev, or run npm run build followed by npm start.' });
    });
  }
  app.use((_req, _res, next) => { next(new AppError('Page not found.', 404)); });
  const errorHandler: ErrorRequestHandler = (error, _req, res, _next) => {
    const status = error instanceof AppError ? error.status
      : typeof error.statusCode === 'number' && error.statusCode >= 400 && error.statusCode <= 599 ? error.statusCode
      : typeof error.status === 'number' && error.status >= 400 && error.status <= 599 ? error.status : 500;
    const message = status === 413 ? 'The request is too large.'
      : error instanceof SyntaxError && 'body' in error ? 'The request body is not valid JSON.'
      : status < 500 || error instanceof AppError || error.name === 'SourceError' ? error.message
      : 'The server could not complete the request. Check the configuration and project storage directory.';
    res.status(status).json({ error: message });
  };
  app.use(errorHandler);
  return app;
}
