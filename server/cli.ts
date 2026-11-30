import { parseArgs } from 'node:util';
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { createApp } from './app.js';
import { loadEnvironment, readProviderConfig } from './config.js';
import { ProjectStore } from './store.js';
import { ProjectService } from './service.js';

const HELP = `Auto Visualization — repository source to a local architecture workspace

Usage:
  npm run visualize -- --repo <GitHub URL> --model <relative/model.py> [options]

Options:
  --repo <URL>       Public GitHub repository URL
  --model <path.py>  Repository-relative Python model path
  --ref <ref>        Optional branch, tag or commit (default: repository default branch)
  --port <number>    Local port (default: 3001)
  --no-open         Print the URL without opening a browser
  --help            Show this help

The source is parsed, never executed. LLM configuration is read from .env.
Without a provider, the workspace is explicitly labeled as static analysis.`;

async function main(): Promise<void> {
  const { values } = parseArgs({ options: {
    repo: { type: 'string' }, model: { type: 'string' }, ref: { type: 'string' },
    port: { type: 'string', default: '3001' }, 'no-open': { type: 'boolean', default: false }, help: { type: 'boolean', default: false },
  }, allowPositionals: false, strict: true });
  if (values.help) { console.log(HELP); return; }
  if (!values.repo || !values.model) throw new Error('A repository URL and model path are required. Run with --help for usage.');
  const port = Number(values.port);
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('--port must be an integer between 1 and 65535.');
  if (!existsSync(resolve('dist/index.html'))) throw new Error('Web build not found. Run npm run build first.');
  loadEnvironment();
  const config = readProviderConfig();
  const store = new ProjectStore();
  const service = new ProjectService(store, config);
  console.log(`Fetching source and starting ${config.configured ? 'LLM' : 'static AST'} analysis…`);
  const project = await service.create({ repoUrl: values.repo, modelPath: values.model, ...(values.ref ? { ref: values.ref } : {}) });
  const app = createApp({ config, store });
  await new Promise<void>((resolveReady, reject) => {
    const server = app.listen(port, '127.0.0.1', () => {
      const url = `http://127.0.0.1:${port}/v/${project.id}`;
      console.log(`\n${project.architecture.title} · ${project.architecture.mode.toUpperCase()}\n${url}\n\nPress Ctrl+C to stop the server.`);
      if (!values['no-open']) {
        const command = process.platform === 'darwin' ? 'open' : process.platform === 'win32' ? 'rundll32' : 'xdg-open';
        const args = process.platform === 'win32' ? ['url.dll,FileProtocolHandler', url] : [url];
        const child = spawn(command, args, { stdio: 'ignore', detached: true });
        child.on('error', () => { console.log('Could not open the browser automatically. Open the URL above manually.'); });
        child.unref();
      }
      resolveReady();
    });
    server.on('error', error => {
      reject(new Error((error as NodeJS.ErrnoException).code === 'EADDRINUSE'
        ? `Port ${port} is in use. Choose another port with --port.` : 'Could not start the local server.'));
    });
    for (const signal of ['SIGINT', 'SIGTERM'] as const) process.on(signal, () => { server.close(); });
  });
}

main().catch(error => { console.error(`Auto Visualization: ${(error as Error).message}`); process.exitCode = 1; });
