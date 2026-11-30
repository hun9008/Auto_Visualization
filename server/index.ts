import { createApp } from './app.js';
import { loadEnvironment } from './config.js';

loadEnvironment();
const port = Number(process.env.PORT || 3001);
if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('PORT must be an integer between 1 and 65535.');
const server = createApp().listen(port, '127.0.0.1', () => {
  console.log(`Auto Visualization API · http://127.0.0.1:${port}`);
});
server.on('error', error => {
  console.error((error as NodeJS.ErrnoException).code === 'EADDRINUSE'
    ? `Port ${port} is in use. Stop the existing server or change PORT.` : 'Could not start the local server.');
  process.exitCode = 1;
});
for (const signal of ['SIGINT', 'SIGTERM'] as const) process.on(signal, () => { server.close(); });
