import { afterEach, expect, it, vi } from 'vitest';
import { api } from './api';
afterEach(() => vi.unstubAllGlobals());
it('omits an empty optional ref from a web import request', async () => {
  const fetcher = vi.fn().mockResolvedValue(new Response(JSON.stringify({ project: {}, url: '/v/test' })));
  vi.stubGlobal('fetch', fetcher);
  await api.create({ repoUrl: 'https://github.com/example/models', modelPath: 'net.py', ref: ' ' });
  const body = JSON.parse(fetcher.mock.calls[0][1].body);
  expect(body).toEqual({ repoUrl: 'https://github.com/example/models', modelPath: 'net.py' });
});
