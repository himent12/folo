import { afterEach, describe, expect, it } from 'vitest';
import { HttpApi } from './client';
import { jsonRes, stubFetchCalls, teardownApi } from './testHelpers.testing';

afterEach(teardownApi);

describe('ArchHydrator model fallback', () => {
  const baseModel = { id: 'm_1', name: 'demo', arch: 'folo-n', run_id: 'r_1' };

  it('still probes /api/runs/{run_id}/cli and hydrates folo2-n on the same list read when /api/models/{id} returns 503', async () => {
    const calls = stubFetchCalls((url) => {
      if (url === '/api/models') return jsonRes({ models: [baseModel] });
      if (url === '/api/models/m_1') return jsonRes({ error: { code: 'http_503', message: 'busy' } }, 503);
      if (url === '/api/runs/r_1/cli') return jsonRes({ argv: ['folo', 'train', '--model', 'folo2-n'] });
      throw new Error(`unexpected url: ${url}`);
    });

    const api = new HttpApi('');
    const list = await api.models();

    expect(list[0]!.arch).toBe('folo2-n');
    expect(calls.map((c) => c.url)).toEqual(['/api/models', '/api/models/m_1', '/api/runs/r_1/cli']);
  });

  it('does not mark a model permanently hydrated when /api/models/{id} failed with 503 even if the CLI probe succeeded without folo2-*', async () => {
    let modelAttempt = 0;
    const calls = stubFetchCalls((url) => {
      if (url === '/api/models') return jsonRes({ models: [baseModel] });
      if (url === '/api/models/m_1') {
        modelAttempt++;
        if (modelAttempt === 1) return jsonRes({ error: { code: 'http_503', message: 'busy' } }, 503);
        return Response.json(baseModel, { status: 200, headers: { 'x-folo-arch': 'folo2-n' } });
      }
      if (url === '/api/runs/r_1/cli') return jsonRes({ argv: ['folo', 'train', '--model', 'folo-n'] });
      throw new Error(`unexpected url: ${url}`);
    });

    const api = new HttpApi('');
    const first = await api.models();
    expect(first[0]!.arch).toBe('folo-n');

    const second = await api.models();
    expect(second[0]!.arch).toBe('folo2-n');
    expect(calls.map((c) => c.url)).toEqual(['/api/models', '/api/models/m_1', '/api/runs/r_1/cli', '/api/models', '/api/models/m_1']);
  });
});
