import { afterEach, describe, expect, it, vi } from 'vitest';
import { attachmentName, f16FileName, HttpApi, onnxFileName } from './client';
import { jsonRes, stubFetchCalls, teardownApi } from './testHelpers.testing';

afterEach(teardownApi);

describe('HttpApi.predict', () => {
  const stub = () => stubFetchCalls(() => jsonRes({ model_id: 'm', image: { width: 1, height: 1 }, boxes: [], timing: {}, device: 'cpu' }));

  it('sends conf, iou and max_det for dataset images (JSON)', async () => {
    const calls = stub();
    await new HttpApi('').predict({ kind: 'dataset', dataset_id: 'ds', image_id: 'img_1' }, { model_id: 'm', conf: 0.01, iou: 1, max_det: 1000 });
    expect([calls[0]!.url, JSON.parse(String(calls[0]!.init.body))]).toEqual(['/api/predict', { model_id: 'm', dataset_id: 'ds', image_id: 'img_1', conf: 0.01, iou: 1, max_det: 1000 }]);
  });

  it('sends conf, iou and max_det for uploads (multipart)', async () => {
    const calls = stub();
    await new HttpApi('').predict({ kind: 'file', file: new Blob(['x'], { type: 'image/png' }) }, { model_id: 'm', conf: 0.01, iou: 1, max_det: 1000 });
    const fd = calls[0]!.init.body as FormData;
    expect([fd.get('model_id'), fd.get('conf'), fd.get('iou'), fd.get('max_det')]).toEqual(['m', '0.01', '1', '1000']);
  });
});

describe('HttpApi: a list answer of the wrong shape is an error', () => {
  const answer = (body: string) => vi.stubGlobal('fetch', async () => new Response(body, { status: 200, headers: { 'content-type': 'application/json' } }));

  for (const [what, body] of [['the key missing', '{}'], ['null', '{"runs":null}'], ['an object', '{"runs":{"a":1}}'], ['a string', '{"runs":"run_1"}'], ['no body', ''], ['a bare array', '[]']] as const) {
    it(`runs: ${what}`, async () => {
      answer(body);
      await expect(new HttpApi('').runs()).rejects.toMatchObject({ code: 'bad_response', request: 'GET /api/runs' });
    });
  }

  it('a list of the right shape comes through', async () => {
    answer('{"benchmarks":[{"id":"b1"}]}');
    expect(await new HttpApi('').benches()).toEqual([{ id: 'b1' }]);
    answer('{"jobs":[]}');
    expect(await new HttpApi('').labelJobs()).toEqual([]);
  });

  const api = new HttpApi('');
  const reads = {
    offers: () => api.cloudOffers('cx_1'),
    'dataset images': () => api.datasetImages('ds_1', {}),
    'bench images': () => api.benchImages('b_1'),
    'entry images': () => api.benchEntryImages('b_1', 'e_1'),
    'label images': () => api.labelImages('lj_1'),
  };
  const bad: Record<keyof typeof reads, string[]> = {
    offers: ['{"offers":null,"fetched":"t"}', '{"fetched":"t"}', '[]', ''],
    'dataset images': ['{"total":12}', '{"total":12,"images":null}', '{"images":[]}', '{"total":"12","images":[]}', ''],
    'bench images': ['{"total":12}', '{"images":{}}', ''],
    'entry images': ['{"total":12}', '{"images":[],"total":null}', ''],
    'label images': ['{"images":[{"id":"i"}]}', '{"images":[],"total":"1000"}', '{"total":3}', '{"total":3,"images":{}}', ''],
  };
  for (const [what, bodies] of Object.entries(bad) as [keyof typeof reads, string[]][]) {
    for (const body of bodies) {
      it(`${what}: ${body || 'no body'}`, async () => {
        answer(body);
        await expect(reads[what]()).rejects.toMatchObject({ code: 'bad_response' });
      });
    }
  }

  it('pages and offers of the right shape come through whole', async () => {
    answer('{"offers":[],"fetched":"t"}');
    expect(await reads.offers()).toEqual({ offers: [], fetched: 't' });
    answer('{"total":3,"images":[{"id":"i"}]}');
    expect(await reads['dataset images']()).toEqual({ total: 3, images: [{ id: 'i' }] });
    answer('{"total":0,"images":[]}');
    expect(await reads['entry images']()).toEqual({ total: 0, images: [] });
    answer('{"total":1001,"images":[{"id":"i"}]}');
    expect(await reads['label images']()).toEqual({ total: 1001, images: [{ id: 'i' }] });
  });
});

describe('HttpApi: queue and ONNX (docs/API.md, #129)', () => {
  it('moves a run with one POST body', async () => {
    const calls = stubFetchCalls(() => jsonRes({ id: 'run_1', queue_position: 1 }));
    const r = await new HttpApi('').moveRun('run_1', { action: 'start' });
    expect([r.queue_position, calls[0]!.url, calls[0]!.init.method, JSON.parse(String(calls[0]!.init.body))]).toEqual([1, '/api/runs/run_1/queue', 'POST', { action: 'start' }]);
  });

  it('says a run that already started as run_not_queued (409)', async () => {
    stubFetchCalls(() => jsonRes({ error: { code: 'run_not_queued', message: 'run is running', hint: null } }, 409));
    await expect(new HttpApi('').moveRun('run_1', { action: 'up' })).rejects.toMatchObject({ status: 409, code: 'run_not_queued' });
  });

  it('downloads ONNX with the switches that are on as the query, under the server file name', async () => {
    const calls = stubFetchCalls(() => new Response(new Uint8Array(4), { status: 200, headers: { 'content-disposition': 'attachment; filename="fasteners-n-best-f16.onnx"' } }));
    const f = await new HttpApi('http://h').onnxFile('m_1', { decode: true, dynamic: false, half: true });
    expect([calls[0]!.url, f.name, f.size]).toEqual(['http://h/api/models/m_1/weights?format=onnx&decode=true&half=true', 'fasteners-n-best-f16.onnx', 4]);
  });

  it('downloads the f16 file under the server file name', async () => {
    const calls = stubFetchCalls(() => new Response(new Uint8Array(6), { status: 200, headers: { 'content-disposition': 'attachment; filename="fasteners-n-best-f16.folo"' } }));
    const f = await new HttpApi('http://h').f16File('m_1');
    expect([calls[0]!.url, f.name, f.size]).toEqual(['http://h/api/models/m_1/weights?format=f16', 'fasteners-n-best-f16.folo', 6]);
  });

  it('names files by the server rule', () => {
    expect(f16FileName('fasteners n/best')).toBe('fasteners_n_best-f16.folo');
    expect(onnxFileName('fasteners n/best', false)).toBe('fasteners_n_best.onnx');
    expect(onnxFileName('shapes-s-best', true)).toBe('shapes-s-best-f16.onnx');
    expect(onnxFileName('shapes-s-best', false, true)).toBe('shapes-s-best-decoded.onnx');
    expect(onnxFileName('shapes-s-best', true, true)).toBe('shapes-s-best-decoded-f16.onnx');
    expect([attachmentName('attachment; filename="a.onnx"'), attachmentName(null)]).toEqual(['a.onnx', null]);
  });
});

describe('HttpApi: cloud compute (docs/API.md, Cloud compute)', () => {
  it('unwraps the lists and asks the provider again only on refresh', async () => {
    const calls = stubFetchCalls((url) =>
      url.endsWith('/providers') ? jsonRes({ providers: [{ id: 'runpod' }] }) : url.includes('/offers') ? jsonRes({ offers: [], fetched: 't' }) : jsonRes({ connections: [], instances: [] }),
    );
    const api = new HttpApi('');
    expect([await api.cloudProviders(), await api.cloudConnections(), await api.cloudInstances()]).toEqual([[{ id: 'runpod' }], [], []]);
    await api.cloudOffers('cc 1');
    await api.cloudOffers('cc 1', undefined, true);
    expect(calls.map((c) => c.url)).toEqual(['/api/cloud/providers', '/api/cloud/connections', '/api/cloud/instances', '/api/cloud/connections/cc%201/offers', '/api/cloud/connections/cc%201/offers?refresh=true']);
  });

  it('connects with one POST, checks, disconnects and terminates on their own paths', async () => {
    const calls = stubFetchCalls((url) => (url.endsWith('/connections/cc_1') ? new Response(null, { status: 204 }) : jsonRes({ id: 'x' })));
    const api = new HttpApi('');
    await api.connectCloud({ provider: 'runpod', name: '', values: { api_key: 'rpa_x' } });
    await api.checkCloudConnection('cc_1');
    await api.disconnectCloud('cc_1');
    await api.terminateCloudInstance('ci_1');
    expect(calls.map((c) => `${c.init.method} ${c.url}`)).toEqual(['POST /api/cloud/connections', 'POST /api/cloud/connections/cc_1/check', 'DELETE /api/cloud/connections/cc_1', 'DELETE /api/cloud/instances/ci_1']);
    expect(JSON.parse(String(calls[0]!.init.body))).toEqual({ provider: 'runpod', name: '', values: { api_key: 'rpa_x' } });
  });

  it('passes a rejected credential on as its code, with the server message', async () => {
    stubFetchCalls(() => jsonRes({ error: { code: 'cloud_auth_failed', message: 'RunPod rejected the API key', hint: null } }, 422));
    await expect(new HttpApi('').connectCloud({ provider: 'runpod', values: { api_key: 'bad' } })).rejects.toMatchObject({ status: 422, code: 'cloud_auth_failed', message: 'RunPod rejected the API key' });
  });
});
