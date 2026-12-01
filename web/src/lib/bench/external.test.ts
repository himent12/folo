import { describe, expect, it } from 'vitest';
import { ApiError } from '../api/client';
import type { BenchEntry, BenchPlan, BenchPrediction } from '../api/types';
import { checkPredictions, estimateBytes, ExternalSendError, PART_BYTES, parsePredictions, partsOf, recordBytes, sendExternal, type ExternalSender, type PredictionContext } from './external';

const plan: BenchPlan = { conditions: [{ condition: 'haze', severities: [1, 3], weight: 1 }, { condition: 'jpeg', severities: [5], weight: 1 }] };
const ctx: PredictionContext = { imageIds: ['1', '2'], classes: 3, plan, catalog: ['haze', 'jpeg', 'low_light'], names: { haze: 'Haze', jpeg: 'JPEG compression', low_light: 'Low light' } };
const box = { class: 0, score: 0.9, x1: 1, y1: 2, x2: 30, y2: 40 };
const clean = [{ image: '1', boxes: [box] }, { image: '2', boxes: [] }];
const rec = (image: string, condition: string | null, severity: number | null, n: number): BenchPrediction => ({
  image,
  ...(condition ? { condition, severity } : {}),
  boxes: Array.from({ length: n }, () => ({ ...box })),
});

describe('parsePredictions & checkPredictions', () => {
  it('parses wrapped or bare arrays and rejects invalid shapes', () => {
    expect(parsePredictions('{"predictions":[{"image":"1","boxes":[]}]}')).toEqual({ records: [{ image: '1', boxes: [] }] });
    expect(parsePredictions('[]')).toEqual({ records: [] });
    expect(parsePredictions('{"boxes":[]}')).toEqual({ error: expect.stringMatching(/"predictions" array/) });
    expect(parsePredictions('{nope')).toEqual({ error: expect.stringMatching(/^The file is not JSON/) });
  });

  it('passes valid unchanged/conditioned/unscored/unlisted predictions', () => {
    const r = checkPredictions(clean, ctx);
    expect(r.ok && r.summary).toEqual({ images: 2, conditions: [], missing: ['haze', 'jpeg'], boxes: 1, scores: true });
    const withHaze = [...clean, ...['1', '2'].flatMap((image) => [1, 3].map((severity) => ({ image, condition: 'haze', severity, boxes: [] })))];
    const h = checkPredictions(withHaze, ctx);
    expect(h.ok && [h.summary.conditions, h.summary.missing]).toEqual([['haze'], ['jpeg']]);
    expect(checkPredictions([{ image: '1', boxes: [{ class: 1, x1: 0, y1: 0, x2: 5, y2: 5 }] }, { image: '2', boxes: [] }], ctx)).toMatchObject({ ok: true, summary: { scores: false } });
    expect(checkPredictions(clean, { ...ctx, imageIds: null })).toMatchObject({ ok: true, summary: { images: 2 } });
  });

  it('names the first record that breaks a rule, as the server does', () => {
    const err = (records: unknown[]) => {
      const r = checkPredictions(records, ctx);
      return r.ok ? null : r.error;
    };
    const cases: Array<[unknown[], RegExp | null]> = [
      [[], /no records/],
      [[...clean, { image: '9', boxes: [] }], /^Record 3: the benchmark has no image "9"/],
      [[{ image: '1', boxes: [{ ...box, class: 3 }] }], /^Record 1: box 1: "class" must be a class index from 0 to 2/],
      [[{ image: '1', boxes: [{ ...box, score: 2 }] }], /"score" must be between 0 and 1/],
      [[{ image: '1', boxes: [{ class: 0, x1: 'a' }] }], /must be numbers/],
      [[{ image: '1', boxes: [{ ...box, x2: 1e39 }] }], /must be numbers/],
      [[{ image: '1', boxes: [{ ...box, x1: box.x2 + 1 }] }], /^Record 1: box 1: "x2" or "y2" is less than "x1" or "y1".*not x, y, width, height/],
      [[{ image: '1', boxes: [{ ...box, y1: box.y2 + 1 }] }], /is less than/],
      [[{ image: '1', boxes: [{ ...box, x2: box.x1 }] }, clean[1]], null],
      [[{ image: '1' }], /"boxes" must be an array/],
      [[...clean, { image: '1', boxes: [] }], /^Record 3: image "1" is answered twice/],
      [[...clean, { image: '1', condition: 'rain', severity: 1, boxes: [] }], /unknown condition "rain"/],
      [[...clean, { image: '1', condition: 'low_light', severity: 1, boxes: [] }], /Low light is not in this benchmark's plan/],
      [[...clean, { image: '1', condition: 'haze', severity: 2, boxes: [] }], /Haze runs at severities 1, 3, not 2/],
      [[...clean, { image: '1', condition: 'haze', boxes: [] }], /needs a "severity"/],
      [[{ image: '1', severity: 2, boxes: [] }], /"severity" without a "condition"/],
      [[clean[0]], /Image "2" has no record without a condition/],
      [[...clean, { image: '1', condition: 'haze', severity: 1, boxes: [] }], /Haze is answered in part: image "1" at severity 3 is missing|image "2" at severity 1 is missing/],
    ];
    for (const [records, expected] of cases) {
      if (expected === null) expect(err(records)).toBeNull();
      else expect(err(records)).toMatch(expected);
    }
  });

  it('deduplicates identical repeats using server float/score semantics and enforces box/part limits', () => {
    const r = checkPredictions([...clean, { ...clean[0]!, boxes: [{ ...box }] }], ctx);
    expect(r.ok && r.summary).toEqual({ images: 2, conditions: [], missing: ['haze', 'jpeg'], boxes: 1, scores: true });
    expect(r.ok && r.predictions).toHaveLength(2);
    expect(checkPredictions([...clean, { image: '1', boxes: [{ ...box, x2: 31 }] }], ctx)).toMatchObject({ ok: false, error: expect.stringMatching(/^Record 3: image "1" is answered twice/) });

    const same = (b: Record<string, unknown>, c: PredictionContext = ctx) => checkPredictions([...clean, { image: '1', boxes: [b] }], c).ok;
    const { class: cls, score, ...corners } = box;
    expect([same({ ...corners, score, class: cls }), same({ ...box, note: 'mine' }), same({ ...box, x1: box.x1 + 1e-9 })]).toEqual([true, true, true]);
    expect(checkPredictions([{ image: '1', boxes: [{ ...box, score: 1 }] }, clean[1], { image: '1', boxes: [{ class: cls, ...corners }] }], ctx).ok).toBe(true);
    expect([same({ ...box, score: 0.5 }), same({ ...box, score: 0.5 }, { ...ctx, scored: false })]).toEqual([false, true]);
    expect(checkPredictions([{ image: '1', boxes: [{ ...box, x1: 0 }] }, clean[1], { image: '1', boxes: [{ ...box, x1: -0 }] }], ctx).ok).toBe(false);

    expect(checkPredictions([rec('1', null, null, 1001), clean[1]], ctx)).toMatchObject({ ok: false, error: expect.stringMatching(/^Record 1: 1,001 boxes/) });
    const seen = new Set<string>();
    expect(checkPredictions([clean[0]], ctx, { part: true, seen }).ok).toBe(true);
    expect(checkPredictions([clean[1], clean[0]], ctx, { part: true, seen: new Set(seen) })).toMatchObject({ ok: false, error: expect.stringMatching(/^Record 2: image "1" is answered twice/) });
    expect(checkPredictions([{ image: '1', condition: 'haze', severity: 1, boxes: [] }], ctx, { part: true, seen: new Set() }).ok).toBe(true);
  });
});

describe('a large file, sent in parts', () => {
  const all = [
    ...['2', '1'].map((i) => rec(i, 'jpeg', 5, 3)),
    ...['1', '2'].map((i) => rec(i, null, null, 3)),
    ...['1', '2'].flatMap((i) => [3, 1].map((s) => rec(i, 'haze', s, 3))),
  ];
  const body = { name: 'big', scored: true, predictions: all, plan };

  function fake(o: { failPart?: number; dropPart?: number[]; failFinish?: boolean; dropFinish?: boolean; hangPart?: number; failStop?: boolean; failRemove?: boolean } = {}) {
    const calls: string[] = [];
    const entry = (status: BenchEntry['status']) => ({ id: 'be_x', status }) as BenchEntry;
    let [n, held] = [0, 'running' as BenchEntry['status']];
    const net = () => new ApiError(0, 'network', 'Cannot reach the FOLO server.');
    const api: ExternalSender = {
      start: async (b) => {
        const ext = b.contestant as { open?: boolean; predictions?: unknown[] };
        calls.push(`start open=${ext.open ?? false} records=${ext.predictions?.length}`);
        return entry(b.contestant.kind === 'external' && ext.open ? 'running' : 'done');
      },
      send: async (_, ps) => {
        calls.push(`send ${ps.length}`);
        if (++n === o.hangPart) return new Promise<BenchEntry>(() => {});
        if (n === o.failPart) throw new ApiError(400, 'invalid_body', 'Record 1: the benchmark has no image "9".');
        if (o.dropPart?.includes(n)) throw net();
        return entry('running');
      },
      finish: async () => {
        calls.push('finish');
        if (o.failFinish) throw new ApiError(400, 'invalid_body', 'Image "2" has no record without a condition.');
        if (held !== 'running') throw new ApiError(409, 'bench_entry_not_open', `big is not an open external entry (it is ${held}).`);
        held = 'done';
        if (o.dropFinish) throw net();
        return entry('done');
      },
      get: async () => (calls.push('get'), entry(held)),
      stop: async () => {
        calls.push('stop');
        if (o.failStop) throw net();
        if (held !== 'running') throw new ApiError(409, 'bench_entry_not_active', 'big has ended.');
        return entry('stopped');
      },
      remove: async () => {
        calls.push('remove');
        if (o.failRemove) throw net();
      },
    };
    return { api, calls };
  }
  const send200 = (api: ExternalSender, onProg: (p: { sent: number }) => void = () => {}, signal?: AbortSignal) => sendExternal(api, body, onProg, signal, 200);

  it('groups by pass in plan order and splits parts cleanly under byte limits', () => {
    const parts = partsOf(all, plan, 10_000_000);
    expect(parts.map((p) => p.map((r) => `${r.condition ?? '-'}${r.severity ?? ''}:${r.image}`))).toEqual([
      ['-:1', '-:2'],
      ['haze1:1', 'haze1:2'],
      ['haze3:1', 'haze3:2'],
      ['jpeg5:2', 'jpeg5:1'],
    ]);
    expect(parts.flat()).toHaveLength(all.length);
    expect(new Set(parts.flat())).toEqual(new Set(all));

    const big = Array.from({ length: 50 }, (_, k) => rec(String(k + 1), null, null, 40));
    const limit = 32 + recordBytes(big[0]!) * 7 + 10;
    const split = partsOf(big, plan, limit);
    expect(split.map((p) => p.length)).toEqual([7, 7, 7, 7, 7, 7, 7, 1]);
    for (const p of split) expect(estimateBytes(p)).toBeLessThanOrEqual(limit);
    expect(partsOf([rec('1', null, null, 1000)], plan, 100).map((p) => p.length)).toEqual([1]);
    expect(partsOf([], plan)).toEqual([]);
    for (const r of all) expect(recordBytes(r)).toBeGreaterThan(JSON.stringify(r).length);

    const rp = partsOf(Array.from({ length: 300 }, (_, k) => rec(String(k), null, null, 300)), plan);
    expect(rp.length).toBeGreaterThan(1);
    for (const p of rp) expect(estimateBytes(p)).toBeLessThanOrEqual(PART_BYTES);
  });

  it('sends small in one request, large in parts, and handles retries, lost finish, abort, and cleanup errors', async () => {
    const small = fake();
    expect((await sendExternal(small.api, body)).status).toBe('done');
    expect(small.calls).toEqual([`start open=false records=${all.length}`]);

    const large = fake();
    const seen: number[] = [];
    expect((await send200(large.api, (p) => seen.push(p.sent))).status).toBe('done');
    expect([large.calls[0], large.calls.at(-1)]).toEqual(['start open=true records=0', 'finish']);
    expect(large.calls.filter((c) => c.startsWith('send')).length).toBeGreaterThanOrEqual(4);
    expect([seen[0], seen.at(-1)]).toEqual([0, all.length]);
    expect(seen).toEqual([...seen].sort((a, b) => a - b));

    const part = fake({ failPart: 2 });
    await expect(send200(part.api)).rejects.toMatchObject({ message: expect.stringMatching(/no image "9"/), left: null });
    expect(part.calls.slice(-2)).toEqual(['stop', 'remove']);
    expect(part.calls).not.toContain('finish');
    expect(part.calls.filter((c) => c.startsWith('send'))).toHaveLength(2);

    const fin = fake({ failFinish: true });
    await expect(send200(fin.api)).rejects.toThrow(/has no record/);
    expect(fin.calls.slice(-3)).toEqual(['finish', 'stop', 'remove']);

    const hang = fake({ hangPart: 2 });
    const ctl = new AbortController();
    await expect(send200(hang.api, (s) => s.sent > 0 && ctl.abort(), ctl.signal)).rejects.toMatchObject({ name: 'AbortError', left: null });
    expect(hang.calls.slice(-2)).toEqual(['stop', 'remove']);

    const e1 = (await send200(fake({ failPart: 1, failStop: true }).api).catch((e: unknown) => e)) as ExternalSendError;
    expect(e1).toBeInstanceOf(ExternalSendError);
    expect(e1.left).toMatch(/“big”.*stop and delete it/);
    expect(e1.cause).toMatchObject({ code: 'invalid_body' });
    const e2 = (await send200(fake({ failPart: 1, failRemove: true }).api).catch((e: unknown) => e)) as ExternalSendError;
    expect(e2.left).toMatch(/“big” \(stopped\).*: delete it/);

    const lost = fake({ dropFinish: true });
    expect((await send200(lost.api)).status).toBe('done');
    expect([lost.calls.includes('stop'), lost.calls.includes('remove')]).toEqual([false, false]);

    const once = fake({ dropPart: [2] });
    expect((await send200(once.api)).status).toBe('done');
    expect(once.calls.filter((c) => c.startsWith('send')).length).toBe(partsOf(all, plan, 200).length + 1);

    const twice = fake({ dropPart: [2, 3] });
    await expect(send200(twice.api)).rejects.toMatchObject({ cause: { code: 'network' }, left: null });
    expect(twice.calls.slice(-2)).toEqual(['stop', 'remove']);
  });

  it('preserves custom abort reasons before upload, during single-request upload, and during multipart upload', async () => {
    const reason = 'User stopped exporting';

    const pre = new AbortController();
    pre.abort(reason);
    const preFake = fake();
    await expect(sendExternal(preFake.api, body, () => {}, pre.signal)).rejects.toBe(reason);
    expect(preFake.calls).toEqual([]);

    const singleCtl = new AbortController();
    const singleFake = fake();
    const realStart = singleFake.api.start;
    singleFake.api.start = async (b) => {
      const entry = await realStart(b);
      singleCtl.abort(reason);
      return entry;
    };
    await expect(sendExternal(singleFake.api, body, () => {}, singleCtl.signal)).rejects.toMatchObject({ cause: reason, message: reason, left: null });
    expect(singleFake.calls.at(-1)).toBe('remove');

    const multiCtl = new AbortController();
    const multiFake = fake({ hangPart: 2 });
    await expect(send200(multiFake.api, (s) => s.sent > 0 && multiCtl.abort(reason), multiCtl.signal)).rejects.toMatchObject({ cause: reason, message: reason, left: null });
    expect(multiFake.calls.slice(-2)).toEqual(['stop', 'remove']);
  });
});
