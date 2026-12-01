import { describe, expect, it } from 'vitest';
import type { Bench, BenchCatalog, BenchEntry } from '$lib/api/types';
import { catalog } from '$lib/api/mock/benchCatalog';
import { makeEntryFixture } from './testHelpers';
import { axisWhyNot, calibrationNone, compareCaveats, contestantFacts, costFacts, coverageFacts, entryStatus, hintText, noModelHelp, progressFacts, selfLabelReading, shortFingerprint, sourceKind, unreviewedText } from './words';

const bench = { images: 360, classes: ['a', 'b', 'c', 'd'], plan: catalog().default_plan } as unknown as Pick<Bench, 'images' | 'classes' | 'plan'>;
const entry = (o: Partial<BenchEntry> = {}) => makeEntryFixture({ name: 'x', ...o });

describe('words', () => {
  it('summarizes coverageFacts, fingerprints, generated sources, contestants, and unscored externals', () => {
    const partial = { total: 50, partial: true, axes: [] };
    expect(coverageFacts(entry(), bench)).toEqual([]);
    expect(coverageFacts(entry({ images: 48, conditions: false, scored: false, score: partial }), bench)).toEqual(['48 of 360 images', 'unchanged only', 'no confidences']);
    expect(coverageFacts(entry({ score: partial }), bench, 4)).toEqual(['4 of 12 conditions']);
    expect(coverageFacts(entry({ score: partial }), bench)).toEqual(['some conditions left out']);
    expect(coverageFacts(entry({ missing_classes: ['c', 'd'] }), bench)).toEqual(['knows 2 of 4 classes']);

    expect(shortFingerprint('9c41aa00bb11e2a0')).toBe('9c41…e2a0');
    expect(sourceKind({ kind: 'dataset', dataset_id: 'd' })).toBe(sourceKind({ kind: 'dataset', dataset_id: 'd', split: 'val' }));
    expect(sourceKind({ kind: 'dataset', dataset_id: 'generated', split: null })).toBe('generated scenes');
    expect(noModelHelp({ classes: ['circle', 'square'], source: { kind: 'dataset', dataset_id: 'generated', split: null }, source_name: 'generated (64×640px, seed 0)' }).action).toEqual({
      label: 'Start a training run',
      path: '/runs/new',
    });

    expect(contestantFacts(entry({ name: 'Claude Code · Sonnet', contestant: { kind: 'agent', agent: 'claude', model: 'sonnet', effort: 'medium' } }))).toEqual({ facts: ['Agent', 'medium effort'] });
    expect(contestantFacts(entry({ name: 'my agent', contestant: { kind: 'agent', agent: 'codex', model: null, effort: 'low' } }))).toEqual({ facts: ['Agent', 'Codex', 'Default model', 'low effort'] });
    expect(contestantFacts(entry({ name: 'Antigravity (gemini-4-neon)', contestant: { kind: 'agent', agent: 'antigravity', model: 'gemini-4-neon', effort: 'low' } }))).toEqual({ facts: ['Agent', 'low effort'] });
    expect(contestantFacts(entry({ contestant: { kind: 'model', model_id: 'm', arch: 'folo-s', params: 9_100_000, imgsz: 640 } }))).toEqual({ arch: 'folo-s', facts: ['9.1M params'] });
    expect(contestantFacts(entry({ contestant: { kind: 'external' }, scored: false })).facts).toEqual(['External', 'scored without confidences']);

    const ext = entry({ contestant: { kind: 'external' }, scored: false, score: partial });
    const agent = entry({ contestant: { kind: 'agent', agent: 'claude', model: null, effort: 'low' }, scored: false, score: partial });
    expect([coverageFacts(ext, bench), coverageFacts(agent, bench)]).toEqual([['scored without confidences'], ['no confidences']]);
    expect(axisWhyNot('calibration', ext, bench)).toMatch(/scored without them/);
    expect(axisWhyNot('calibration', ext, bench)).not.toMatch(/came without/);
    expect(compareCaveats([ext], bench).map((c) => c.text).join(' ')).toContain('x was scored without confidences: its AP comes from one');
    expect(selfLabelReading({ threshold: null, precision: 0.93, recall: 0.61, mean_iou: null, labels_per_image: 4, labels: 200, curve: [] }, false, ext)).toMatch(/^It was scored without confidences, so it has one operating point/);
    expect([calibrationNone(ext), calibrationNone(agent), calibrationNone({ ...ext, scored: true })]).toEqual([
      'scored without confidences',
      'no confidences',
      'no detection on the unchanged images reached confidence 0.1',
    ]);
  });

  it('words running progress, costs, and open external receiving status', () => {
    const cat = catalog() as BenchCatalog;
    expect(progressFacts(entry({ status: 'running', progress: { done: 7196, total: 13320, condition: 'haze', severity: 3 } }), cat)).toEqual({ where: 'Haze, severity 3', pct: '54%' });
    expect(progressFacts(entry({ status: 'running', progress: { done: 10, total: 13320, condition: null, severity: null } }), cat).where).toBe('Unchanged images');
    expect(progressFacts(entry({ status: 'queued' }), cat)).toEqual({ where: 'Waiting for the GPU', pct: null });
    expect(costFacts(entry({ contestant: { kind: 'model', model_id: 'm', arch: 'folo-n', params: 1, imgsz: 640 }, speed: { device: 'gpu:0', ms_per_image: 2.35 } }))).toEqual({ value: '2.35 ms', sub: 'per image · gpu:0' });
    expect(costFacts(entry({ contestant: { kind: 'external' } }))).toBeNull();
    expect(costFacts(entry({ contestant: { kind: 'agent', agent: 'codex', model: null, effort: 'low' }, usage: { calls: 6, input_tokens: 100_000, cached_input_tokens: 0, output_tokens: 16_000, cost_usd: null } }))).toEqual({
      value: '116k tokens',
      sub: '6 calls',
    });

    const open = entry({ status: 'running', contestant: { kind: 'external' }, progress: { done: 1200, total: 6000, condition: null, severity: null } });
    expect(progressFacts(open)).toEqual({ where: 'Receiving predictions', pct: '1,200 of 6,000 records' });
    expect(entryStatus(open)).toEqual({ status: 'running', label: 'Receiving' });
    const model = { ...open, contestant: { kind: 'model' }, progress: { done: 1200, total: 6000, condition: 'haze', severity: 3 } } as unknown as BenchEntry;
    expect([progressFacts(model).where, entryStatus(model).label]).toEqual(['haze, severity 3', 'Running']);
  });

  it.each<[string | null, string | null]>([
    ['start the entry again: POST /api/bench/benchmarks/{id}/entries', 'Start the entry again.'],
    ['its finished generations are kept; start a new loop to run the rest: POST /api/bench/benchmarks/{id}/loops', 'Its finished generations are kept; start a new loop to run the rest.'],
    ['start it again (POST /api/bench/benchmarks/{id}/entries with contestant.open: true) and send its parts without long pauses', 'Start it again and send its parts without long pauses.'],
    ['GET /api/runs/{id}/logs says why', 'The log of its training run says why.'],
    [
      "set min_confidence: its entry's self-labeling chart shows what each confidence costs in precision and coverage",
      'Start a new loop with “Keep labels from confidence” set: its entry’s self-labeling chart shows what each confidence costs in precision and coverage.',
    ],
    [
      'a lower min_confidence keeps more of its detections (the self-labeling chart of its benchmark entry shows what each confidence costs in precision); a better teacher finds more',
      'A lower confidence (“Keep labels from confidence” in New loop) keeps more of its detections (the self-labeling chart of its benchmark entry shows what each confidence costs in precision); a better teacher finds more.',
    ],
    ['start the entry again; a smaller max_images costs less to try', 'Start the entry again; fewer images cost less to try.'],
    ['Sign in to Claude Code on the server’s machine (run `claude` and follow /login), then add the entry again.', 'Sign in to Claude Code on the server’s machine (run `claude` and follow /login), then add the entry again.'],
    ['start the entry again once the server runs', 'Start the entry again once the server runs.'],
    [null, null],
    ['POST /api/bench/benchmarks/{id}/entries', null],
  ])('hintText(%j)', (input, expected) => {
    expect(hintText(input)).toBe(expected);
  });

  it.each<[number, number, RegExp]>([
    [12, 12, /^None of its 12 labeled images has been reviewed: their boxes become/],
    [1, 1, /^Its labeled image has not been reviewed: its boxes become/],
    [1, 8, /^1 of its 8 labeled images has not been reviewed: its boxes become/],
    [3, 8, /^3 of its 8 labeled images have not been reviewed: their boxes become/],
  ])('unreviewedText(%d, %d)', (u, n, pat) => {
    expect(unreviewedText(u, n)).toMatch(pat);
  });
});
