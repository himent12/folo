import { describe, expect, it } from 'vitest';
import type { LabelAgent, LabelImage, LabelJob, LabelRun } from '$lib/api/types';
import { classChangeError, classesError } from '$lib/label';
import { askOutcome, imageState, jobStatus, leaveDescription, modelLabel, runAgent, tokens, usageFacts } from './words';

const job = (status: LabelJob['status'], outcome: LabelRun['outcome'] = null) =>
  ({ status, run: outcome ? { outcome } : null, counts: { images: 3, pending: 2, labeled: 1, failed: 0, boxes: 4 } }) as LabelJob;
const claude = { id: 'claude', models: [{ id: 'sonnet', label: 'Sonnet' }] } as LabelAgent;

describe('label words & class rules', () => {
  it('formats usage facts and compact token counts', () => {
    expect(usageFacts({ calls: 4, input_tokens: 18_400, cached_input_tokens: 3_252, output_tokens: 5_100, cost_usd: 0.021 })).toEqual([
      '4 calls', '18.4k tokens in (3.3k cached)', '5.1k out', '$0.02',
    ]);
    expect(usageFacts({ calls: 1, input_tokens: 10_430, cached_input_tokens: 0, output_tokens: 312, cost_usd: null })).toEqual(['1 call', '10.4k tokens in', '312 out']);
    expect(usageFacts({ calls: 0, input_tokens: 0, cached_input_tokens: 0, output_tokens: 0, cost_usd: null })).toEqual([]);
    expect([940, 1000, 3252, 99_949, 126_400, 1_420_000].map(tokens)).toEqual(['940', '1.0k', '3.3k', '99.9k', '126k', '1.4M']);
  });

  it('derives jobStatus from job state, outcome, and remaining unlabeled images', () => {
    expect(jobStatus(job('running'))).toEqual({ status: 'running', label: 'Labeling' });
    expect(jobStatus(job('stopping'))).toEqual({ status: 'stopping', label: 'Stopping' });
    expect(jobStatus(job('idle', 'failed'))).toEqual({ status: 'failed', label: 'Last run failed' });
    expect(jobStatus({ ...job('idle', 'failed'), counts: { images: 3, pending: 0, labeled: 3, failed: 0, boxes: 9 } }).label).toBe('Idle');
    expect([jobStatus(job('idle', 'completed')).label, jobStatus(job('idle')).label]).toEqual(['Idle', 'Idle']);
  });

  it('formats modelLabel, runAgent, imageState, and leaveDescription', () => {
    const agy = { id: 'antigravity', models: [{ id: 'gemini-4-neon', label: 'Gemini 4 Neon' }] } as LabelAgent;
    expect([modelLabel('sonnet', claude), modelLabel('claude-sonnet-5', claude), modelLabel(null, claude)]).toEqual(['Sonnet', 'claude-sonnet-5', 'Default model']);
    expect(runAgent({ agent: 'codex', model: null } as LabelRun, [claude])).toEqual(['Codex', 'Default model']);
    expect(runAgent({ agent: 'antigravity', model: 'gemini-4-neon' } as LabelRun, [claude, agy])).toEqual(['Antigravity', 'Gemini 4 Neon']);

    const img = (status: LabelImage['status'], boxes = 0, source: LabelImage['source'] = 'agent') =>
      ({ status, boxes: Array.from({ length: boxes }), source }) as LabelImage;
    expect(imageState(img('labeled', 3))).toBe('3 boxes, drawn by the agent');
    expect(imageState(img('labeled', 0, 'manual'))).toBe('No objects, edited by hand');
    expect(imageState(img('failed'))).toBe('The agent could not label it');
    expect(imageState({ ...img('failed'), error: 'the reply left this image out' })).toBe('The agent could not label it: the reply left this image out');
    expect(imageState({ ...img('labeled', 2), reviewed: true, error: 'the reply has no JSON object' })).toBe(
      '2 boxes, drawn by the agent, reviewed. Last ask failed: the reply has no JSON object',
    );

    expect(leaveDescription('a.jpg', false, false)).toBe('a.jpg has boxes you have not saved.');
    expect(leaveDescription('a.jpg', true, false)).toContain('The agent is labeling this image right now');
    expect(leaveDescription('a.jpg', true, true)).toContain('The agent is labeling this image right now');
    expect(leaveDescription('a.jpg', false, true)).toContain('saved from another tab or window');
    expect(leaveDescription(undefined, false, false)).toBe('This image has boxes you have not saved.');
  });

  it('formats askOutcome across failed, stopped, labeling, and completed states', () => {
    const run = (outcome: LabelRun['outcome'], error: string | null = null, hint: string | null = null) => ({ agent: 'claude', outcome, error, hint }) as LabelRun;
    const img = (status: LabelImage['status'], boxes = 0, error: string | null = null) => ({ status, boxes: Array.from({ length: boxes }), source: 'agent', error }) as LabelImage;

    expect(askOutcome(run('failed', '`claude` printed no result', 'Run `claude -p hi`.'), img('pending'))).toEqual({
      tone: 'error', title: 'Claude Code could not label it again', detail: '`claude` printed no result. Run `claude -p hi`.',
    });
    expect(askOutcome(run('completed'), img('failed', 0, 'the reply left this image out'))).toMatchObject({ tone: 'error', detail: 'The reply left this image out.' });
    expect(askOutcome(run('completed'), img('labeled', 2))).toEqual({ tone: 'success', title: 'New boxes', detail: '2 boxes, drawn by the agent' });
    expect(askOutcome(run('completed'), img('labeled', 2, 'the reply has no JSON object'))).toEqual({
      tone: 'error', title: 'Claude Code could not label it again', detail: 'The reply has no JSON object. It keeps the boxes it had.',
    });
    expect(askOutcome(run('stopped'), img('labeled', 2))?.tone).toBe('info');
    expect(askOutcome(run('completed'), img('labeling'))).toBeNull();
  });

  it('validates class lists and edit-time removal restrictions', () => {
    expect(classesError(['car', 'person'])).toBeNull();
    expect(classesError([])).toMatch(/at least one/);
    expect(classesError(['car', 'Car'])).toMatch(/twice/);
    expect(classesError(['a:b'])).toMatch(/colon/);
    expect(classesError(Array.from({ length: 81 }, (_, i) => `c${i}`))).toMatch(/80/);
    expect(classChangeError(['a', 'b'], ['a'], true)).toMatch(/not removed/);
    expect(classChangeError(['a', 'b'], ['x', 'b', 'c'], true)).toBeNull();
    expect(classChangeError(['a', 'b'], ['a'], false)).toBeNull();
  });
});
