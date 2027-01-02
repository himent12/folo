// Pure unit tests for label route logic: AgentChoice, Instructions, boxEdit geometry/History, words, filter copy, and upload skip reasons.
import { describe, expect, it } from 'vitest';
import { mockAgents } from '$lib/api/mock/label';
import type { Box, LabelAgent, LabelImage, LabelJob, LabelRun } from '$lib/api/types';
import { classChangeError, classesError } from '$lib/label';
import { prefs } from '$lib/prefs';
import { AgentChoice, Instructions } from './agentChoice';
import {
  adaptBoxesToImage, CLICK_SLOP, clampBox, dragTo, duplicateBox, fit, grab, handleAt, History,
  HISTORY_MAX, isClick, MIN_SIDE, newBox, nudge, previousLabeledImage, sameBoxes, settle, stretch, tidy, toImage, toScreen, tooSmall, type Drag,
} from './EditCanvas';
import { emptyFilterDescription, whyNothingAdded } from './ImagesArea';
import { deferred, makeLabelImage, tick } from './testHelpers';
import { askOutcome, imageState, jobStatus, leaveDescription, modelLabel, runAgent, tokens, usageFacts } from './words';

const box = (x1: number, y1: number, x2: number, y2: number, cls = 0): Box => ({ class: cls, x1, y1, x2, y2 });
const W = 640, H = 480;

describe('AgentChoice & Instructions', () => {
  it('defaults per agent, isolates effort/fast tier per agent/model, and serializes/reconciles Instructions saves', async () => {
    prefs.labelAgent = null;
    const c = new AgentChoice(() => mockAgents(true));
    expect(c.request()).toEqual({ agent: 'claude', model: 'haiku', effort: 'low' });
    c.effort = 'high'; c.pick('codex'); c.fast = true;
    expect([prefs.labelAgent, c.request()]).toEqual(['codex', { agent: 'codex', model: null, effort: 'low', fast: true }]);
    c.pick('antigravity'); c.model = 'gemini-4-neon';
    expect([c.fastOffered, c.request()]).toEqual([false, { agent: 'antigravity', model: 'gemini-4-neon', effort: 'low' }]);
    c.pick('claude'); expect([c.effort, c.fast, new AgentChoice(() => []).request()]).toEqual(['high', false, null]);

    const setup = (status: LabelJob['status'] = 'idle') => {
      const job = { id: 'lb_1', status, instructions: 'old' } as LabelJob;
      const sent: { text: string; previous: string; answer: ReturnType<typeof deferred<void>> }[] = [];
      const ins = new Instructions(() => job, (_id, text, previous) => { const answer = deferred(); sent.push({ text, previous, answer }); return answer.promise; });
      ins.sync('old'); return { ins, sent };
    };
    const { ins, sent } = setup();
    ins.text = 'A'; const p1 = ins.save(); await tick();
    ins.text = 'AB'; const p2 = ins.save(); ins.text = 'ABC'; const p3 = ins.save(); await tick();
    expect(sent.map((s) => s.text)).toEqual(['A']);
    sent[0]!.answer.resolve(); await tick(); sent[1]!.answer.resolve();
    expect([await Promise.all([p1, p2, p3]), sent.map((s) => [s.text, s.previous])]).toEqual([[true, true, true], [['A', 'old'], ['ABC', 'A']]]);

    const remote = setup(); remote.ins.text = 'draft'; remote.ins.sync('other');
    expect([remote.ins.other, await remote.ins.save()]).toEqual(['other', false]);
    remote.ins.resolve(true); void remote.ins.save(); await tick();
    expect(remote.sent[0]).toMatchObject({ text: 'draft', previous: 'other' });
    remote.ins.sync('fresh', 'job2'); remote.sent[0]!.answer.resolve(); expect(remote.ins.text).toBe('fresh');

    const err = setup(); err.ins.text = 'x'.repeat(5000);
    expect([await err.ins.save(), err.ins.error]).toEqual([false, expect.stringMatching(/^At most 4,000/)]);
    err.ins.text = 'A'; const fail = err.ins.save(); await tick(); err.sent[0]!.answer.reject(new Error('gone'));
    expect([await fail, err.ins.error]).toEqual([false, 'Not saved: gone']);
    const active = setup('running'); active.ins.text = 'mine'; expect([await active.ins.save(), active.sent.length]).toEqual([true, 0]);
  });
});

describe('boxEdit geometry, History, words, and class/filter helpers', () => {
  it('handles grab tie-breaking, coordinate transforms, drag/settle/clamp/nudge/stretch, History, and sequence helpers', () => {
    const orig = box(100, 100, 180, 180), copy = duplicateBox(orig, 400, 300), inner = box(135, 135, 155, 155);
    expect([grab([orig, copy], 1, 122, 148, 8), grab([orig, copy], 1, 122, 148, 16), grab([orig, copy, inner], 1, 148, 148, 8)])
      .toEqual([{ kind: 'move', index: 1 }, { kind: 'resize', index: 1, handle: 'w' }, { kind: 'move', index: 2 }]);
    const tall = box(100, 8.35, 180, 300), moved = duplicateBox(tall, 400, 300);
    expect(grab([tidy(tall), tidy(moved)], 1, 148, 150, 8)).toEqual({ kind: 'move', index: 1 });

    const p = fit(640, 480, 800, 800), start = box(100, 100, 200, 160, 2), mv: Drag = { grip: { kind: 'move', index: 0 }, from: [150, 130], start, cls: 0 };
    expect([p, toScreen(p, 320, 240), toImage(p, 400, 400), fit(0, 480, 320, 240), toImage({ s: 0, ox: 10, oy: 20 }, 100, 100)]).toEqual([{ s: 1.25, ox: 0, oy: 100 }, [400, 400], [320, 240], { s: 0, ox: 0, oy: 0 }, [0, 0]]);
    expect([
      dragTo(mv, 170, 120, W, H), dragTo(mv, -500, 130, W, H),
      dragTo({ grip: { kind: 'resize', index: 0, handle: 'se' }, from: handleAt(start, 'se'), start, cls: 0 }, 260, 200, W, H),
      dragTo({ grip: { kind: 'draw' }, from: [600, 400], start: null, cls: 3 }, 700, 300, W, H),
    ]).toEqual([box(120, 90, 220, 150, 2), box(0, 100, 100, 160, 2), box(100, 100, 260, 200, 2), box(600, 300, 640, 400, 3)]);

    const single = [box(10, 10, 50, 50)], draw: Drag = { grip: { kind: 'draw' }, from: [100, 100], start: null, cls: 1 };
    expect([
      settle(single, draw, box(100, 100, 140, 130, 1)), settle(single, draw, box(100, 100, 101, 130, 1)),
      isClick([10, 10], [10 + CLICK_SLOP - 1, 10]), isClick([10, 10], [10, 10 + CLICK_SLOP]),
      clampBox(box(700, -5, 600, 20), W, H), tooSmall(box(0, 0, 1.9, 10)), sameBoxes(single, [box(10, 10, 50, 50)]),
      tidy(box(1.04, 2.06, 3.15, 4.449)), newBox(W, H, 2), nudge(box(0, 0, 50, 50), -5, 10, W, H), stretch(box(100, 100, 200, 150), -1000, 1000, W, H),
    ]).toEqual([
      { boxes: [...single, box(100, 100, 140, 130, 1)], selected: 1 }, { boxes: single, selected: null }, true, false,
      box(600, 0, 640, 20), true, true, box(1, 2.1, 3.2, 4.4), box(260, 180, 380, 300, 2), box(0, 10, 50, 60), box(100, 100, 100 + MIN_SIDE, H),
    ]);

    const h = new History<number>();
    h.record(0, 'm1'); h.record(1, 'm1'); h.record(2, 'm2');
    expect([[...h.past], h.undo(3), h.redo(2)]).toEqual([[0, 2], 2, 3]);
    const cap = new History<number>(); for (let i = 0; i < HISTORY_MAX + 5; i++) cap.record(i);
    expect([cap.past.length, cap.past[0]]).toEqual([HISTORY_MAX, 5]);
    expect(adaptBoxesToImage([{ class: 0, x1: 100, y1: 50, x2: 200, y2: 150 }, { class: 9, x1: 10, y1: 10, x2: 50, y2: 50 }], 400, 200, 800, 400, 3))
      .toEqual([{ class: 0, x1: 200, y1: 100, x2: 400, y2: 300 }]);
    const all = [makeLabelImage({ id: '1', status: 'labeled', source: 'manual', boxes: [box(10, 10, 50, 50)] }), makeLabelImage({ id: '2', status: 'pending', boxes: [] })];
    expect([previousLabeledImage(all, [all[1]!], '2')?.id, previousLabeledImage(all, all, '1')]).toEqual(['1', null]);
  });

  it('formats usage, tokens, jobStatus, imageState, leaveDescription, askOutcome, classes, filters, and skips', () => {
    const job = (status: LabelJob['status'], outcome: LabelRun['outcome'] = null) => ({ status, run: outcome ? { outcome } : null, counts: { images: 3, pending: 2, labeled: 1, failed: 0, boxes: 4 } }) as LabelJob;
    const claude = { id: 'claude', models: [{ id: 'sonnet', label: 'Sonnet' }] } as LabelAgent;
    const img = (status: LabelImage['status'], boxes = 0, source: LabelImage['source'] = 'agent', error: string | null = null) => ({ status, boxes: Array.from({ length: boxes }), source, error }) as LabelImage;
    const run = (outcome: LabelRun['outcome'], error: string | null = null, hint: string | null = null) => ({ agent: 'claude', outcome, error, hint }) as LabelRun;

    expect([
      usageFacts({ calls: 4, input_tokens: 18_400, cached_input_tokens: 3_252, output_tokens: 5_100, cost_usd: 0.021 }),
      usageFacts({ calls: 0, input_tokens: 0, cached_input_tokens: 0, output_tokens: 0, cost_usd: null }),
      [940, 3252, 126_400, 1_420_000].map(tokens),
      jobStatus(job('running')), jobStatus(job('idle', 'failed')), jobStatus(job('idle')),
      modelLabel('sonnet', claude), modelLabel(null, claude), runAgent({ agent: 'codex', model: null } as LabelRun, [claude]),
    ]).toEqual([
      ['4 calls', '18.4k tokens in (3.3k cached)', '5.1k out', '$0.02'], [], ['940', '3.3k', '126k', '1.4M'],
      { status: 'running', label: 'Labeling' }, { status: 'failed', label: 'Last run failed' }, { status: 'queued', label: 'Idle' },
      'Sonnet', 'Default model', ['Codex', 'Default model'],
    ]);
    expect([
      imageState(img('labeled', 3)), imageState(img('labeled', 0, 'manual')), imageState(img('labeled', 2, 'model')),
      imageState({ ...img('labeled', 2, 'agent', 'no JSON'), reviewed: true }),
      leaveDescription('a.jpg', true, false).includes('labeling this image right now'), leaveDescription('a.jpg', false, true).includes('another tab'),
      askOutcome(run('failed', 'no result', 'Run claude.'), img('pending'))?.tone, askOutcome(run('completed'), img('labeled', 2))?.title,
      classesError(['car', 'Car']), classChangeError(['a', 'b'], ['a'], true), classChangeError(['a', 'b'], ['B', 'a'], true),
      emptyFilterDescription('review', { pending: 1, labeling: 1, review: 0, reviewed: 2, failed: 0 }),
      whyNothingAdded([1, 2, 3].map((i) => ({ file: `${i}.png`, reason: i < 3 ? 'the job already has this file' : 'not a readable image' }))),
    ]).toEqual([
      '3 boxes, drawn by the agent', 'No objects, edited by hand', '2 boxes, proposed by model',
      '2 boxes, drawn by the agent, reviewed. Last ask failed: no JSON', true, true, 'error', 'New boxes',
      expect.stringMatching(/twice/), expect.stringMatching(/not removed/), expect.stringMatching(/reordered/),
      'No images ready to review. The agent is still labeling images.',
      '2 files: the job already has them; 1 file: not a readable image.',
    ]);
  });
});
