// Pure unit tests for label route logic: AgentChoice, Instructions, boxEdit geometry/History/sequence helpers, words, filter copy, and upload skip reasons.
import { describe, expect, it } from 'vitest';
import { mockAgents } from '$lib/api/mock/label';
import type { Box, LabelAgent, LabelImage, LabelJob, LabelRun } from '$lib/api/types';
import { classChangeError, classesError } from '$lib/label';
import { prefs } from '$lib/prefs';
import { AgentChoice, Instructions } from './agentChoice';
import {
  adaptBoxesToImage, CLICK_SLOP, clampBox, dragTo, duplicateBox, fit, grab, handleAt, History,
  HISTORY_MAX, isClick, MIN_SIDE, newBox, nudge, previousLabeledImage, sameBoxes,
  settle, stretch, tidy, toImage, toScreen, tooSmall, type Drag,
} from './EditCanvas';
import { emptyFilterDescription } from './ImagesArea';
import { deferred, makeLabelImage, tick } from './testHelpers';
import { whyNothingAdded } from './UploadStatus';
import { askOutcome, imageState, jobStatus, leaveDescription, modelLabel, runAgent, tokens, usageFacts } from './words';

const box = (x1: number, y1: number, x2: number, y2: number, cls = 0): Box => ({ class: cls, x1, y1, x2, y2 });
const W = 640, H = 480;

describe('AgentChoice & Instructions', () => {
  it('defaults per agent, remembers picks, isolates effort/fast tier per agent/model, and falls back when missing', () => {
    prefs.labelAgent = null;
    const c = new AgentChoice(() => mockAgents(true));
    expect(c.request()).toEqual({ agent: 'claude', model: 'haiku', effort: 'low' });
    c.effort = 'high'; c.pick('codex');
    expect([prefs.labelAgent, c.effort, c.request()]).toEqual(['codex', 'low', { agent: 'codex', model: null, effort: 'low' }]);
    c.pick('antigravity');
    expect([prefs.labelAgent, c.fastOffered, c.request()]).toEqual(['antigravity', false, { agent: 'antigravity', model: null, effort: 'low' }]);
    c.model = 'gemini-4-neon';
    expect(c.request()).toEqual({ agent: 'antigravity', model: 'gemini-4-neon', effort: 'low' });
    c.pick('claude');
    expect([c.effort, c.fastOffered]).toEqual(['high', false]);
    c.fast = true;
    expect([c.fast, c.request()]).toEqual([false, { agent: 'claude', model: 'haiku', effort: 'high' }]);
    c.pick('codex');
    expect([c.fastOffered, c.fast]).toEqual([true, false]);
    c.fast = true;
    expect(c.request()).toEqual({ agent: 'codex', model: null, effort: 'low', fast: true });
    c.pick('claude'); expect(c.request()).toEqual({ agent: 'claude', model: 'haiku', effort: 'high' });
    c.pick('codex'); expect(c.fast).toBe(true);
    c.fast = false; expect(c.request()).toEqual({ agent: 'codex', model: null, effort: 'low' });

    prefs.labelAgent = 'codex';
    const agents = mockAgents(true);
    agents[1]!.models = [{ id: 'quick', label: 'Quick', fast: true }, { id: 'plain', label: 'Plain' }];
    const c2 = new AgentChoice(() => agents);
    c2.fast = true; c2.model = 'quick';
    expect(c2.request()).toEqual({ agent: 'codex', model: 'quick', effort: 'low', fast: true });
    c2.model = 'plain';
    expect([c2.fastOffered, c2.request()]).toEqual([false, { agent: 'codex', model: 'plain', effort: 'low' }]);
    c2.model = 'typed-by-hand';
    expect([c2.fast, new AgentChoice(() => mockAgents(false)).agent?.id, new AgentChoice(() => []).request()]).toEqual([false, 'claude', null]);
  });

  it('preserves mid-flight edits, serializes queued saves, reports errors, and skips saving while running', async () => {
    const setup = (status: LabelJob['status'] = 'idle') => {
      const job = { id: 'lb_1', status, instructions: 'old' } as LabelJob;
      const sent: { text: string; previous: string; answer: ReturnType<typeof deferred<void>> }[] = [];
      const ins = new Instructions(() => job, (_id, text, previous) => { const answer = deferred(); sent.push({ text, previous, answer }); return answer.promise; });
      ins.sync('old');
      return { ins, sent };
    };
    const { ins, sent } = setup();
    ins.text = 'A'; const saving = ins.save(); await tick();
    ins.text = 'B'; sent[0]!.answer.resolve();
    expect(await saving).toBe(true);
    ins.sync('A'); expect(ins.text).toBe('B');
    void ins.save(); await tick();
    expect(sent.map((s) => s.text)).toEqual(['A', 'B']);
    expect(sent.map((s) => s.previous)).toEqual(['old', 'A']);

    const remote = setup();
    remote.ins.text = 'my draft'; remote.ins.sync('another edit');
    expect([remote.ins.text, remote.ins.other, await remote.ins.save(), remote.sent.length]).toEqual(['my draft', 'another edit', false, 0]);
    remote.ins.resolve(true);
    const retry = remote.ins.save(); await tick();
    expect(remote.sent[0]).toMatchObject({ text: 'my draft', previous: 'another edit' });
    remote.ins.sync('first instructions', 'another job');
    remote.sent[0]!.answer.resolve();
    expect([await retry, remote.ins.text, remote.ins.saved]).toEqual([false, 'first instructions', false]);
    remote.ins.text = 'new draft'; remote.ins.sync('', 'another job');
    remote.ins.resolve(false);
    expect([remote.ins.text, remote.ins.other]).toEqual(['', null]);

    const q = setup();
    q.ins.text = 'A'; const first = q.ins.save(); await tick();
    q.ins.text = 'AB'; const second = q.ins.save();
    q.ins.text = 'ABC'; const third = q.ins.save(); await tick();
    expect(q.sent.map((s) => s.text)).toEqual(['A']);
    q.sent[0]!.answer.resolve(); await tick();
    expect(q.sent.map((s) => s.text)).toEqual(['A', 'ABC']);
    q.sent[1]!.answer.resolve();
    expect([await Promise.all([first, second, third]), q.sent.length]).toEqual([[true, true, true], 2]);

    const run = setup(), order: string[] = [];
    run.ins.text = 'A'; void run.ins.save().then(() => order.push('saved A')); await tick();
    run.ins.text = 'B'; const start = run.ins.save().then((ok) => ok && order.push('start'));
    run.sent[0]!.answer.resolve(); await tick();
    expect([order, run.sent.map((s) => s.text)]).toEqual([['saved A'], ['A', 'B']]);
    run.sent[1]!.answer.resolve(); await start;
    expect(order).toEqual(['saved A', 'start']);

    const err = setup();
    expect(err.ins.saved).toBe(false);
    err.ins.text = 'x'.repeat(5000);
    expect([await err.ins.save(), err.ins.error]).toEqual([false, expect.stringMatching(/^At most 4,000 characters/)]);
    err.ins.text = 'A'; const fail = err.ins.save(); await tick();
    err.sent[0]!.answer.reject(new Error('the server is gone'));
    expect([await fail, err.ins.error]).toEqual([false, 'Not saved: the server is gone']);
    const ok = err.ins.save(); await tick(); err.sent[1]!.answer.resolve();
    expect([await ok, err.ins.error, err.ins.saved]).toEqual([true, null, true]);
    err.ins.text = 'AB'; expect(err.ins.saved).toBe(false);
    const overtaken = err.ins.save(); await tick();
    err.ins.text = 'ABC'; err.sent[2]!.answer.resolve(); await overtaken;
    expect(err.ins.saved).toBe(false);

    const active = setup('running');
    active.ins.sync('new'); expect(active.ins.text).toBe('new');
    active.ins.text = 'mine'; active.ins.sync('newer');
    expect([active.ins.text, await active.ins.save(), active.sent.length]).toEqual(['mine', false, 0]);
  });
});

describe('boxEdit geometry, History, and sequence helpers', () => {
  it('breaks area ties for the selected box without changing resize or smaller-box hits', () => {
    const original = box(100, 100, 180, 180), copy = duplicateBox(original, 400, 300);
    const pair = [original, copy];
    expect(grab(pair, 1, 122, 148, 8)).toEqual({ kind: 'move', index: 1 });
    expect(grab(pair, 1, 122, 148, 16)).toEqual({ kind: 'resize', index: 1, handle: 'w' });
    expect(grab(pair, null, 122, 148, 8)).toEqual({ kind: 'move', index: 0 });
    expect(grab(pair, 1, 101, 125, 8)).toEqual({ kind: 'move', index: 0 });
    const inner = box(135, 135, 155, 155);
    expect(grab([...pair, inner], 1, 148, 148, 8)).toEqual({ kind: 'move', index: 2 });
  });

  it('keeps translated duplicates tied across floating point noise and unsaved subpixel edits', () => {
    for (const original of [box(40.3, 100, 120.3, 180), box(40.31, 100, 120.28, 180)]) {
      const copy = duplicateBox(original, 400, 300);
      expect(grab([original, copy], 1, 62, 148, 8)).toEqual({ kind: 'move', index: 1 });
      expect(grab([copy, original], 0, 62, 148, 8)).toEqual({ kind: 'move', index: 0 });
    }
    // Moving up 8 px would round 8.35 - 8 to 0.3 and make the copy taller after save.
    const tall = box(100, 8.35, 180, 300), moved = duplicateBox(tall, 400, 300);
    expect(moved.y1).toBeGreaterThanOrEqual(0);
    expect(moved.y1).toBeLessThan(tall.y1);
    expect(grab([tidy(tall), tidy(moved)], 1, 148, 150, 8)).toEqual({ kind: 'move', index: 1 });
  });

  it('fits, grabs handles/boxes, moves/resizes/draws, settles clicks, and clamps degenerate inputs', () => {
    const p = fit(640, 480, 800, 800);
    expect([p, toScreen(p, 320, 240), toImage(p, 400, 400), toImage(p, 0, 100)]).toEqual([{ s: 1.25, ox: 0, oy: 100 }, [400, 400], [320, 240], [0, 0]]);

    const boxes = [box(100, 100, 300, 300), box(150, 150, 200, 200)];
    const small = [box(50, 50, 62, 62)];
    for (const reach of [8, 16]) {
      expect(grab(small, 0, 56, 56, reach)).toEqual({ kind: 'move', index: 0 });
      expect(grab(small, 0, 54, 58, reach)).toEqual({ kind: 'move', index: 0 });
      expect(grab(small, 0, 63, 56, reach)).toEqual({ kind: 'resize', index: 0, handle: 'e' });
    }
    expect([grab(boxes, 0, 103, 98, 6), grab(boxes, 0, 300, 201, 6), grab(boxes, 0, 200, 305, 6), handleAt(boxes[0]!, 'se')]).toEqual([
      { kind: 'resize', index: 0, handle: 'nw' }, { kind: 'resize', index: 0, handle: 'e' }, { kind: 'resize', index: 0, handle: 's' }, [300, 300],
    ]);
    expect([grab(boxes, null, 175, 175, 6), grab(boxes, null, 120, 250, 6), grab(boxes, null, 100, 100, 6), grab(boxes, 1, 400, 50, 6), grab([], null, 1, 1, 6)]).toEqual([
      { kind: 'move', index: 1 }, { kind: 'move', index: 0 }, { kind: 'move', index: 0 }, { kind: 'draw' }, { kind: 'draw' },
    ]);

    const start = box(100, 100, 200, 160, 2);
    const mv: Drag = { grip: { kind: 'move', index: 0 }, from: [150, 130], start, cls: 0 };
    const at = (handle: 'se' | 'n' | 'w', x: number, y: number) =>
      dragTo({ grip: { kind: 'resize', index: 0, handle }, from: handleAt(start, handle), start, cls: 0 }, x, y, W, H);
    expect([
      dragTo(mv, 170, 120, W, H), dragTo(mv, -500, 130, W, H), dragTo(mv, 2000, 2000, W, H),
      at('se', 260, 200), at('n', 999, 40), at('n', 150, -50), at('w', 260, 130),
      dragTo({ grip: { kind: 'draw' }, from: [600, 400], start: null, cls: 3 }, 700, 300, W, H),
    ]).toEqual([
      box(120, 90, 220, 150, 2), box(0, 100, 100, 160, 2), box(540, 420, 640, 480, 2),
      box(100, 100, 260, 200, 2), box(100, 40, 200, 160, 2), box(100, 0, 200, 160, 2), box(200, 100, 260, 160, 2), box(600, 300, 640, 400, 3),
    ]);

    const single = [box(10, 10, 50, 50)];
    const draw: Drag = { grip: { kind: 'draw' }, from: [100, 100], start: null, cls: 1 };
    const resize: Drag = { grip: { kind: 'resize', index: 0, handle: 'e' }, from: [50, 30], start: single[0]!, cls: 0 };
    const move: Drag = { grip: { kind: 'move', index: 0 }, from: [30, 30], start: single[0]!, cls: 0 };
    const r = settle(single, move, box(10, 10, 50, 50.00000000000001), true);
    expect([
      settle(single, draw, box(100, 100, 140, 130, 1)), settle(single, draw, box(100, 100, 101, 130, 1)), settle(single, draw, box(100, 100, 129, 129, 1), true),
      settle(single, resize, box(10, 10, 80, 50)), settle(single, resize, box(10, 10, 11, 50)),
      r.selected, r.boxes[0], isClick([10, 10], [10 + CLICK_SLOP - 1, 10 - CLICK_SLOP + 1]), isClick([10, 10], [10, 10 + CLICK_SLOP]),
    ]).toEqual([
      { boxes: [...single, box(100, 100, 140, 130, 1)], selected: 1 }, { boxes: single, selected: null }, { boxes: single, selected: null },
      { boxes: [box(10, 10, 80, 50)], selected: 0 }, { boxes: single, selected: 0 }, 0, single[0], true, false,
    ]);

    const tiny3 = newBox(3, 5, 0), b = box(100, 100, 200, 150, 1), s = box(100, 100, 200, 150), oversized = box(700, -20, -10, 600, 2);
    expect([
      clampBox(box(700, -5, 600, 20), W, H), tooSmall(box(0, 0, 1.9, 10)), tooSmall(box(0, 0, 2, 2)),
      sameBoxes([box(1, 2, 3, 4)], [box(1, 2, 3, 4)]), sameBoxes([box(1, 2, 3, 4)], [box(1, 2, 3, 4, 1)]), sameBoxes([], [box(1, 2, 3, 4)]),
      tidy(box(1.04, 2.06, 3.15, 4.449)),
      newBox(W, H, 2), tooSmall(tiny3), clampBox(tiny3, 3, 5), newBox(1, 1, 0),
    ]).toEqual([
      box(600, 0, 640, 20), true, false, true, false, false, box(1, 2.1, 3.2, 4.4), box(260, 180, 380, 300, 2), false, tiny3, box(0, 0, 1, 1, 0),
    ]);
    expect([
      nudge(b, 1, 0, W, H), nudge(b, -10, 10, W, H), nudge(box(0, 0, 50, 50), -1, -10, W, H), nudge(box(600, 470, 640, 480), 10, 10, W, H),
      stretch(s, 1, 0, W, H), stretch(s, -10, 10, W, H), stretch(s, 1000, 1000, W, H), stretch(s, -1000, -1000, W, H),
      fit(0, 480, 320, 240), fit(640, -1, 320, 240), toImage({ s: 0, ox: 10, oy: 20 }, 100, 100),
      dragTo({ grip: { kind: 'move', index: 0 }, from: [50, 50], start: oversized, cls: 2 }, 120, 80, W, H),
      nudge(oversized, 15, -15, W, H), stretch(box(W + 10, H + 5, W + 20, H + 15), -5, -5, W, H),
    ]).toEqual([
      box(101, 100, 201, 150, 1), box(90, 110, 190, 160, 1), box(0, 0, 50, 50), box(600, 470, 640, 480),
      box(100, 100, 201, 150), box(100, 100, 190, 160), box(100, 100, W, H), box(100, 100, 100 + MIN_SIDE, 100 + MIN_SIDE),
      { s: 0, ox: 0, oy: 0 }, { s: 0, ox: 0, oy: 0 }, [0, 0], box(0, 0, W, H, 2), box(0, 0, W, H, 2), box(W, H, W, H),
    ]);
  });

  it('undoes/redoes in order, coalesces matching kinds, caps at HISTORY_MAX, and adapts/duplicates sequence boxes', () => {
    const h = new History<string>(); h.record('a'); h.record('b');
    expect([h.undo('c'), h.undo('b'), h.undo('a'), h.redo('a'), h.redo('b'), h.redo('c')]).toEqual(['b', 'a', undefined, 'b', 'c', undefined]);
    h.undo('c'); h.record('b'); expect(h.future).toEqual([]);

    const hn = new History<number>();
    hn.record(0, 'move 1'); hn.record(1, 'move 1'); hn.record(2, 'move 1'); hn.record(3, 'move 2');
    expect([[...hn.past], hn.undo(4)]).toEqual([[0, 3], 3]);
    hn.record(3, 'move 2'); expect(hn.past).toEqual([0, 3]);
    hn.record(5, null); hn.record(6, null); expect(hn.past).toEqual([0, 3, 5, 6]);

    const cap = new History<number>();
    for (let i = 0; i < HISTORY_MAX + 5; i++) cap.record(i);
    expect([cap.past.length, cap.past[0]]).toEqual([HISTORY_MAX, 5]);

    const mid = duplicateBox({ class: 1, x1: 100, y1: 100, x2: 200, y2: 180 }, W, H);
    const corner = duplicateBox({ class: 0, x1: 540, y1: 400, x2: 640, y2: 480 }, W, H);
    expect([mid.class, mid.x1 > 100, mid.y1 > 100, mid.x2 - mid.x1, mid.y2 - mid.y1, corner.x1 < 540, corner.y1 < 400, corner.x2 <= W, corner.y2 <= H]).toEqual([1, true, true, 100, 80, true, true, true, true]);
    expect(adaptBoxesToImage([
      { class: 0, x1: 100, y1: 50, x2: 200, y2: 150 }, { class: 9, x1: 10, y1: 10, x2: 50, y2: 50 }, { class: 1, x1: 10, y1: 10, x2: 10.5, y2: 10.5 },
    ], 400, 200, 800, 400, 3)).toEqual([{ class: 0, x1: 200, y1: 100, x2: 400, y2: 300 }]);

    const all = [
      makeLabelImage({ id: '1', status: 'labeled', source: 'manual', boxes: [box(10, 10, 50, 50)] }),
      makeLabelImage({ id: '2', status: 'labeled', source: 'manual', boxes: [] }),
      makeLabelImage({ id: '3', status: 'pending', boxes: [] }),
    ];
    expect([previousLabeledImage(all, [all[2]!], '3')?.id, previousLabeledImage(all, all, '1')]).toEqual(['1', null]);
  });
});

describe('label words, class rules, filter empty copy, and skip reasons', () => {
  const job = (status: LabelJob['status'], outcome: LabelRun['outcome'] = null) =>
    ({ status, run: outcome ? { outcome } : null, counts: { images: 3, pending: 2, labeled: 1, failed: 0, boxes: 4 } }) as LabelJob;
  const claude = { id: 'claude', models: [{ id: 'sonnet', label: 'Sonnet' }] } as LabelAgent;
  const agy = { id: 'antigravity', models: [{ id: 'gemini-4-neon', label: 'Gemini 4 Neon' }] } as LabelAgent;

  it('formats usage, tokens, jobStatus, models, imageState, leaveDescription, askOutcome, classes, filters, and skips', () => {
    expect([
      usageFacts({ calls: 4, input_tokens: 18_400, cached_input_tokens: 3_252, output_tokens: 5_100, cost_usd: 0.021 }),
      usageFacts({ calls: 1, input_tokens: 10_430, cached_input_tokens: 0, output_tokens: 312, cost_usd: null }),
      usageFacts({ calls: 0, input_tokens: 0, cached_input_tokens: 0, output_tokens: 0, cost_usd: null }),
      [940, 1000, 3252, 99_949, 126_400, 1_420_000].map(tokens),
    ]).toEqual([
      ['4 calls', '18.4k tokens in (3.3k cached)', '5.1k out', '$0.02'],
      ['1 call', '10.4k tokens in', '312 out'],
      [],
      ['940', '1.0k', '3.3k', '99.9k', '126k', '1.4M'],
    ]);

    expect([
      jobStatus(job('running')), jobStatus(job('stopping')), jobStatus(job('idle', 'failed')),
      jobStatus({ ...job('idle', 'failed'), counts: { images: 3, pending: 0, labeled: 3, failed: 0, boxes: 9 } }).label,
      jobStatus(job('idle', 'completed')).label, jobStatus(job('idle')).label,
      modelLabel('sonnet', claude), modelLabel('claude-sonnet-5', claude), modelLabel(null, claude),
      runAgent({ agent: 'codex', model: null } as LabelRun, [claude]),
      runAgent({ agent: 'antigravity', model: 'gemini-4-neon' } as LabelRun, [claude, agy]),
    ]).toEqual([
      { status: 'running', label: 'Labeling' }, { status: 'stopping', label: 'Stopping' }, { status: 'failed', label: 'Last run failed' },
      'Idle', 'Idle', 'Idle', 'Sonnet', 'claude-sonnet-5', 'Default model', ['Codex', 'Default model'], ['Antigravity', 'Gemini 4 Neon'],
    ]);

    const img = (status: LabelImage['status'], boxes = 0, source: LabelImage['source'] = 'agent', error: string | null = null) =>
      ({ status, boxes: Array.from({ length: boxes }), source, error }) as LabelImage;
    expect([
      imageState(img('labeled', 3)), imageState(img('labeled', 0, 'manual')), imageState(img('labeled', 2, 'model')),
      imageState(img('labeled', 0, 'model')), imageState(img('failed')),
      imageState(img('failed', 0, 'agent', 'the reply left this image out')),
      imageState({ ...img('labeled', 2, 'agent', 'the reply has no JSON object'), reviewed: true }),
      leaveDescription('a.jpg', false, false), leaveDescription(undefined, false, false),
    ]).toEqual([
      '3 boxes, drawn by the agent', 'No objects, edited by hand', '2 boxes, proposed by model',
      'No objects, proposed by model', 'The agent could not label it',
      'The agent could not label it: the reply left this image out',
      '2 boxes, drawn by the agent, reviewed. Last ask failed: the reply has no JSON object',
      'a.jpg has boxes you have not saved.', 'This image has boxes you have not saved.',
    ]);
    expect(leaveDescription('a.jpg', true, false)).toContain('The agent is labeling this image right now');
    expect(leaveDescription('a.jpg', true, true)).toContain('The agent is labeling this image right now');
    expect(leaveDescription('a.jpg', false, true)).toContain('saved from another tab or window');

    const run = (outcome: LabelRun['outcome'], error: string | null = null, hint: string | null = null) => ({ agent: 'claude', outcome, error, hint }) as LabelRun;
    expect(askOutcome(run('failed', '`claude` printed no result', 'Run `claude -p hi`.'), img('pending'))).toEqual({
      tone: 'error', title: 'Claude Code could not label it again', detail: '`claude` printed no result. Run `claude -p hi`.',
    });
    expect(askOutcome(run('completed'), img('failed', 0, 'agent', 'the reply left this image out'))).toMatchObject({ tone: 'error', detail: 'The reply left this image out.' });
    expect(askOutcome(run('completed'), img('labeled', 2))).toEqual({ tone: 'success', title: 'New boxes', detail: '2 boxes, drawn by the agent' });
    expect(askOutcome(run('completed'), img('labeled', 2, 'agent', 'the reply has no JSON object'))).toEqual({
      tone: 'error', title: 'Claude Code could not label it again', detail: 'The reply has no JSON object. It keeps the boxes it had.',
    });
    expect([askOutcome(run('stopped'), img('labeled', 2))?.tone, askOutcome(run('completed'), img('labeling'))]).toEqual(['info', null]);

    expect([
      classesError(['car', 'person']), classesError([]), classesError(['car', 'Car']), classesError(['a:b']),
      classesError(Array.from({ length: 81 }, (_, i) => `c${i}`)),
      classChangeError(['a', 'b'], ['a'], true), classChangeError(['a', 'b'], ['x', 'b', 'c'], true), classChangeError(['a', 'b'], ['a'], false),
      classChangeError(['a', 'b'], ['B', 'a'], true), classChangeError(['a', 'b'], ['b', 'a'], false),
    ]).toEqual([
      null, expect.stringMatching(/at least one/), expect.stringMatching(/twice/), expect.stringMatching(/colon/),
      expect.stringMatching(/80/), expect.stringMatching(/not removed/), null, null,
      expect.stringMatching(/reordered/), null,
    ]);

    const z = { pending: 0, labeling: 0, review: 0, reviewed: 0, failed: 0 };
    expect([
      emptyFilterDescription('all', z), emptyFilterDescription('failed', { ...z, review: 2 }),
      emptyFilterDescription('review', { ...z, pending: 1, labeling: 1, reviewed: 2 }),
      emptyFilterDescription('review', { ...z, reviewed: 3 }), emptyFilterDescription('reviewed', { ...z, review: 2 }),
      emptyFilterDescription('pending', { ...z, review: 2, failed: 1 }), emptyFilterDescription('pending', { ...z, review: 2, reviewed: 2 }),
      whyNothingAdded([1, 2, 3].map((i) => ({ file: `${i}.png`, reason: i < 3 ? 'the job already has this file' : 'not a readable image' }))),
    ]).toEqual([
      'No images in this job yet.', 'No images are currently marked Failed.',
      'No images ready to review. The agent is still labeling images.', 'Every labeled image is reviewed.',
      expect.stringMatching(/Enter or Looks right/), expect.stringMatching(/Check Failed/), 'Every image has labels.',
      '2 files: the job already has them; 1 file: not a readable image.',
    ]);
  });
});
