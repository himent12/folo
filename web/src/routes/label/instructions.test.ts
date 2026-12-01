import { describe, expect, it } from 'vitest';
import type { LabelJob } from '$lib/api/types';
import { Instructions } from './instructions';
import { deferred, tick } from './testHelpers';

function setup(status: LabelJob['status'] = 'idle') {
  const job = { id: 'lb_1', status, instructions: 'old' } as LabelJob;
  const sent: { text: string; answer: ReturnType<typeof deferred<void>> }[] = [];
  const ins = new Instructions(
    () => job,
    (_id, text) => {
      const answer = deferred();
      sent.push({ text, answer });
      return answer.promise;
    },
  );
  ins.sync('old');
  return { ins, sent };
}

describe('Instructions', () => {
  it('marks sent text as saved while preserving edits typed mid-flight', async () => {
    const { ins, sent } = setup();
    ins.text = 'A';
    const saving = ins.save();
    await tick();
    ins.text = 'B';
    sent[0]!.answer.resolve();
    expect(await saving).toBe(true);
    ins.sync('A');
    expect(ins.text).toBe('B');
    void ins.save();
    await tick();
    expect(sent.map((s) => s.text)).toEqual(['A', 'B']);
  });

  it('serializes saves so queued saves send the latest text once and gate run starts', async () => {
    const { ins, sent } = setup();
    ins.text = 'A';
    const first = ins.save();
    await tick();
    ins.text = 'AB';
    const second = ins.save();
    ins.text = 'ABC';
    const third = ins.save();
    await tick();
    expect(sent.map((s) => s.text)).toEqual(['A']);
    sent[0]!.answer.resolve();
    await tick();
    expect(sent.map((s) => s.text)).toEqual(['A', 'ABC']);
    sent[1]!.answer.resolve();
    expect(await Promise.all([first, second, third])).toEqual([true, true, true]);
    expect(sent).toHaveLength(2);

    const run = setup();
    const order: string[] = [];
    run.ins.text = 'A';
    void run.ins.save().then(() => order.push('saved A'));
    await tick();
    run.ins.text = 'B';
    const start = run.ins.save().then((ok) => ok && order.push('start'));
    run.sent[0]!.answer.resolve();
    await tick();
    expect([order, run.sent.map((s) => s.text)]).toEqual([['saved A'], ['A', 'B']]);
    run.sent[1]!.answer.resolve();
    await start;
    expect(order).toEqual(['saved A', 'start']);
  });

  it('reports length/network errors without blocking later saves, and tracks saved flag accurately', async () => {
    const { ins, sent } = setup();
    expect(ins.saved).toBe(false);
    ins.text = 'x'.repeat(5000);
    expect(await ins.save()).toBe(false);
    expect(ins.error).toMatch(/^At most 4,000 characters/);

    ins.text = 'A';
    const fail = ins.save();
    await tick();
    sent[0]!.answer.reject(new Error('the server is gone'));
    expect(await fail).toBe(false);
    expect(ins.error).toBe('Not saved: the server is gone');

    const ok = ins.save();
    await tick();
    sent[1]!.answer.resolve();
    expect(await ok).toBe(true);
    expect([ins.error, ins.saved]).toEqual([null, true]);

    ins.text = 'AB';
    expect(ins.saved).toBe(false);
    const overtaken = ins.save();
    await tick();
    ins.text = 'ABC';
    sent[2]!.answer.resolve();
    await overtaken;
    expect(ins.saved).toBe(false);
  });

  it('takes the server’s text unless the field holds an edit, and saves nothing while a run is active', async () => {
    const { ins, sent } = setup('running');
    ins.sync('new');
    expect(ins.text).toBe('new');
    ins.text = 'mine';
    ins.sync('newer');
    expect(ins.text).toBe('mine');
    expect(await ins.save()).toBe(true);
    expect(sent).toHaveLength(0);
  });
});
