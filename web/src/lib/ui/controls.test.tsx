// @vitest-environment happy-dom
import { flush, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { fromHTML } from '../../../framework/testing';
import { balancedColumns, fitColumns } from './balancedGrid';
import Field from './Field.tsx';
import { undescribedFields } from './fieldA11y';
import { rememberFocus } from './focus';
import Gate from './Gate';
import Input from './Input';
import { describedBy } from './internal';
import { motion, reducedMotion } from './motion';
import { isOffline, OFFLINE_REASON } from './offline';
import Segmented, { type SegmentedOption } from './Segmented';
import Select from './Select';
import Slider from './Slider';
import Switch from './Switch';
import Tabs from './Tabs';
import { fireKey, hostEl, mountUi, teardownUi } from './testHelpers.testing';

afterEach(teardownUi);

describe('Field, Gate, and offline helpers', () => {
  function FieldsFixture(props: { error?: string | null }) {
    const error = () => props.error ?? null, seg = signal('a'), sel = signal('a'), on = signal(false), level = signal(0.5);
    const options = [{ value: 'a', label: 'A' }, { value: 'b', label: 'B' }];
    return (
      <>
        <Field label="Name" for="f-input" hint="Letters." error={error()}><Input id="f-input" aria-describedby="extra" /></Field>
        <Field label="Size" for="f-seg" hint="Per batch." error={error()}><Segmented id="f-seg" label="Size" bind:value={seg} options={options} /></Field>
        <Field label="Model" for="f-select" hint="Trained." error={error()}><Select id="f-select" bind:value={sel} options={options} /></Field>
        <Field label="Fast" for="f-switch" hint="Tensor." error={error()}><Switch id="f-switch" label="Fast" hint="GPU." bind:checked={on} /></Field>
        <Field label="Level" hint="How much." error={error()}><Slider label="Level" bind:value={level} /></Field>
      </>
    );
  }

  it('wires Field hints/errors/a11y, Gate reasons, describedBy, and isOffline', () => {
    const ok = mountUi(() => <FieldsFixture />);
    expect([undescribedFields(ok.target), ok.target.querySelector('#f-input')!.getAttribute('aria-describedby'), ok.target.querySelector('#f-switch')!.getAttribute('aria-describedby')]).toEqual([[], 'extra f-input-hint', 'f-switch-desc f-switch-hint']);
    teardownUi();

    const bad = mountUi(() => <FieldsFixture error="Pick one." />);
    expect([undescribedFields(bad.target), bad.target.querySelector('#f-input')!.getAttribute('aria-describedby'), bad.target.querySelector('#f-input-error')!.getAttribute('role')]).toEqual([[], 'extra f-input-error', 'alert']);
    for (const sel of ['#f-input', '#f-seg', '#f-select']) expect(bad.target.querySelector(sel)!.getAttribute('aria-invalid')).toBe('true');
    teardownUi();

    const raw = mountUi(() => <Field label="Seed" for="seed" hint="Whole number.">{() => fromHTML('<input id="seed" />')}</Field>);
    expect([undescribedFields(raw.target), describedBy('a b', undefined, 'b', '', 'c'), describedBy(undefined, null)]).toEqual([['Seed: its input is not described by #seed-hint'], 'a b c', undefined]);
    const g = mountUi(() => <Gate reason={OFFLINE_REASON}>{(why: () => string | undefined) => fromHTML(`<button disabled aria-describedby="${why() ?? ''}">Add</button>`)}</Gate>);
    expect(document.getElementById(g.target.querySelector('button')!.getAttribute('aria-describedby')!)?.textContent).toBe('Server offline');
    expect([isOffline(new ApiError(0, 'network', 'down')), isOffline(new ApiError(500, 'internal', 'boom')), isOffline(undefined)]).toEqual([true, false, false]);
  });
});

describe('Segmented, Tabs, rememberFocus, motion, and balancedGrid', () => {
  it('handles disabled option tips, reactive tip swaps, roving focus, disabled groups, and empty tablists', () => {
    const opts = signal<SegmentedOption<'server' | 'webgpu' | 'cpu'>[]>([
      { value: 'server', label: 'Server' }, { value: 'webgpu', label: 'WebGPU', disabled: true, tip: 'No WebGPU' }, { value: 'cpu', label: 'CPU' },
    ]);
    const val = signal<'server' | 'webgpu' | 'cpu'>('server'), onchange = vi.fn();
    const view = mountUi(() => <Segmented label="Run on" bind:value={val} onchange={onchange} options={opts.get()} />);
    const radios = () => [...view.target.querySelectorAll<HTMLButtonElement>('button[role="radio"]')];
    expect([radios()[1]!.disabled, document.getElementById(radios()[1]!.getAttribute('aria-describedby')!)?.textContent]).toEqual([true, 'No WebGPU']);
    opts.set([{ value: 'server', label: 'Server' }, { value: 'webgpu', label: 'WebGPU' }, { value: 'cpu', label: 'CPU' }]); flush();
    expect([view.target.querySelector('.tip'), radios()[1]!.disabled]).toEqual([null, false]);
    radios()[1]!.click(); flush(); expect([val.get(), onchange.mock.calls[0]?.[0]]).toEqual(['webgpu', 'webgpu']);
    opts.set([{ value: 'server', label: 'Server' }, { value: 'webgpu', label: 'WebGPU', disabled: true, tip: 'Busy' }, { value: 'cpu', label: 'CPU' }]); flush();
    expect(document.getElementById(radios()[1]!.getAttribute('aria-describedby')!)?.textContent).toBe('Busy');
    teardownUi();

    const v1 = signal('missing'), s1 = mountUi(() => <Segmented label="G" bind:value={v1} options={[{ value: 'all', label: 'All' }, { value: 'a', label: 'A' }, { value: 'b', label: 'B' }]} />);
    fireKey(s1.target.querySelector('[role="radiogroup"]')!, 'ArrowLeft'); flush();
    expect(v1.get()).toBe('b');
    const v2 = signal('a'), s2 = mountUi(() => <Segmented label="G" disabled bind:value={v2} options={[{ value: 'a', label: 'A' }, { value: 'b', label: 'B' }]} />);
    fireKey(s2.target.querySelector('[role="radiogroup"]')!, 'ArrowRight'); flush();
    expect(v2.get()).toBe('a');
    teardownUi();

    const tv = signal('missing'), t1 = mountUi(() => <Tabs label="Views" bind:value={tv} tabs={[{ value: 'a', label: 'A' }, { value: 'b', label: 'B' }, { value: 'c', label: 'C' }]} />);
    const tabs = [...t1.target.querySelectorAll<HTMLButtonElement>('[role="tab"]')];
    tabs[0]!.focus(); fireKey(tabs[0]!, 'ArrowRight'); flush();
    expect([tv.get(), document.activeElement === tabs[1]]).toEqual(['b', true]);
    const ev = signal(''), t2 = mountUi(() => <Tabs label="Empty" bind:value={ev} tabs={[]} />);
    expect(fireKey(t2.target.querySelector('[role="tablist"]')!, 'ArrowRight').defaultPrevented).toBe(false);
  });

  it('restores lost focus with fallback, respects prefers-reduced-motion, and computes balanced grid columns', () => {
    const opener = hostEl('button'), inside = hostEl('button'), fallback = hostEl('button'), elsewhere = hostEl('button');
    opener.focus(); const r1 = rememberFocus(); inside.focus(); inside.remove(); r1();
    expect(document.activeElement).toBe(opener);
    opener.focus(); const rKeep = rememberFocus(); elsewhere.focus(); rKeep();
    expect(document.activeElement).toBe(elsewhere);
    const innDis = hostEl('button');
    opener.focus(); const rDis = rememberFocus(() => fallback); innDis.focus(); opener.disabled = true; innDis.remove(); rDis();
    expect(document.activeElement).toBe(fallback);
    const op2 = hostEl('button'), inn2 = hostEl('button');
    op2.focus(); const r2 = rememberFocus(() => fallback); inn2.focus(); op2.remove(); inn2.remove(); r2();
    expect(document.activeElement).toBe(fallback);

    const mm = (reduce: boolean) => vi.fn((q: string) => ({ matches: reduce && q.includes('reduce'), media: q }) as unknown as MediaQueryList);
    vi.stubGlobal('matchMedia', mm(false)); expect([reducedMotion(), motion(160)]).toEqual([false, 160]);
    vi.stubGlobal('matchMedia', mm(true)); expect([reducedMotion(), motion(160)]).toEqual([true, 0]);
    for (let n = 1; n <= 10; n++) for (let max = 1; max <= 5; max++) { const c = balancedColumns(n, max); expect(c <= max && (c === 1 || n % c !== 1)).toBe(true); }
    expect([fitColumns(1144, 280, 16), fitColumns(1200, 280, 16), fitColumns(200, 280, 16)]).toEqual([3, 4, 1]);
  });
});
