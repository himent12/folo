// @vitest-environment happy-dom
// Consolidated form controls and utility suites: Field/fields a11y, Gate/offline, Segmented, Tabs, rememberFocus, motion, and balancedGrid.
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
        <Field label="Name" for="f-input" hint="Letters and digits." error={error()}><Input id="f-input" aria-describedby="extra" /></Field>
        <Field label="Size" for="f-seg" hint="Per batch." error={error()}><Segmented id="f-seg" label="Size" bind:value={seg} options={options} /></Field>
        <Field label="Model" for="f-select" hint="Trained on shapes." error={error()}><Select id="f-select" bind:value={sel} options={options} /></Field>
        <Field label="Mode" hint="Without an id of its own." error={error()}><Segmented label="Mode" bind:value={seg} options={options} /></Field>
        <Field label="Fast" for="f-switch" hint="Uses tensor cores." error={error()}><Switch id="f-switch" label="Fast" hint="On the GPU." bind:checked={on} /></Field>
        <Field label="Level" hint="How much." error={error()}><Slider label="Level" bind:value={level} /></Field>
      </>
    );
  }

  it('wires Field hints, alert errors, aria-invalid, undescribedFields guard, describedBy, Gate, and isOffline', () => {
    const errF = mountUi(() => <Field label="Epochs" for="epochs" error="Use 1 to 10000.">{() => fromHTML('<input id="epochs" />')}</Field>);
    const msg = errF.target.querySelector('#epochs-error')!;
    expect([msg.getAttribute('role'), msg.textContent?.trim(), msg.querySelector('svg')?.getAttribute('aria-hidden')]).toEqual(['alert', 'Use 1 to 10000.', 'true']);
    const invSeg = mountUi(() => <Segmented label="Split" value="a" options={[{ value: 'a', label: 'A' }, { value: 'b', label: 'B' }]} invalid describedby="split-error" />);
    const grp = invSeg.target.querySelector('[role="radiogroup"]')!;
    expect([grp.getAttribute('aria-invalid'), grp.getAttribute('aria-describedby')]).toEqual(['true', 'split-error']);
    teardownUi();

    const ok = mountUi(() => <FieldsFixture />);
    expect(undescribedFields(ok.target)).toEqual([]);
    const d = (sel: string) => ok.target.querySelector(sel)!.getAttribute('aria-describedby');
    expect([d('#f-input'), d('#f-seg'), d('#f-select'), d('#f-switch'), ok.target.querySelector('#f-switch')!.getAttribute('aria-labelledby')]).toEqual([
      'extra f-input-hint', 'f-seg-hint', 'f-select-hint', 'f-switch-desc f-switch-hint', 'f-switch-label',
    ]);
    expect(document.getElementById(ok.target.querySelectorAll('[role="radiogroup"]')[1]!.getAttribute('aria-describedby')!)?.textContent).toBe('Without an id of its own.');
    teardownUi();

    const bad = mountUi(() => <FieldsFixture error="Pick one." />);
    expect(undescribedFields(bad.target)).toEqual([]);
    expect(bad.target.querySelector('#f-input')!.getAttribute('aria-describedby')).toBe('extra f-input-error');
    for (const sel of ['#f-input', '#f-seg', '#f-select']) expect(bad.target.querySelector(sel)!.getAttribute('aria-invalid')).toBe('true');
    teardownUi();

    const raw = mountUi(() => <Field label="Seed" for="seed" hint="Any whole number.">{() => fromHTML('<input id="seed" />')}</Field>);
    expect(undescribedFields(raw.target)).toEqual(['Seed: its input is not described by #seed-hint']);
    expect([describedBy('a b', undefined, 'b', false, '', 'c'), describedBy(undefined, null)]).toEqual(['a b c', undefined]);
    teardownUi();

    const g1 = mountUi(() => <Gate reason={OFFLINE_REASON}>{(why: () => string | undefined) => fromHTML(`<button disabled aria-describedby="${why() ?? ''}">Add dataset</button>`)}</Gate>);
    const gid = g1.target.querySelector('button')!.getAttribute('aria-describedby')!;
    expect(gid).not.toBe(''); expect(document.getElementById(gid)?.textContent).toBe('Server offline');
    const g2 = mountUi(() => <Gate reason={null}>{(why: () => string | undefined) => fromHTML(`<button data-why="${why() ?? 'none'}">Add</button>`)}</Gate>);
    expect([g2.target.querySelector('button')!.dataset.why, g2.target.querySelector('.sr-only')]).toEqual(['none', null]);
    expect([isOffline(new ApiError(0, 'network', 'Cannot reach the FOLO server.')), isOffline(new ApiError(500, 'internal', 'boom')), isOffline(new Error('x')), isOffline(undefined)]).toEqual([true, false, false, false]);
  });
});

describe('Segmented & Tabs', () => {
  it('handles disabled option tips, roving focus on unmatched values, disabled groups, and empty tablists', () => {
    const a = mountUi(() => (
      <Segmented label="Run the model on" value="server" options={[{ value: 'server', label: 'Server' }, { value: 'webgpu', label: 'WebGPU', disabled: true, tip: 'No WebGPU in this browser' }, { value: 'cpu', label: 'CPU' }]} />
    ));
    const [server, webgpu, cpu] = [...a.target.querySelectorAll<HTMLButtonElement>('button[role="radio"]')];
    expect([webgpu!.disabled, document.getElementById(webgpu!.getAttribute('aria-describedby')!)?.textContent, server!.hasAttribute('aria-describedby'), cpu!.hasAttribute('aria-describedby')]).toEqual([true, 'No WebGPU in this browser', false, false]);
    teardownUi();

    const OPTS = [{ value: 'all', label: 'All' }, { value: 'a', label: 'A' }, { value: 'b', label: 'B' }];
    const v1 = signal('missing'), s1 = mountUi(() => <Segmented label="Group" bind:value={v1} options={OPTS} />);
    const r1 = [...s1.target.querySelectorAll<HTMLButtonElement>('button[role="radio"]')];
    expect(r1.map((r) => r.tabIndex)).toEqual([0, -1, -1]);
    fireKey(s1.target.querySelector('[role="radiogroup"]')!, 'ArrowLeft'); flush();
    expect(v1.get()).toBe('b'); expect(r1.map((r) => r.tabIndex)).toEqual([-1, -1, 0]);
    v1.set('missing'); flush();
    r1[0]!.focus(); fireKey(r1[0]!, 'ArrowRight'); flush();
    expect(v1.get()).toBe('a'); expect(document.activeElement).toBe(r1[1]);
    teardownUi();

    const v2 = signal('a'); let changes = 0;
    const s2 = mountUi(() => <Segmented label="Group" disabled bind:value={v2} onchange={() => changes++} options={[{ value: 'a', label: 'A' }, { value: 'b', label: 'B' }]} />);
    const r2 = [...s2.target.querySelectorAll<HTMLButtonElement>('button[role="radio"]')];
    expect(r2.map((r) => r.tabIndex)).toEqual([-1, -1]);
    const grp = s2.target.querySelector<HTMLElement>('[role="radiogroup"]')!;
    grp.focus(); for (const key of ['ArrowRight', 'ArrowLeft', 'Home', 'End']) fireKey(grp, key); flush();
    expect([v2.get(), changes]).toEqual(['a', 0]);
    teardownUi();

    const tv = signal('missing');
    const t1 = mountUi(() => <Tabs label="Views" bind:value={tv} tabs={[{ value: 'a', label: 'A' }, { value: 'b', label: 'B' }, { value: 'c', label: 'C' }]} />);
    const tabs = [...t1.target.querySelectorAll<HTMLButtonElement>('[role="tab"]')];
    expect(tabs.map((t) => t.tabIndex)).toEqual([0, -1, -1]);
    tabs[0]!.focus(); fireKey(tabs[0]!, 'ArrowRight'); flush();
    expect(tv.get()).toBe('b'); expect(document.activeElement).toBe(tabs[1]); expect(tabs.map((t) => t.tabIndex)).toEqual([-1, 0, -1]);
    tv.set('missing'); flush(); tabs[0]!.focus(); fireKey(tabs[0]!, 'ArrowLeft'); flush();
    expect(tv.get()).toBe('c'); expect(document.activeElement).toBe(tabs[2]); expect(tabs.map((t) => t.tabIndex)).toEqual([-1, -1, 0]);
    tv.set('missing'); flush(); (document.activeElement as HTMLElement | null)?.blur();
    fireKey(t1.target.querySelector('[role="tablist"]')!, 'ArrowRight'); flush();
    expect(tv.get()).toBe('a');
    teardownUi();

    const ev = signal('');
    const t2 = mountUi(() => <Tabs label="Empty" bind:value={ev} tabs={[]} />);
    expect([fireKey(t2.target.querySelector('[role="tablist"]')!, 'ArrowRight').defaultPrevented, ev.get()]).toEqual([false, '']);
  });

  it('reactively swaps disabled+tip wrapper and sr-only description on the same keyed option value', () => {
    const opts = signal<SegmentedOption<'server' | 'webgpu' | 'cpu'>[]>([
      { value: 'server', label: 'Server' },
      { value: 'webgpu', label: 'WebGPU', disabled: true, tip: 'No WebGPU in this browser' },
      { value: 'cpu', label: 'CPU' },
    ]);
    const val = signal<'server' | 'webgpu' | 'cpu'>('server');
    const onchange = vi.fn();
    const view = mountUi(() => <Segmented label="Run on" bind:value={val} onchange={onchange} options={opts.get()} />);
    const radios = () => [...view.target.querySelectorAll<HTMLButtonElement>('button[role="radio"]')];

    const why1 = radios()[1]!.getAttribute('aria-describedby');
    expect(why1).toMatch(/-webgpu-why$/);
    expect([
      view.target.querySelector('.tip > button[role="radio"]') === radios()[1],
      radios()[1]!.disabled,
      document.getElementById(why1!)?.classList.contains('sr-only'),
      document.getElementById(why1!)?.textContent,
    ]).toEqual([true, true, true, 'No WebGPU in this browser']);

    // disabled+tip -> enabled on same key: .tip wrapper and sr-only removed, button clickable.
    opts.set([
      { value: 'server', label: 'Server' },
      { value: 'webgpu', label: 'WebGPU' },
      { value: 'cpu', label: 'CPU' },
    ]);
    flush();
    expect([
      view.target.querySelector('.tip'),
      view.target.querySelector('.sr-only'),
      radios()[1]!.disabled,
      radios()[1]!.hasAttribute('aria-describedby'),
    ]).toEqual([null, null, false, false]);
    radios()[1]!.click();
    flush();
    expect(val.get()).toBe('webgpu');
    expect(onchange).toHaveBeenCalledWith('webgpu');

    // enabled -> disabled+tip on same key: .tip wrapper and #uid-val-why sr-only description mounted.
    opts.set([
      { value: 'server', label: 'Server' },
      { value: 'webgpu', label: 'WebGPU', disabled: true, tip: 'GPU busy' },
      { value: 'cpu', label: 'CPU' },
    ]);
    flush();
    const why2 = radios()[1]!.getAttribute('aria-describedby');
    expect(why2).toMatch(/-webgpu-why$/);
    const desc2 = document.getElementById(why2!);
    expect([
      view.target.querySelector('.tip > button[role="radio"]') === radios()[1],
      radios()[1]!.disabled,
      desc2?.classList.contains('sr-only'),
      desc2?.textContent,
    ]).toEqual([true, true, true, 'GPU busy']);
  });
});

describe('rememberFocus, motion, and balancedGrid', () => {
  it('restores lost focus with fallback, respects prefers-reduced-motion, and computes orphan-free grid columns', () => {
    const opener = hostEl('button'), inside = hostEl('button'), elsewhere = hostEl('button');
    opener.focus();
    const restore1 = rememberFocus();
    inside.focus(); inside.remove(); restore1();
    expect(document.activeElement).toBe(opener);

    const restore2 = rememberFocus();
    elsewhere.focus(); restore2();
    expect(document.activeElement).toBe(elsewhere);

    const fallback = hostEl('button');
    for (const invalidate of [(op: HTMLButtonElement) => { op.disabled = true; }, (op: HTMLButtonElement) => op.remove(), (op: HTMLButtonElement) => { op.focus = () => {}; }]) {
      const op = hostEl('button'), inn = hostEl('button');
      op.focus(); const r = rememberFocus(() => fallback);
      inn.focus(); invalidate(op); inn.remove(); r();
      expect(document.activeElement).toBe(fallback);
    }

    const mm = (reduce: boolean) => vi.fn((q: string) => ({ matches: reduce && q.includes('reduce'), media: q }) as unknown as MediaQueryList);
    vi.stubGlobal('matchMedia', mm(false)); expect([reducedMotion(), motion(160)]).toEqual([false, 160]);
    vi.stubGlobal('matchMedia', mm(true)); expect([reducedMotion(), motion(160)]).toEqual([true, 0]);
    vi.stubGlobal('matchMedia', undefined); expect(motion(200)).toBe(200);

    for (let n = 1; n <= 12; n++)
      for (let max = 1; max <= 5; max++) {
        const c = balancedColumns(n, max);
        expect(c).toBeLessThanOrEqual(Math.max(1, max));
        if (c > 1) expect(n % c).not.toBe(1);
      }
    expect([[4, 3], [4, 4], [5, 3], [6, 3], [3, 2], [2, 5]].map(([n, m]) => balancedColumns(n!, m!))).toEqual([2, 4, 3, 3, 1, 2]);
    expect([fitColumns(1144, 280, 16), fitColumns(1200, 280, 16), fitColumns(200, 280, 16)]).toEqual([3, 4, 1]);
  });
});
