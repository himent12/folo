// @vitest-environment happy-dom
import { signal } from 'fw';
import { afterEach, describe, expect, it } from 'vitest';
import { ApiError } from '$lib/api/client';
import { fromHTML } from '../../../framework/testing';
import Field from './Field.tsx';
import { describedBy } from './field';
import { undescribedFields } from './fieldA11y';
import Gate from './Gate';
import Input from './Input';
import { isOffline, OFFLINE_REASON } from './offline';
import Segmented from './Segmented';
import Select from './Select';
import Slider from './Slider';
import Switch from './Switch';
import { mountUi, teardownUi } from './testHelpers.testing';

afterEach(teardownUi);

function FieldsFixture(props: { error?: string | null }) {
  const error = () => props.error ?? null;
  const seg = signal('a');
  const sel = signal('a');
  const on = signal(false);
  const level = signal(0.5);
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

describe('invalid fields', () => {
  it('Field: the error carries a danger icon and is announced, so it is not red text alone', () => {
    const { target } = mountUi(() => <Field label="Epochs" for="epochs" error="Use 1 to 10000.">{() => fromHTML('<input id="epochs" />')}</Field>);
    const msg = target.querySelector('#epochs-error')!;
    expect(msg.getAttribute('role')).toBe('alert');
    expect(msg.textContent?.trim()).toBe('Use 1 to 10000.');
    expect(msg.querySelector('svg')?.getAttribute('aria-hidden')).toBe('true');
  });

  it('Segmented: invalid marks the radio group and links its message', () => {
    const { target } = mountUi(() => (
      <Segmented label="Split" value="a" options={[{ value: 'a', label: 'A' }, { value: 'b', label: 'B' }]} invalid={true} describedby="split-error" />
    ));
    const group = target.querySelector('[role="radiogroup"]')!;
    expect(group.getAttribute('aria-invalid')).toBe('true');
    expect(group.getAttribute('aria-describedby')).toBe('split-error');
  });
});

describe('a Field describes its control (the visible hint is the accessible description)', () => {
  it('forwards the hint id to every shared control, with no wiring by the caller', () => {
    const { target } = mountUi(() => <FieldsFixture />);
    expect(undescribedFields(target)).toEqual([]);
    const d = (sel: string) => target.querySelector(sel)!.getAttribute('aria-describedby');
    expect(d('#f-input')).toBe('extra f-input-hint');
    expect(d('#f-seg')).toBe('f-seg-hint');
    expect(d('#f-select')).toBe('f-select-hint');
    expect(d('#f-switch')).toBe('f-switch-desc f-switch-hint');
    expect(target.querySelector('#f-switch')!.getAttribute('aria-labelledby')).toBe('f-switch-label');
    const mode = target.querySelectorAll('[role="radiogroup"]')[1]!.getAttribute('aria-describedby')!;
    expect(document.getElementById(mode)?.textContent).toBe('Without an id of its own.');
  });

  it('forwards the error instead while there is one, and marks the control invalid', () => {
    const { target } = mountUi(() => <FieldsFixture error="Pick one." />);
    expect(undescribedFields(target)).toEqual([]);
    expect(target.querySelector('#f-input')!.getAttribute('aria-describedby')).toBe('extra f-input-error');
    for (const sel of ['#f-input', '#f-seg', '#f-select']) expect(target.querySelector(sel)!.getAttribute('aria-invalid')).toBe('true');
  });

  it('the guard names a hint no control is described by', () => {
    const { target } = mountUi(() => <Field label="Seed" for="seed" hint="Any whole number.">{() => fromHTML('<input id="seed" />')}</Field>);
    expect(undescribedFields(target)).toEqual(['Seed: its input is not described by #seed-hint']);
  });

  it('describedBy: each id once, empty parts dropped, nothing when none', () => {
    expect(describedBy('a b', undefined, 'b', false, '', 'c')).toBe('a b c');
    expect(describedBy(undefined, null)).toBeUndefined();
  });
});

describe('disabled with a reason', () => {
  it('Gate: the reason is the control’s accessible description while set', () => {
    const { target } = mountUi(() => (
      <Gate reason={OFFLINE_REASON}>{(why: () => string | undefined) => fromHTML(`<button disabled aria-describedby="${why() ?? ''}">Add dataset</button>`)}</Gate>
    ));
    const id = target.querySelector('button')!.getAttribute('aria-describedby')!;
    expect(id).not.toBe('');
    expect(document.getElementById(id)?.textContent).toBe('Server offline');
  });

  it('Gate: no reason, no description', () => {
    const { target } = mountUi(() => <Gate reason={null}>{(why: () => string | undefined) => fromHTML(`<button data-why="${why() ?? 'none'}">Add</button>`)}</Gate>);
    expect(target.querySelector('button')!.dataset.why).toBe('none');
    expect(target.querySelector('.sr-only')).toBeNull();
  });

  it('isOffline: only a request nothing answered', () => {
    expect(isOffline(new ApiError(0, 'network', 'Cannot reach the FOLO server.'))).toBe(true);
    expect(isOffline(new ApiError(500, 'internal', 'boom'))).toBe(false);
    expect(isOffline(new Error('x'))).toBe(false);
    expect(isOffline(undefined)).toBe(false);
  });
});
