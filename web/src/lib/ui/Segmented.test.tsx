// @vitest-environment happy-dom
import { flush, signal } from 'fw';
import { afterEach, describe, expect, it } from 'vitest';
import Segmented from './Segmented';
import { fireKey, mountUi, teardownUi } from './testHelpers.testing';

afterEach(teardownUi);

const OPTS = [{ value: 'all', label: 'All' }, { value: 'a', label: 'A' }, { value: 'b', label: 'B' }];

describe('Segmented', () => {
  it('describes a disabled option by the reason it is off', () => {
    const { target } = mountUi(() => (
      <Segmented
        label="Run the model on"
        value="server"
        options={[
          { value: 'server', label: 'Server' },
          { value: 'webgpu', label: 'WebGPU', disabled: true, tip: 'No WebGPU in this browser' },
          { value: 'cpu', label: 'CPU' },
        ]}
      />
    ));
    const [server, webgpu, cpu] = [...target.querySelectorAll<HTMLButtonElement>('button[role="radio"]')];
    expect(webgpu!.disabled).toBe(true);
    expect(document.getElementById(webgpu!.getAttribute('aria-describedby')!)?.textContent).toBe('No WebGPU in this browser');
    expect(server!.hasAttribute('aria-describedby')).toBe(false);
    expect(cpu!.hasAttribute('aria-describedby')).toBe(false);
  });

  it('keeps the first enabled option tabbable and handles ArrowLeft cleanly when value matches no option', () => {
    const val = signal('missing');
    const { target } = mountUi(() => <Segmented label="Group" bind:value={val} options={OPTS} />);
    const radios = [...target.querySelectorAll<HTMLButtonElement>('button[role="radio"]')];
    expect(radios.map((r) => r.tabIndex)).toEqual([0, -1, -1]);
    fireKey(target.querySelector('[role="radiogroup"]')!, 'ArrowLeft');
    flush();
    expect(val.get()).toBe('b');
    expect(radios.map((r) => r.tabIndex)).toEqual([-1, -1, 0]);
  });

  it('advances from the focused radio button on ArrowRight even when value matches no option', () => {
    const val = signal('missing');
    const { target } = mountUi(() => <Segmented label="Group" bind:value={val} options={OPTS} />);
    const radios = [...target.querySelectorAll<HTMLButtonElement>('button[role="radio"]')];
    radios[0]!.focus();
    fireKey(radios[0]!, 'ArrowRight');
    flush();
    expect(val.get()).toBe('a');
    expect(document.activeElement).toBe(radios[1]);
  });

  it('ignores keyboard navigation and drops out of tab order when disabled', () => {
    const val = signal('a');
    let changes = 0;
    const { target } = mountUi(() => (
      <Segmented label="Group" disabled bind:value={val} onchange={() => changes++} options={[{ value: 'a', label: 'A' }, { value: 'b', label: 'B' }]} />
    ));
    const radios = [...target.querySelectorAll<HTMLButtonElement>('button[role="radio"]')];
    expect(radios.map((r) => r.tabIndex)).toEqual([-1, -1]);
    const group = target.querySelector<HTMLElement>('[role="radiogroup"]')!;
    group.focus();
    for (const key of ['ArrowRight', 'ArrowLeft', 'Home', 'End']) fireKey(group, key);
    flush();
    expect(val.get()).toBe('a');
    expect(changes).toBe(0);
  });
});
