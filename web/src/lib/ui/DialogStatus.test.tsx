// @vitest-environment happy-dom
import { flush } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import DialogStatusRegion from './DialogStatus';
import { DialogStatus } from './feedback';
import { mountUi, teardownUi } from './testHelpers.testing';

afterEach(teardownUi);

describe('DialogStatus', () => {
  it('clears a notice that replaced one of another tone without reading the cleared notice', () => {
    const errors: unknown[] = [];
    vi.spyOn(console, 'error').mockImplementation((...a) => void errors.push(a));
    const status = new DialogStatus();
    const { target } = mountUi(() => <DialogStatusRegion status={status} />);
    for (const show of [() => status.error(new Error('disk on fire'), 'Could not remove'), () => status.success('Done')]) {
      show();
      flush();
      status.error(new Error('again'), 'Could not remove');
      flush();
      expect(target.querySelector('[role=alert] [data-notice]')?.textContent).toContain('again');
      expect(() => { status.clear(); flush(); }).not.toThrow();
      expect(target.querySelector('[data-notice]')).toBeNull();
    }
    expect(errors).toEqual([]);
  });

  it('sets a command in the detail as code', () => {
    const status = new DialogStatus();
    const { target } = mountUi(() => <DialogStatusRegion status={status} />);
    status.error(new Error('unused'), 'Claude Code could not label it again');
    status.show('error', 'Claude Code could not label it again', '`claude` printed no result. Run `claude -p hi` in a terminal.');
    flush();
    const detail = target.querySelector('.detail')!;
    expect(detail.textContent).toBe('claude printed no result. Run claude -p hi in a terminal.');
    expect([...detail.querySelectorAll('code')].map((x) => x.textContent)).toEqual(['claude', 'claude -p hi']);
  });
});
