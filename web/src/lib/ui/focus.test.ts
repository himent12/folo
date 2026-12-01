// @vitest-environment happy-dom
import { afterEach, describe, expect, it } from 'vitest';
import { rememberFocus } from './focus';
import { hostEl, teardownUi } from './testHelpers.testing';

afterEach(teardownUi);

describe('rememberFocus', () => {
  it('returns focus to the opener when it was lost', () => {
    const opener = hostEl('button');
    const inside = hostEl('button');
    opener.focus();
    const restore = rememberFocus();
    inside.focus();
    inside.remove();
    restore();
    expect(document.activeElement).toBe(opener);
  });

  it('leaves focus alone when it already went somewhere real', () => {
    const opener = hostEl('button');
    const elsewhere = hostEl('button');
    opener.focus();
    const restore = rememberFocus();
    elsewhere.focus();
    restore();
    expect(document.activeElement).toBe(elsewhere);
  });

  it('uses fallback when the opener became disabled or disconnected before close', () => {
    const fallback = hostEl('button');
    for (const invalidate of [
      (op: HTMLButtonElement) => { op.disabled = true; },
      (op: HTMLButtonElement) => op.remove(),
      (op: HTMLButtonElement) => { op.focus = () => {}; },
    ]) {
      const opener = hostEl('button');
      const inside = hostEl('button');
      opener.focus();
      const restore = rememberFocus(() => fallback);
      inside.focus();
      invalidate(opener);
      inside.remove();
      restore();
      expect(document.activeElement).toBe(fallback);
    }
  });
});
