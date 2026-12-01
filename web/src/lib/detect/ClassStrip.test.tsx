// @vitest-environment happy-dom
import { flush as flushSync } from 'fw';
import { afterEach, describe, expect, it } from 'vitest';
import { render } from '../../../framework/testing';
import ClassStrip from './ClassStrip';

const cleanups: (() => void)[] = [];
afterEach(() => {
  while (cleanups.length) {
    try { cleanups.pop()!(); } catch { /* keep draining */ }
  }
});

describe('ClassStrip', () => {
  it('is one disclosure that opens a name / count / share breakdown, with no native titles', () => {
    const target = document.createElement('div');
    document.body.appendChild(target);
    const view = render(() => <ClassStrip counts={[300, 0, 100, 600]} classes={['bolt', 'nut', 'washer', 'screw']} />, target);
    cleanups.push(() => target.remove(), () => view.unmount());
    flushSync();
    const buttons = target.querySelectorAll('button');
    expect(buttons).toHaveLength(1);
    const b = buttons[0]!;
    expect(b.getAttribute('aria-expanded')).toBe('false');
    expect(target.querySelector('[title]')).toBeNull();
    b.click();
    flushSync();
    expect(b.getAttribute('aria-expanded')).toBe('true');
    const pop = document.getElementById(b.getAttribute('aria-controls')!)!;
    const rows = [...pop.querySelectorAll('[role=listitem]')].map((r) => r.textContent!.replace(/\s+/g, ' ').trim());
    expect(rows).toEqual(['screw 600 60%', 'bolt 300 30%', 'washer 100 10%']);
  });
});
