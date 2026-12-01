// @vitest-environment happy-dom
// RobustnessSection: fallback selection and keyboard navigation safety when chosen cell disappears or rows update.
import { flush, signal } from 'fw';
import { describe, expect, it } from 'vitest';
import type { BenchResult } from '$lib/api/types';
import { makeBenchFixture, makeEntryFixture, makeResultFixture, pressKey, useBenchDom } from '../testHelpers';
import RobustnessSection from './RobustnessSection';

const env = useBenchDom();
const entry = makeEntryFixture({ id: 'be_1', name: 'e1' });
const bench = makeBenchFixture({ id: 'bn_1', name: 'Test', classes: ['box'], plan: { conditions: [{ condition: 'haze', severities: [1, 3], weight: 1 }] } });
const BOTH = [{ condition: 'haze', severities: [1, 3] }, { condition: 'blur', severities: [2, 4] }];
const HAZE_ONLY = [{ condition: 'haze', severities: [1, 3] }];

function mountRobustness() {
  const res = signal<BenchResult>(makeResultFixture(BOTH, entry));
  env.mount(() => <RobustnessSection result={res.get()} entry={entry} bench={bench} catalog={undefined} />);
  const blur4 = [...env.target.querySelectorAll<HTMLButtonElement>('button.cell')].find((b) => b.getAttribute('aria-label')?.startsWith('blur, severity 4'))!;
  blur4.focus();
  blur4.click();
  flush();
  return { res, blur4 };
}

describe('RobustnessSection', () => {
  it('restores focus to a valid fallback cell when the focused cell vanishes and keeps ArrowRight working on activeElement', () => {
    const { res, blur4 } = mountRobustness();
    expect(blur4.tabIndex).toBe(0);
    expect(document.activeElement).toBe(blur4);

    res.set(makeResultFixture(HAZE_ONLY, entry));
    flush();
    const activeCells = [...env.target.querySelectorAll<HTMLButtonElement>('button.cell[tabindex="0"]')];
    expect(activeCells).toHaveLength(1);
    expect(activeCells[0]!.getAttribute('aria-label')).toContain('haze');
    expect(document.activeElement).toBe(activeCells[0]);

    expect(() => pressKey(document.activeElement!, 'ArrowRight')).not.toThrow();
    expect(env.target.querySelector<HTMLButtonElement>('button.cell[tabindex="0"]')?.getAttribute('aria-label')).toContain('haze, severity 3');
  });

  it('does not steal focus into the table when rows update while focus is outside the table', () => {
    const outside = document.createElement('button');
    outside.textContent = 'outside';
    env.target.appendChild(outside);
    const { res } = mountRobustness();
    outside.focus();
    expect(document.activeElement).toBe(outside);

    res.set(makeResultFixture(HAZE_ONLY, entry));
    flush();
    expect(document.activeElement).toBe(outside);
  });
});
