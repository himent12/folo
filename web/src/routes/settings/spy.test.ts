import { describe, expect, it } from 'vitest';
import { sectionAt } from './spy';

const page = (scroll: number) =>
  [{ id: 'connection', top: 120 }, { id: 'appearance', top: 600 }, { id: 'system', top: 2400 }, { id: 'about', top: 4000 }].map((s) => ({ ...s, top: s.top - scroll }));

describe('sectionAt', () => {
  it('picks the last section at or above the chrome line without snapping on bottom-out', () => {
    expect(sectionAt(page(0), 120)).toBe('connection');
    expect(sectionAt(page(500), 120)).toBe('appearance');
    expect(sectionAt(page(2400), 120)).toBe('system');
    expect(sectionAt([], 120)).toBeUndefined();
  });
});
