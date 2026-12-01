// @vitest-environment happy-dom
import { afterEach, describe, expect, it } from 'vitest';
import Note from './Note';
import { hostEl, mountUi, teardownUi } from './testHelpers.testing';

afterEach(teardownUi);

describe('Note', () => {
  it('follows its value after a real, breakable space', () => {
    const target = hostEl('span');
    target.append('0.000833');
    mountUi(() => <Note text="(requested 0.01)" fact />, target);
    expect(target.textContent).toBe('0.000833 (requested 0.01)');
  });
});
