import { describe, expect, it } from 'vitest';
import { opt } from './entries.mjs';

describe('opt', () => {
  it('returns undefined when absent and the following value when present', () => {
    expect(opt(['--images', 'dir'], '--agent')).toBeUndefined();
    expect(opt(['--images', 'dir', '--agent', 'codex'], '--agent')).toBe('codex');
    expect(opt(['--epochs', '1', '--epochs', '5'], '--epochs')).toBe('5');
  });

  it('throws when a flag is present without a value instead of falling back', () => {
    expect(() => opt(['--images', 'dir', '--agent'], '--agent')).toThrow('--agent: missing value');
    expect(() => opt(['--epochs'], '--epochs')).toThrow('--epochs: missing value');
    expect(() => opt(['--count', '2', '--count'], '--count')).toThrow('--count: missing value');
  });
});
