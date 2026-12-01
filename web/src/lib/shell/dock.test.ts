// @vitest-environment happy-dom
import { afterEach, describe, expect, it } from 'vitest';
import { dock, holdDock } from './dock';
import { hostEl, onShellTeardown, teardownShell } from './testHelpers.testing';

const docked = () => document.documentElement.hasAttribute('data-dock');
afterEach(teardownShell);

describe('dock', () => {
  it('marks the root while a dock is held; holds nest, and each releases once however often it is called', () => {
    expect(docked()).toBe(false);
    const a = holdDock(), b = holdDock();
    onShellTeardown(() => { a(); b(); });
    expect(docked()).toBe(true);
    a(); a(); expect(docked()).toBe(true);
    b(); expect(docked()).toBe(false);
  });

  it('use:dock holds while the element is mounted and clears its published height after', () => {
    const action = dock(hostEl('div'));
    onShellTeardown(() => action.destroy());
    expect(docked()).toBe(true);
    expect(document.documentElement.style.getPropertyValue('--dock-h')).toMatch(/px$/);
    action.destroy();
    expect(docked()).toBe(false);
    expect(document.documentElement.style.getPropertyValue('--dock-h')).toBe('');
  });
});
