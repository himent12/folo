// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { fromHTML } from '../../../framework/testing';
import Page, { type PageProps } from './Page';
import { mountShell, teardownShell } from './testHelpers.testing';

const text = (s: string) => () => fromHTML(`<span>${s}</span>`);
afterEach(teardownShell);

describe('Page header actions', () => {
  it('runs a `more` action from its wide button, and names the phone menu that holds it', () => {
    const onclick = vi.fn();
    const props = { title: 'folo-s-best', children: text('body'), actions: text('Try'), more: [{ label: 'Export', onclick }], moreLabel: 'More model actions' } as unknown as PageProps;
    const { target } = mountShell(() => <Page {...props} />);
    target.querySelector<HTMLButtonElement>('.more-wide button')!.click();
    expect(onclick).toHaveBeenCalledOnce();
    expect(target.querySelector('.more-phone button[aria-haspopup="menu"]')!.getAttribute('aria-label')).toBe('More model actions');
  });
});
