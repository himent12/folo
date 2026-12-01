// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { focusRoute, holdRouteFocus, isNewPage, landOn, routeFocusTarget } from './routeFocus';
import { hostEl, onShellTeardown, teardownShell } from './testHelpers.testing';

afterEach(teardownShell);

function main(html: string): HTMLElement {
  const el = hostEl('main');
  el.tabIndex = -1;
  el.innerHTML = html;
  return el;
}

describe('route focus', () => {
  it('treats only a path change as a new page', () => {
    expect([isNewPage('/runs', '/runs/run_7d1e'), isNewPage('/runs', '/runs')]).toEqual([true, false]);
  });

  it("lands on the page's heading", () => {
    const m = main('<div class="page"><header><h1 tabindex="-1" data-route-focus>Runs</h1></header><button>Filter</button></div>');
    const h1 = m.querySelector('h1')!;
    expect(routeFocusTarget(m)).toBe(h1);
    expect(focusRoute(m)).toBe(h1);
    expect(document.activeElement).toBe(h1);
  });

  it('lands on the part the URL asks for (landOn), leaving the scroll where the page put it', () => {
    const m = main('<h1 tabindex="-1" data-route-focus>Settings</h1><section><h2 id="units-title" tabindex="-1">Units</h2></section>');
    const units = m.querySelector<HTMLElement>('#units-title')!;
    landOn(units);
    const scrollTo = vi.spyOn(window, 'scrollTo').mockImplementation(() => {});
    expect(focusRoute(m)).toBe(units);
    expect(document.activeElement).toBe(units);
    expect(scrollTo).not.toHaveBeenCalled();
    landOn(m.querySelector<HTMLElement>('h1')!);
    expect(units.hasAttribute('data-route-landing')).toBe(false);
  });

  it('falls back to the main region while the page has no heading yet', () => {
    const m = main('<div aria-busy="true">Loading run</div>');
    focusRoute(m);
    expect(document.activeElement).toBe(m);
  });

  it("moves to the loaded page's heading when the loading one is replaced", async () => {
    const m = main('<h1 tabindex="-1" data-route-focus>Model</h1>');
    onShellTeardown(holdRouteFocus(m));
    expect(document.activeElement?.textContent).toBe('Model');
    m.innerHTML = '<h1 tabindex="-1" data-route-focus>fasteners-n-best</h1>';
    await new Promise((r) => setTimeout(r, 0));
    expect(document.activeElement?.textContent).toBe('fasteners-n-best');
  });

  it('moves from the main region to the heading a loading page renders once loaded (shell F10)', async () => {
    const m = main('<div aria-busy="true">Loading run</div>');
    onShellTeardown(holdRouteFocus(m));
    expect(document.activeElement).toBe(m);
    m.innerHTML = '<div class="page"><h1 tabindex="-1" data-route-focus>shapes long</h1><button>Compare</button></div>';
    await new Promise((r) => setTimeout(r, 0));
    expect(document.activeElement?.textContent).toBe('shapes long');
  });

  it('leaves focus the user moved alone', async () => {
    const m = main('<h1 tabindex="-1" data-route-focus>Model</h1><button>Retry</button>');
    onShellTeardown(holdRouteFocus(m));
    const button = m.querySelector('button')!;
    button.focus();
    m.querySelector('h1')!.replaceWith(Object.assign(document.createElement('h1'), { textContent: 'loaded', tabIndex: -1 }));
    await new Promise((r) => setTimeout(r, 0));
    expect(document.activeElement).toBe(button);
  });
});
