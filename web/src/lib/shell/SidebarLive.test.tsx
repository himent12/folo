// @vitest-environment happy-dom
// SidebarLive: active run row, epoch/ETA accessible name, and server-switch live-region isolation.
import { flush } from 'fw';
import { afterEach, describe, expect, it } from 'vitest';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Run } from '$lib/api/types';
import SidebarLive from './SidebarLive';
import { watched } from './runList';
import { mountShell, saveHub, teardownShell } from './testHelpers.testing';

afterEach(teardownShell);

describe('SidebarLive', () => {
  it('shows the name and percent, and names "epoch 1 of 5" with the time left held back until the first epoch is done', async () => {
    const [any] = await new MockApi('normal', 0).runs();
    const run = { ...any!, status: 'running', epoch: 1, epochs: 5, steps_per_epoch: 20, step: 7, eta_s: 240, best: null, cloud: undefined } as Run;
    watched.runs = [run];
    const { target } = mountShell(() => <SidebarLive collapsed={false} />);
    const row = () => target.querySelector<HTMLAnchorElement>('a.live-run')!;
    expect(row().querySelector('.name')!.textContent).toBe(run.name);
    expect(row().querySelector('.pct')!.textContent).toMatch(/^\d+%$/);
    expect(row().textContent).not.toContain('Epoch');
    expect(row().getAttribute('aria-label')).toContain('epoch 1 of 5');
    expect(row().getAttribute('aria-label')).toContain('estimating time left…');
    expect(row().getAttribute('aria-label')).not.toContain('4m left');

    watched.runs = [{ ...run, epoch: 2, step: 21, eta_s: 180 }]; flush();
    expect(row().getAttribute('aria-label')).toContain('epoch 2 of 5');
    expect(row().getAttribute('aria-label')).toContain('3m left');
    expect(row().getAttribute('href')).toBe(`#/runs/${run.id}`);
  });

  it('says nothing of the run training on a server just switched to: it did not start then (review R4)', async () => {
    saveHub();
    const [any] = await new MockApi('normal', 0).runs();
    const run = (id: string) => ({ ...any!, id, name: id, status: 'running', cloud: undefined }) as Run;
    watched.runs = [run('on-a')];
    const { target } = mountShell(() => <SidebarLive collapsed={false} />);
    const said = () => target.querySelector('[aria-live]')!.textContent;
    expect(target.textContent).toContain('on-a');

    hub.epoch++; flush();
    expect(target.querySelector('.live-run')).toBeNull();
    watched.runs = [run('on-b')]; flush();
    expect([target.textContent?.includes('on-b'), said()]).toEqual([true, '']);
    watched.runs = [run('next-on-b')]; flush();
    expect(said()).toBe('next-on-b started training');
  });
});
