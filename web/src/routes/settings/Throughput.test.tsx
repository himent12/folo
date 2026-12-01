// @vitest-environment happy-dom
import { flush as flushSync } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { TrainConfig } from '$lib/api/types';
import { toast } from '$lib/ui/toast';
import Settings from '../Settings';
import Throughput from './Throughput';
import { deferred, text, until, useSettingsDom } from './testHelpers';

const env = useSettingsDom();
const rows = () => [...env.target.querySelectorAll('.tp-row')].map(text);
const cells = () => {
  const heads = [...env.target.querySelectorAll('#throughput thead th')].map((th) => th.textContent!.trim());
  return [...env.target.querySelectorAll('.tp-row')].map((r) => Object.fromEntries([...r.querySelectorAll('td')].map((td, i) => [heads[i], text(td)])));
};
const tab = (name: string) => [...env.target.querySelectorAll<HTMLElement>('#throughput [role="radio"]')].find((b) => b.textContent?.startsWith(name))!;
const measureBtn = () => [...env.target.querySelectorAll<HTMLButtonElement>('button')].find((b) => /Measure now|Measuring/.test(b.textContent ?? ''));

async function mountBench(api = new MockApi('normal', 0), benchmark = true) {
  hub.api = api;
  env.mount(() => <Throughput benchmark={benchmark} />);
  await until(() => env.target.querySelector('.tp-row'), 'rows');
  return api;
}

describe('Settings › Throughput', () => {
  it('lists measured rows as a table, Training or Inference, with spread, samples, age, and other-adapter note', async () => {
    await mountBench();
    expect([...env.target.querySelectorAll('#throughput thead th')].map((th) => th.textContent?.trim())).toEqual([
      'Device', 'Architecture', 'Image size', 'Batch', 'Precision', 'img/s', 'Range', 'Source', 'Updated',
    ]);
    expect([tab('Training').textContent, tab('Inference').textContent, rows().length]).toEqual(['Training3', 'Inference2', 3]);
    expect(cells()[0]).toMatchObject({ Device: 'GPU 0', Architecture: 'folo-n', 'Image size': '640 px', Batch: '16', Precision: 'f32', 'img/s': '212', Range: '205–220', Source: 'Measured · 99 samples' });
    expect(cells()[0]!.Updated).toMatch(/^\d+m ago$/);

    tab('Inference').click();
    flushSync();
    expect(rows()).toHaveLength(2);
    expect([...env.target.querySelectorAll('#throughput thead th')].map((th) => th.textContent?.trim())).toContain('Latency');
    const other = [...env.target.querySelectorAll<HTMLElement>('.tp-row')].find((r) => r.textContent?.includes('RTX 3060'))!;
    expect(other.classList.contains('other')).toBe(true);
    expect(other.textContent).toMatch(/Measured on RTX 3060 · \d+ samples?( \(probes\))? · not used here/);
    expect(other.querySelector('[title]')?.getAttribute('title')).toContain('Measured on another GPU (RTX 3060), so not used for this one');
  });

  it('keeps a two-line list on phones, the switch choosing which', async () => {
    env.setWidth(390);
    await mountBench();
    expect([env.target.querySelector('#throughput table'), rows().length]).toEqual([null, 3]);
    expect(rows()[0]).toMatch(/^folo-n 640 px · batch 16 · f32 99 samples · \d+m ago 212 img\/s 205–220$/);
    tab('Inference').click();
    flushSync();
    expect(rows()).toHaveLength(2);
    expect(rows().find((r) => r.includes('RTX 3060'))).toContain('measured on another GPU');
  });

  it('measures on demand: busy while it runs, then the probe row is new', async () => {
    const api = new MockApi('normal', 0);
    const gate = deferred();
    const real = api.benchmark.bind(api);
    vi.spyOn(api, 'benchmark').mockImplementation(async (b) => { await gate.promise; return real(b); });
    await mountBench(api);
    measureBtn()!.click();
    flushSync();
    expect([measureBtn()!.getAttribute('aria-busy'), !!env.target.querySelector('.tp-status[role="status"]')]).toEqual(['true', true]);
    gate.resolve();
    await until(() => rows().length === 4, 'probe row');
    expect(env.target.querySelector('.tp-status')).toBeNull();
    expect(cells()[0]).toMatchObject({ Architecture: 'folo-n', 'Image size': '320 px', Batch: '16', Precision: 'f32', Source: 'Measured · 1 sample (a probe)' });
    expect(tab('Inference').textContent).toBe('Inference3');
  });

  it('says why it cannot measure while a run is training', async () => {
    const api = new MockApi('normal', 0);
    await api.createRun({ ...((await api.runs())[0]!.config as TrainConfig), name: 'busy' });
    await mountBench(api);
    measureBtn()!.click();
    const err = await until(() => env.target.querySelector('.tp-status.err'), 'error');
    expect([err.getAttribute('role'), err.textContent?.includes('busy')]).toEqual(['alert', true]);
  });

  it('has no Measure now without the benchmark feature', async () => {
    await mountBench(new MockApi('normal', 0), false);
    expect(measureBtn()).toBeUndefined();
  });

  it('is absent from Settings on a server without the throughput feature', async () => {
    hub.api = new MockApi('no-throughput', 0);
    env.mount(() => <Settings />);
    await until(() => env.target.querySelector('#system .cap'), 'System panel');
    expect(env.target.querySelector('#throughput')).toBeNull();
    hub.api = new MockApi('normal', 0);
    env.mount(() => <Settings />);
    await until(() => env.target.querySelector('#throughput .tp-row'), 'Throughput panel');
  });

  it('ignores a stale benchmark completion after epoch change and disables Measure now while connecting', async () => {
    const api = new MockApi('normal', 0);
    const tpSpy = vi.spyOn(api, 'throughput');
    const gate1 = deferred();
    const real = api.benchmark.bind(api);
    const spy = vi.spyOn(api, 'benchmark').mockImplementationOnce(async (b) => { await gate1.promise; return real(b); });
    await mountBench(api);
    measureBtn()!.click();
    flushSync();
    expect(measureBtn()!.getAttribute('aria-busy')).toBe('true');

    hub.epoch++;
    flushSync();
    expect(measureBtn()!.getAttribute('aria-busy')).toBeNull();
    await tpSpy.mock.results.at(-1)!.value;
    flushSync();
    const tpAfterEpoch = tpSpy.mock.calls.length;

    gate1.resolve();
    await spy.mock.results[0]!.value;
    await new Promise((r) => setTimeout(r, 0));
    flushSync();
    expect(tpSpy).toHaveBeenCalledTimes(tpAfterEpoch);
    expect(toast.items).toEqual([]);

    const gate2 = deferred();
    spy.mockImplementationOnce(async (b) => { await gate2.promise; return real(b); });
    measureBtn()!.click();
    flushSync();
    expect(measureBtn()!.getAttribute('aria-busy')).toBe('true');

    const tpBeforeConnect = tpSpy.mock.calls.length;
    hub.mode = 'connecting';
    flushSync();
    expect([measureBtn()!.disabled, measureBtn()!.getAttribute('aria-busy')]).toEqual([true, null]);
    measureBtn()!.click();
    expect(spy).toHaveBeenCalledTimes(2);
    gate2.resolve();
    await spy.mock.results[1]!.value;
    await new Promise((r) => setTimeout(r, 0));
    flushSync();
    expect(tpSpy).toHaveBeenCalledTimes(tpBeforeConnect);
    expect(toast.items).toEqual([]);
  });
});
