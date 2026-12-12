// @vitest-environment happy-dom
// New run › Run on (docs/CLOUD.md): this machine or a cloud connection; choosing one reveals its GPU and Stop after,
// the Summary says where and what it costs, and the config carries `compute` only then and only with the feature.
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/index';
import { MockApi, type Scenario } from '$lib/api/mock';
import { RTX_4090 } from '$lib/api/mock/cloud';
import type { TrainConfig } from '$lib/api/types';
import {
  chooseOpt,
  openRunNew,
  q,
  qa,
  submitForm,
  teardownRoute,
  textOf,
  typeIn,
  unmountViews,
  until,
} from './routeTestHarness.testing';

afterEach(teardownRoute);

const open = (scenario: Scenario, query = '', api?: MockApi) =>
  openRunNew({ scenario, query, api, waitFor: 'dataset', clearSession: true, stubRouterGo: true });

const summary = (t: HTMLElement, label: string) =>
  textOf(qa('.summary dt', t).find((d) => textOf(d) === label)?.nextElementSibling);

async function onRunPod(t: HTMLElement) {
  await until(() => q('select#runon option[value="cc_4d2a"]', t), 'the connection');
  chooseOpt(q<HTMLSelectElement>('select#runon', t)!, 'cc_4d2a');
  await until(() => q('#offer-hint .price', t), 'the preselected GPU');
  await until(() => q('.summary .cost-note', t), 'the cost');
}

async function start(api: MockApi, t: HTMLElement): Promise<TrainConfig> {
  const create = vi.spyOn(api, 'createRun');
  await submitForm(t);
  await until(() => create.mock.calls.length, 'the request');
  return create.mock.calls[0]![0];
}

describe('New run › Run on', () => {
  it('has no Run on and sends no compute on a server without the cloud feature', async () => {
    const { api, target } = await open('cloud-off');
    await until(() => q('select#device', target), 'the device');
    expect(q('select#runon', target)).toBeNull();
    expect(await start(api, target)).not.toHaveProperty('compute');
  });

  it('offers only this machine without a connection, and says where to connect one', async () => {
    const { api, target } = await open('cloud-none');
    const link = await until(() => q('#runon-hint a', target), 'the hint');
    expect(link.getAttribute('href')).toBe('#/settings?section=cloud');
    expect(qa('select#runon option', target).map(textOf)).toEqual(['This machine']);
    expect(q('select#offer', target)).toBeNull();
    const config = await start(api, target);
    expect(config).not.toHaveProperty('compute');
    expect(config.device).toBe('auto');
  });

  it('lists a connection whose check failed as off, its error the reason', async () => {
    const { target } = await open('cloud-trouble');
    const opt = await until(() => q<HTMLOptionElement>('select#runon option[value="cc_4d2a"]', target), 'the connection');
    expect(opt.disabled).toBe(true);
    expect(textOf(opt)).toContain('RunPod rejected this API key');
  });

  it('reveals the GPU and Stop after for a connection, the device a fact, and sends compute', async () => {
    const { api, target } = await open('normal');
    expect(q('select#offer', target)).toBeNull();
    await onRunPod(target);
    const offer = q<HTMLSelectElement>('select#offer', target)!;
    expect(offer.value).toBe('NVIDIA RTX A4000@community');
    expect(q<HTMLOptionElement>('option[value="NVIDIA A100 80GB PCIe@secure"]', offer)!.disabled).toBe(true);
    expect(q('select#device', target)).toBeNull();
    const hours = q<HTMLInputElement>('input#hours', target)!;
    expect(Number(hours.value)).toBeGreaterThanOrEqual(1);
    const runsOn = qa('.summary .rv', target).find((r) => textOf(q('.rv-k', r)) === 'Runs on');
    expect(textOf(q('.rv-v', runsOn!))).toBe('RunPod · RTX A4000');
    expect(summary(target, 'Est. cost')).toMatch(/^\$\d+\.\d\d–\$\d+\.\d\d$/);
    expect(textOf(target)).toContain('Billing can continue until release is confirmed.');
    expect(summary(target, 'Est. at limit')).toBe(`$${(0.17 * Number(hours.value)).toFixed(2)} at ${hours.value} h`);
    const config = await start(api, target);
    expect(config.compute).toEqual({ connection_id: 'cc_4d2a', offer_id: 'NVIDIA RTX A4000@community', max_hours: Number(hours.value) });
    expect(config.device).toBe('auto');
  });

  it('keeps a time limit set by hand, and refuses one out of range at its field', async () => {
    const { target } = await open('normal');
    await onRunPod(target);
    const hours = q<HTMLInputElement>('input#hours', target)!;
    typeIn(hours, '1000');
    expect(textOf(await until(() => q('#hours-error', target), 'the error'))).toBe('From 0.25 to 720 hours.');
    expect(q<HTMLButtonElement>('.start button[type="submit"]', target)!.disabled).toBe(true);
    for (const v of ['1000', '-3', '0', '']) {
      typeIn(hours, v);
      expect(summary(target, 'Est. at limit')).toBe('');
      expect(summary(target, 'Est. time')).not.toBe('Estimating…');
      expect(summary(target, 'Est. cost')).toMatch(/^\$\d+\.\d\d–\$\d+\.\d\d$/);
    }
  });

  it('routes server refusals to the matching control (#offer-error, #runon-error, #hours-error)', async () => {
    const { api, target } = await open('normal');
    await onRunPod(target);
    const offers = vi.spyOn(api, 'cloudOffers');
    vi.spyOn(api, 'createRun').mockRejectedValueOnce(new ApiError(409, 'cloud_refused', 'RunPod has no RTX A4000 available right now', 'Pick another GPU.'));
    await submitForm(target);
    expect(textOf(await until(() => q('#offer-error', target), 'the GPU error'))).toBe('RunPod has no RTX A4000 available right now.');
    await until(() => offers.mock.calls.length, 'the offers read again');
    chooseOpt(q<HTMLSelectElement>('select#offer', target)!, RTX_4090.id);
    await until(() => !q('#offer-error', target), 'the error gone');

    vi.spyOn(api, 'createRun').mockRejectedValueOnce(new ApiError(404, 'connection_not_found', "no cloud connection 'cc_4d2a'"));
    await submitForm(target);
    expect(textOf(await until(() => q('#runon-error', target), 'the Run on error'))).toBe("No cloud connection 'cc_4d2a'.");

    const { api: api2, target: t2 } = await open('normal');
    await onRunPod(t2);
    vi.spyOn(api2, 'createRun').mockRejectedValueOnce(new ApiError(400, 'invalid_config', '`compute.max_hours` must be from 0.25 to 720 hours, not 3'));
    await submitForm(t2);
    expect(textOf(await until(() => q('#hours-error', t2), 'the error'))).toBe('compute.max_hours must be from 0.25 to 720 hours, not 3.');
  });

  it('copies a cloud run with its connection, GPU and limit; one whose GPU is gone trains here, saying why', async () => {
    const { target } = await open('normal', '?from=run_c3d5');
    await until(() => q<HTMLSelectElement>('select#offer', target)?.value === RTX_4090.id, 'the copied GPU');
    expect([q<HTMLSelectElement>('select#runon', target)!.value, q<HTMLInputElement>('input#hours', target)!.value]).toEqual(['cc_4d2a', '2']);
    unmountViews();

    const api = new MockApi('normal', 0);
    const real = api.cloudOffers.bind(api);
    vi.spyOn(api, 'cloudOffers').mockImplementation(async (...a) => {
      const list = await real(...a);
      return { ...list, offers: list.offers.filter((o) => o.id !== RTX_4090.id) };
    });
    const { target: t2 } = await openRunNew({ api, query: '?from=run_c3d5', waitFor: 'none', clearSession: true, stubRouterGo: true });
    await until(() => q('#runon-hint', t2)?.textContent?.includes('no longer offers'), 'the note');
    expect([q<HTMLSelectElement>('select#runon', t2)!.value, q('select#offer', t2)]).toEqual(['local', null]);
  });
});
