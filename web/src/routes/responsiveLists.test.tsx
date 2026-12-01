// @vitest-environment happy-dom
// Verifies that list screens mount only ONE responsive DOM tree (desktop table/cards OR phone rows),
// swap cleanly on live resize, keep empty states on phones, avoid phone mosaic fetches, and support phone sort.
import { afterEach, describe, expect, it, vi } from 'vitest';
import { MockApi } from '$lib/api/mock';
import { router } from '$lib/router';
import Benchmarks from './Benchmarks';
import Datasets from './Datasets';
import LabelJobs from './LabelJobs';
import Models from './Models';
import Runs from './Runs';
import {
  chooseOpt,
  click,
  openRoute,
  q,
  qa,
  resetSubcase,
  stubMatchMedia,
  teardownRoute,
  until,
} from './routeTestHarness.testing';

afterEach(teardownRoute);

const SCREENS: [string, () => JSX.Element, string, string, string][] = [
  ['Runs', () => <Runs />, '/runs', 'table.runs tbody tr[data-row]', 'ul.rows li'],
  ['Models', () => <Models />, '/models', 'table.models tbody tr[data-row]', 'div.rows section li'],
  ['Datasets', () => <Datasets />, '/datasets', 'ul.cards > li.card', '.phone-list ul.rows li.m-row'],
  ['Benchmarks', () => <Benchmarks />, '/benchmarks', 'table.benches tbody tr[data-row]', 'ul.rows li'],
  ['LabelJobs', () => <LabelJobs />, '/datasets/label', 'table.jobs tbody tr[data-row]', 'ul.rows li.m-row'],
];

describe('single-DOM responsive lists', () => {
  it.each(SCREENS)('%s mounts only desktop OR phone DOM, swaps on resize, and preserves empty state on phone', async (name, renderPage, path, desktopSel, phoneSel) => {
    const media = stubMatchMedia(false);
    const { target } = openRoute(path, renderPage, { api: 'normal', syncHistory: false });
    await until(() => q(desktopSel, target), `${name} desktop`);
    expect(qa(desktopSel, target).length).toBeGreaterThan(0);
    expect(q(phoneSel, target)).toBeNull();

    media.setPhone(true);
    await until(() => q(phoneSel, target), `${name} phone`);
    expect(q(desktopSel, target)).toBeNull();
    expect(qa(phoneSel, target).length).toBeGreaterThan(0);

    media.setPhone(false);
    await until(() => q(desktopSel, target), `${name} desktop restored`);
    expect(q(phoneSel, target)).toBeNull();

    media.setPhone(true);
    const { target: tEmpty } = openRoute(path, renderPage, { api: 'empty', syncHistory: false });
    await until(() => q('.empty, .state', tEmpty), `${name} phone empty`);
    expect([q(phoneSel, tEmpty), q(desktopSel, tEmpty)]).toEqual([null, null]);
  });

  it('Models swaps Segmented vs Group Select, Datasets skips phone mosaics, and Benchmarks supports phone sort + dir toggle', async () => {
    // Models desktop Segmented vs phone select.
    const media = stubMatchMedia(false);
    const { target: tMod } = openRoute('/models', () => <Models />, { api: 'normal', syncHistory: false });
    await until(() => q('table.models tbody tr[data-row]', tMod), 'models desktop');
    expect([Boolean(q('.lt-filter .seg', tMod)), q('.lt-filter .ds-pick', tMod)]).toEqual([true, null]);
    media.setPhone(true);
    await until(() => q('.lt-filter .ds-pick select', tMod), 'models phone picker');
    expect(q('.lt-filter .seg', tMod)).toBeNull();

    // Datasets on phone avoids mosaic datasetImages calls.
    resetSubcase();
    stubMatchMedia(true);
    vi.stubGlobal('IntersectionObserver', undefined);
    const api = new MockApi('normal', 0);
    const imagesSpy = vi.spyOn(api, 'datasetImages');
    const { target: tDs } = openRoute('/datasets', () => <Datasets />, { api, syncHistory: false });
    await until(() => qa('.phone-list ul.rows li.m-row', tDs).length > 0, 'phone dataset rows');
    expect(q('ul.cards', tDs)).toBeNull();
    expect(imagesSpy).not.toHaveBeenCalled();

    // Benchmarks phone-only sort select + direction toggle.
    resetSubcase();
    const bMedia = stubMatchMedia(false);
    const { target: tB } = openRoute('/benchmarks', () => <Benchmarks />, { api: 'normal', syncHistory: false });
    await until(() => q('table.benches tbody tr[data-row]', tB), 'benchmarks desktop');
    expect(q('#benches-sort', tB)).toBeNull();

    bMedia.setPhone(true);
    const select = await until(() => q<HTMLSelectElement>('#benches-sort', tB), 'phone sort');
    const dirBtn = q<HTMLButtonElement>('.lt-sort button', tB)!;
    const rowNames = () => qa('ul.rows li .name', tB).map((el) => el.textContent?.trim());

    chooseOpt(select, 'images');
    expect([router.route.query.get('sort'), router.route.query.get('dir')]).toEqual(['images', 'desc']);
    const descOrder = rowNames();
    expect(descOrder.length).toBeGreaterThan(1);

    click(dirBtn);
    expect(router.route.query.get('dir')).toBe('asc');
    const ascOrder = rowNames();
    expect(ascOrder).not.toEqual(descOrder);
    expect(ascOrder[ascOrder.length - 1]).toBe(descOrder[0]);
  });
});
