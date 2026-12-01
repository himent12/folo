import { describe, expect, it } from 'vitest';
import { signal } from 'fw';
import { hashUrl, parse, router, section, type RouteName } from './router';

describe('router.parse', () => {
  it('maps routes, static segments, trailing slashes, queries, and invalid/unknown hashes', () => {
    const cases: [string, Partial<{ name: RouteName; path: string; params: Record<string, string> }>][] = [
      ['', { name: 'overview', path: '/' }],
      ['#/', { name: 'overview', path: '/' }],
      ['#', { name: 'overview', path: '/' }],
      ['#?tab=1', { name: 'overview', path: '/' }],
      ['#//', { name: 'overview', path: '/' }],
      ['#///', { name: 'overview', path: '/' }],
      ['#//?x=1', { name: 'overview', path: '/' }],
      ['#/runs/run%207d1e', { name: 'run', params: { id: 'run 7d1e' } }],
      ['#/runs/new', { name: 'run-new' }],
      ['#/runs/compare?ids=a,b', { name: 'run-compare' }],
      ['#/datasets/label', { name: 'label-jobs' }],
      ['#/datasets/label/lb_3f9a?image=17&show=failed', { name: 'label-job', params: { id: 'lb_3f9a' } }],
      ['#/datasets/labels', { name: 'dataset', params: { id: 'labels' } }],
      ['#/datasets/label/lb_1/x', { name: 'not-found' }],
      ['#/datasets/%ZZ', { name: 'not-found' }],
      ['#/nope/nope', { name: 'not-found' }],
      ['#a', { name: 'not-found', path: 'a' }],
      ['#x?tab=1', { name: 'not-found', path: 'x' }],
    ];
    for (const [h, want] of cases) expect(parse(h), h).toMatchObject(want);

    const ds = parse('#/datasets/ds_1/?split=val&class=2');
    expect([ds.name, ds.query.get('split'), ds.query.get('class')]).toEqual(['dataset', 'val', '2']);
    expect(parse('#/datasets/label?new=1').query.get('new')).toBe('1');
    expect(parse('#/datasets/label/lb_3f9a?image=17&show=failed').query.get('image')).toBe('17');
    // Preserves literal question marks inside query parameter values.
    const q = parse('#/runs?q=why?what=1&tag=a?b');
    expect([q.name, q.path, q.query.get('q'), q.query.get('tag')]).toEqual(['runs', '/runs', 'why?what=1', 'a?b']);
  });

  it('groups detail routes under their section', () => {
    const pairs: [RouteName, string][] = [
      ['run', 'runs'], ['run-new', 'runs'], ['dataset', 'datasets'],
      ['model', 'models'], ['label-jobs', 'datasets'], ['label-job', 'datasets'],
    ];
    for (const [r, want] of pairs) expect(section(r)).toBe(want);
  });
});

describe('hashUrl (a path URL opened directly, DOGFOOD-3 S5)', () => {
  const at = (pathname: string, search = '', hash = '') => hashUrl({ pathname, search, hash });

  it('moves direct paths into hash routes while preserving page query keys, existing hashes, and base paths', () => {
    const cases: [string, string, string, string | null][] = [
      ['/datasets', '', '', '/#/datasets'],
      ['/runs/run_7d1e', '', '', '/#/runs/run_7d1e'],
      ['/runs/new', '', '', '/#/runs/new'],
      ['/models/m_31aa/', '', '', '/#/models/m_31aa'],
      ['/playground', '?mock=1', '', '/?mock=1#/playground'],
      ['/settings', '', '', '/#/settings'],
      ['/datasets/label/lb_1', '', '', '/#/datasets/label/lb_1'],
      ['/datasets', '', '#/datasets', '/#/datasets'],
      ['/datasets', '', '#/runs?ids=a', '/#/runs?ids=a'],
      ['/', '', '', null],
      ['///', '', '', null],
      ['/', '', '#/runs', null],
      ['/index.html', '', '', null],
      ['/run/definitely-missing', '', '', '/#/run/definitely-missing'],
      ['/run/definitely-missing', '?mock=1&foo=bar', '', '/?mock=1#/run/definitely-missing?foo=bar'],
      ['/nope/nope', '', '', '/#/nope/nope'],
      ['/nope/nope', '', '#/runs', '/#/runs'],
      ['/favicon.svg', '', '', '/#/favicon.svg'],
    ];
    for (const [p, s, h, want] of cases) expect(at(p, s, h), `${p}${s}${h}`).toBe(want);
    expect(parse(at('/run/definitely-missing')!.slice(1))).toMatchObject({ name: 'not-found', path: '/run/definitely-missing' });

    const route = (url: string | null) => parse(url!.slice(url!.indexOf('#')));
    const retry = at('/runs/new', '?from=run_a&batch=8');
    expect(retry).toBe('/#/runs/new?from=run_a&batch=8');
    expect(Object.fromEntries(route(retry).query)).toEqual({ from: 'run_a', batch: '8' });
    const compare = at('/runs/compare', '?ids=a,b');
    expect([route(compare).name, route(compare).query.get('ids')]).toEqual(['run-compare', 'a,b']);
    const both = at('/runs/new', '?mock=1&from=run%20a%26b&scenario=gpu-unplugged&name=caf%C3%A9+n2');
    expect(both).toMatch(/^\/\?mock=1&scenario=gpu-unplugged#\/runs\/new\?/);
    expect(new URLSearchParams(both!.slice(0, both!.indexOf('#')).replace(/^\/\?/, '')).get('mock')).toBe('1');
    expect(Object.fromEntries(route(both).query)).toEqual({ from: 'run a&b', name: 'café n2' });

    expect(hashUrl({ pathname: '/studio/runs', search: '', hash: '' }, '/studio/')).toBe('/studio/#/runs');
    expect(hashUrl({ pathname: '/studio/nope', search: '', hash: '' }, '/studio/')).toBe('/studio/#/nope');
    expect(hashUrl({ pathname: '/other/runs', search: '', hash: '' }, '/studio/')).toBeNull();
  });
});

describe('router.holdWhile (the screen on display keeps its route while the next one loads)', () => {
  it('keeps `route` on the shown route while the hold says so, `location` on the URL, and lets go reactively', () => {
    router.route = parse('#/runs/run_a');
    const ready = signal(false);
    const release = router.holdWhile((to) => to.name === 'model' && !ready.get());
    try {
      router.route = parse('#/models/model_b');
      expect([router.location.params.id, router.route.params.id]).toEqual(['model_b', 'run_a']);
      ready.set(true);
      expect(router.route.params.id).toBe('model_b');
      router.route = parse('#/runs/run_c');
      expect(router.route.params.id).toBe('run_c');
    } finally {
      release();
      router.route = parse('#/');
    }
    expect(router.route.name).toBe('overview');
  });
});
