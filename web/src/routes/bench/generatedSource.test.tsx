// @vitest-environment happy-dom
// Generated-scene benchmark source parity: NewBenchDialog creation, capability gating, list filter, detail badge, and shape rendering.
import { flush as flushSync } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { renderImage } from '$lib/api/mock/render';
import { BENCH_FEATURE, BENCH_GENERATED_FEATURE, isGeneratedBenchSource, resolveGeneratedShapes } from '$lib/bench/rules';
import { router } from '$lib/router';
import { undescribedFields } from '$lib/ui/fieldA11y';
import BenchmarkPage from '../Benchmark';
import Benchmarks from '../Benchmarks';
import NewBenchDialog from './NewBenchDialog';
import { click, clickRadio, pressKey, q, qa, radio, settle, submitBtn, submitForm, text, typeInput, useBenchDom } from './testHelpers';

const env = useBenchDom();
const genRadio = () => radio('Generated scenes', q('[role="radiogroup"][aria-label="Images from"]'))!;

describe('Bench generated-scene source parity', () => {
  it('creates a generated-scene benchmark via NewBenchDialog, gates capability, and enforces 8-class limit', async () => {
    hub.features = [BENCH_FEATURE];
    env.open(NewBenchDialog, { open: true });
    await settle();
    expect(genRadio().disabled).toBe(true);
    hub.features = [BENCH_FEATURE, BENCH_GENERATED_FEATURE];
    flushSync();
    expect(genRadio().disabled).toBe(false);

    const createSpy = vi.spyOn(hub.api, 'createBench');
    const goSpy = vi.spyOn(router, 'go').mockImplementation(() => {});
    click(genRadio());
    expect(undescribedFields(document)).toEqual([]);

    typeInput(q<HTMLInputElement>('input[id$="-name"]'), 'Synthetic shapes stress');
    typeInput(q<HTMLInputElement>('input[id$="-gimg"]'), '32');
    typeInput(q<HTMLInputElement>('input[id$="-gseed"]'), '42');
    clickRadio(/^480$/, q('[role="radiogroup"][aria-label="Image size"]'));
    click(q<HTMLInputElement>('label.aspect-toggle input[type="checkbox"]'));
    submitForm();
    await settle();

    expect(createSpy).toHaveBeenCalledTimes(1);
    const body = createSpy.mock.calls[0]![0];
    expect(body).toEqual({
      name: 'Synthetic shapes stress',
      description: '',
      source: { kind: 'generated', images: 32, classes: ['circle', 'square', 'triangle'], imgsz: 480, seed: 42, vary_aspect: true },
    });
    expect('max_images' in body).toBe(false);
    expect(goSpy).toHaveBeenCalledWith(expect.stringMatching(/^\/benchmarks\/bn_[0-9a-f]{12}$/));

    const created = (await hub.api.benches()).find((b) => b.name === 'Synthetic shapes stress')!;
    expect(isGeneratedBenchSource(created.source)).toBe(true);
    expect(created).toMatchObject({ source: { kind: 'dataset', dataset_id: 'generated', split: null }, source_name: 'generated (32×480px, varied aspect, seed 42)', images: 32 });

    createSpy.mockClear();
    env.open(NewBenchDialog, { open: true });
    await settle();
    click(genRadio());
    typeInput(q<HTMLInputElement>('input[id$="-name"]'), 'Too many classes');
    const clsInput = q<HTMLInputElement>('input[id$="-gcls"]');
    typeInput(clsInput, 'star, ring, cross, hexagon, heart, extra');
    expect(q('[role="alert"]')?.textContent).toContain('extra');
    expect(q('.chips')?.classList.contains('invalid')).toBe(true);
    submitForm();
    await settle();
    expect(createSpy).not.toHaveBeenCalled();

    pressKey(clsInput, 'Enter');
    expect(text()).toContain('extra left out');
    expect([q('[role="alert"]')?.textContent?.trim(), q('.chips')?.classList.contains('invalid'), submitBtn().disabled]).toEqual(['', false, false]);
    submitForm();
    await settle();
    expect(createSpy).toHaveBeenCalledTimes(1);
    const sent = createSpy.mock.calls[0]![0];
    expect(sent.source.kind === 'generated' ? sent.source.classes : []).toHaveLength(8);
  });

  it('shows Generated badge on detail, filters Generated on list, keeps column widths compact, and validates mock HTTP parity', async () => {
    const created = await hub.api.createBench({
      name: 'Gen Smoke Bench',
      source: { kind: 'generated', images: 12, classes: ['circle', 'star'], imgsz: 320, seed: 7, vary_aspect: false },
    });
    await env.page(BenchmarkPage, `/benchmarks/${created.id}`, 20);
    expect(text()).toContain('Generated');
    expect(text()).toContain('generated (12×320px, seed 7)');
    expect(text()).toContain('generated scenes');
    expect(text()).not.toContain('deleted since');

    await env.page(Benchmarks, '/benchmarks', 20);
    const totalFixed = qa<HTMLTableCellElement>('table.benches thead th').map((th) => Number.parseInt(th.style.width, 10)).filter(Number.isFinite).reduce((a, b) => a + b, 0);
    expect(totalFixed).toBeLessThanOrEqual(780);
    const srcRow = q('table.benches tbody tr[data-row] td.src .src-row');
    expect(srcRow?.getAttribute('title')).toContain('generated scenes');
    expect(q('.src-name.truncate', srcRow)).not.toBeNull();

    clickRadio('Generated');
    expect(qa('table.benches tbody tr[data-row] td:first-child a.name').map((a) => a.textContent?.trim())).toEqual(['Gen Smoke Bench']);

    const custom = await hub.api.createBench({ name: 'Custom case bench', source: { kind: 'generated', images: 4, classes: ['Bolt', 'bolt'], imgsz: 64, seed: 1 } });
    expect(custom.classes).toEqual(['Bolt', 'bolt']);
    await expect(hub.api.createBench({ name: 'Shape collision', source: { kind: 'generated', images: 4, classes: ['Circle', 'circle'], imgsz: 64, seed: 1 } })).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
    await expect(hub.api.createBench({ name: 'Unknown field', source: { kind: 'generated', images: 4, extra_field: true } as never })).rejects.toMatchObject({ status: 422, code: 'invalid_body' });
  });

  it('resolves generated shapes per folo-data rules and draws distinct ring and heart paths in mock mode', async () => {
    expect(resolveGeneratedShapes(['ring', 'heart'])).toEqual(['ring', 'heart']);
    expect(resolveGeneratedShapes(['Circle', 'Bolt', 'bolt'])).toEqual(['circle', 'square', 'triangle']);
    const calls = { ellipse: [] as unknown[][], bezierCurveTo: [] as unknown[][], fill: [] as unknown[][] };
    const noop = vi.fn();
    const grad = () => ({ addColorStop: noop });
    const ctxStub = new Proxy(
      { createLinearGradient: grad, createRadialGradient: grad, ellipse: (...a: unknown[]) => calls.ellipse.push(a), bezierCurveTo: (...a: unknown[]) => calls.bezierCurveTo.push(a), fill: (...a: unknown[]) => calls.fill.push(a) } as Record<string, unknown>,
      { get: (t, k: string) => t[k] ?? noop },
    ) as unknown as CanvasRenderingContext2D;
    vi.stubGlobal('OffscreenCanvas', undefined);
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(ctxStub);
    vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation((cb) => cb(new Blob(['ok'], { type: 'image/jpeg' })));

    await renderImage(
      {
        id: 'gen_ring_heart', name: 'gen', path: 'generated', format: 'yolo', classes: ['ring', 'heart'], classWeights: [1, 1], classShape: ['round', 'square'],
        renderShapes: resolveGeneratedShapes(['ring', 'heart']), splits: { train: 0, val: 1, test: 0 }, width: 128, height: 128, meanBoxes: 2, emptyRate: 0, sizeRange: [0.2, 0.3], brokenLabels: 0, createdAgoS: 0, style: 'shapes', seed: 1,
      },
      { id: '1', file: '000000.jpg', split: 'val', width: 128, height: 128, boxes: [{ class: 0, x1: 10, y1: 10, x2: 50, y2: 50 }, { class: 1, x1: 60, y1: 60, x2: 100, y2: 100 }] },
      0,
    );
    expect(calls.ellipse.length).toBeGreaterThanOrEqual(2);
    expect(calls.fill.some((c) => c[0] === 'evenodd')).toBe(true);
    expect(calls.bezierCurveTo.length).toBeGreaterThanOrEqual(2);
  });
});
