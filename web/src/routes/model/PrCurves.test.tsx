// @vitest-environment happy-dom
import { describe, expect, it } from 'vitest';
import { fromModelEval } from '$lib/api/evaluation';
import PrCurves, { type PrCurvesProps } from './PrCurves';
import { click, q, qa, stubMatchMedia, useModelDom } from './testHelpers';

const env = useModelDom();

async function openPr(view: 'all' | 'curves' | 'classes', more: Partial<PrCurvesProps> = {}) {
  stubMatchMedia(env, (mq) => mq.includes('max-width: 767px'));
  const model = await env.api.model('m_fast_n');
  const raw = await env.api.modelEval('m_fast_n');
  env.mount(() => <PrCurves classes={model.classes} ev={fromModelEval(raw)} map50={model.metrics?.map50 ?? null} view={view} {...more} />);
  return raw;
}

describe('PrCurves on phones', () => {
  it('traces classes from the Curves section itself: chips beside the graph, traced first, each a tap to remove', async () => {
    await openPr('curves');
    const trace = q<HTMLButtonElement>('.tools.bar .trace', env.target);
    const tracer = q<HTMLElement>(`#${trace.getAttribute('aria-controls')}`, env.target);
    expect(tracer.hidden).toBe(true);
    click(trace);
    expect(trace.getAttribute('aria-expanded')).toBe('true');
    expect(tracer.hidden).toBe(false);
    const chips = () => qa<HTMLButtonElement>('.t-chip', tracer);
    const second = chips()[1]!.textContent;
    click(chips()[1]!);
    expect(chips()[0]!.textContent).toBe(second);
    expect(chips()[0]!.getAttribute('aria-pressed')).toBe('true');
    expect(chips()[0]!.getAttribute('aria-label')).toBe(`Stop tracing ${second}`);
    expect(qa('.legend .item', env.target).some((i) => i.textContent?.startsWith(`${second} `))).toBe(true);
    click(chips()[0]!);
    expect(chips().some((b) => b.getAttribute('aria-pressed') === 'true')).toBe(false);
  });

  it('keeps the legend a readout: navigation and Clear sit in the selection bar, never among the values', async () => {
    await openPr('curves', { onback: () => {}, selected: [0] });
    expect(qa('.legend button, .legend .hint', env.target)).toHaveLength(0);
    expect(env.target.querySelector('.tools.bar button.back')).not.toBeNull();
  });

  it('keeps tracing (aria-pressed) and the details row (aria-expanded) on two separate controls', async () => {
    await openPr('classes');
    const row = q('table.table tbody tr', env.target);
    const trace = q<HTMLButtonElement>('button.cls', row);
    const disc = q<HTMLButtonElement>('button.disc', row);
    expect(trace.getAttribute('aria-label')).toMatch(/^Trace /);
    expect([trace.getAttribute('aria-pressed'), trace.hasAttribute('aria-expanded'), disc.getAttribute('aria-expanded'), disc.hasAttribute('aria-pressed')]).toEqual(['false', false, 'false', false]);

    click(disc);
    expect([disc.getAttribute('aria-expanded'), trace.getAttribute('aria-pressed')]).toEqual(['true', 'false']);
    expect(env.target.querySelector(`#${disc.getAttribute('aria-controls')}`)).not.toBeNull();

    click(trace);
    expect([trace.getAttribute('aria-pressed'), disc.getAttribute('aria-expanded')]).toEqual(['true', 'true']);
    click(disc);
    expect([disc.getAttribute('aria-expanded'), trace.getAttribute('aria-pressed')]).toEqual(['false', 'true']);
  });

  it("shows a traced class's curve from the selection bar alone, and offers the way back in the curves' selection bar", async () => {
    const viewed: number[] = [];
    await openPr('classes', { onviewcurve: (cls) => viewed.push(cls) });
    const disc = q<HTMLButtonElement>('table.table tbody tr button.disc', env.target);
    const cls = Number(disc.dataset.cls);
    click(q<HTMLButtonElement>(`button.cls[data-cls="${cls}"]`, env.target));
    click(disc);
    expect(qa('tr.detail button', env.target).some((b) => b.textContent?.includes('View curve'))).toBe(false);
    click(q<HTMLButtonElement>('.tools .to-curve', env.target));
    expect(viewed).toEqual([cls]);
    expect(q<HTMLButtonElement>(`button.cls[data-cls="${cls}"]`, env.target).getAttribute('aria-pressed')).toBe('true');

    let back = 0;
    await openPr('curves', { onback: () => back++ });
    click(q<HTMLButtonElement>('.tools.bar button.back', env.target));
    expect(back).toBe(1);
  });

  it('names the best-F1 operating point threshold under the table and in a class details row', async () => {
    const raw = await openPr('classes');
    const at = `at conf ${raw.best_f1_conf!.toFixed(2)} (best F1)`;
    expect(q('.foot', env.target).textContent).toContain(`Precision and recall ${at};`);
    click(q<HTMLButtonElement>('table.table tbody tr button.disc', env.target));
    expect(q('tr.detail .ctx', env.target).textContent).toBe(`${at}, IoU 0.50`);
  });
});
