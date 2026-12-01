// @vitest-environment happy-dom
// Playground tablet/phone sheet focusout handling, backend-switch cleanup, missing-weights clearing, and viewport sheet reset tests.
import { flush, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { MockApi } from '$lib/api/mock';
import type { BrowserEngine } from '$lib/inference/browser';
import Playground from '../Playground';
import ImagePanel from './ImagePanel';
import {
  btn,
  chooseRunOn,
  cleanupPlayground,
  click,
  clickTab,
  makePred,
  mountPlaygroundView,
  mountView,
  openPlaygroundSample,
  setInput,
  setViewportWidth,
  until,
} from './testHelpers';

const pg = () => <Playground />;

function mountImagePanel(over: { tablet?: boolean; phone?: boolean; sheetTitle: string; pred?: ReturnType<typeof makePred> | null; maxDet?: number; iou?: number; result?: { boxes: never[]; ms: number } | null }) {
  const moreOpen = signal(true);
  const sheetEl = signal<HTMLElement | undefined>(undefined);
  const moreBtn = signal<HTMLElement | undefined>(undefined);
  const outsideBtn = document.createElement('button');
  outsideBtn.textContent = 'Outside';
  const modal = document.createElement('dialog');
  modal.open = true;
  const modalInput = document.createElement('input');
  modal.appendChild(modalInput);
  document.body.append(outsideBtn, modal);

  const view = mountView(() => (
    <ImagePanel
      notice={null} badFile={null} model={null} chooseWeights={() => {}} browse={() => {}}
      error={null} oom={false} browserOff={null} smaller={null} localBackend="cpu" chooseModel={() => {}}
      ondragover={() => {}} ondragleave={() => {}} ondrop={() => {}}
      source={{ kind: 'file', file: new File([], 'a.jpg'), name: 'a.jpg', url: 'blob:a', width: 100, height: 100 }}
      onSeg={() => {}} runOnNote={null} sourceName="a.jpg" shortName="a.jpg" dims={{ width: 100, height: 100 }}
      clear={() => {}} dragging={false} samples={undefined} setSource={() => {}} src="blob:a"
      pred={over.pred ?? null} kept={[]} truthBoxes={[]} classes={[]} labels={true} scores={true}
      only={null} activeIdx={null} selectedIdx={null} pickFromImage={() => {}} predicting={false}
      engine={{ phase: 'idle' } as unknown as BrowserEngine}
      sheetShown={moreOpen.get()} tablet={over.tablet ?? false} phone={over.phone ?? false} rail={false}
      iou={over.iou} result={over.result ?? null} rows={[]} hidden={new Set()} maxDet={over.maxDet ?? 100}
      weightsMissing={false} bind:moreBtn={moreBtn} closeSheet={() => moreOpen.set(false)} bind:moreOpen={moreOpen}
      sheetTitle={over.sheetTitle} bind:sheetEl={sheetEl}
      resetButton={() => <button type="button">Reset</button>}
      moreBody={() => <button type="button" id="inside-pop">Inside</button>}
    />
  ));
  return { target: view.container, moreOpen, outsideBtn, modalInput };
}

afterEach(() => {
  cleanupPlayground();
  document.body.innerHTML = '';
});

describe('ImagePanel tablet popover & phone sheet focus handling', () => {
  it.each([
    { name: 'tablet popover', tablet: true, phone: false, sheetTitle: 'More settings', selector: '#pg-more', checkTap: false },
    {
      name: 'phone Thresholds sheet', tablet: false, phone: true, sheetTitle: 'Thresholds', selector: '#pg-more.sheet', checkTap: true,
      pred: makePred([], { image: { width: 100, height: 100 }, device: 'cpu' }), maxDet: 1, iou: 0.65, result: { boxes: [], ms: 0.1 },
    },
  ])('keeps $name open for modal dialog & trigger, closes on outside Tab without stealing focus', (cfg) => {
    const { target, moreOpen, outsideBtn, modalInput } = mountImagePanel(cfg);
    const panel = target.querySelector<HTMLElement>(cfg.selector)!;
    const trigger = target.querySelector<HTMLButtonElement>('.more-btn button')!;
    expect(panel).not.toBeNull();
    if (cfg.checkTap) expect(target.querySelector('.vfoot .tap')).toBeNull();

    // Modal dialog & Shift+Tab to trigger keep panel open.
    for (const relatedTarget of [modalInput, trigger]) {
      panel.dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget }));
      flush();
      expect(moreOpen.get()).toBe(true);
    }

    // Leaving to outside control closes without stealing focus.
    const focusSpy = vi.spyOn(trigger, 'focus');
    (cfg.tablet ? trigger : panel).dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: outsideBtn }));
    flush();
    expect(moreOpen.get()).toBe(false);
    expect(focusSpy).not.toHaveBeenCalled();

    if (cfg.tablet) {
      moreOpen.set(true);
      flush();
      target.querySelector<HTMLElement>('#pg-more')!.dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: outsideBtn }));
      flush();
      expect(moreOpen.get()).toBe(false);
    }
  });
});

describe('Playground backend switch and viewport cleanup', () => {
  const noWeightsApi = () => {
    const api = new MockApi('normal', 0);
    api.imageUrl = async () => 'data:,';
    api.predictInPage = async () => {
      throw new ApiError(501, 'not_implemented', 'This server cannot send weights.');
    };
    return api;
  };

  it('clears stale server boxes and timing when switching to browser backend without server weights', async () => {
    const { target } = await openPlaygroundSample(pg, { api: noWeightsApi(), path: '#/playground?model=m_hard_s' });
    await chooseRunOn(target, 'CPU');
    await until(() => target.textContent?.includes('Choose .folo file'), 'weights missing notice');
    expect(target.querySelector('#pg-panel tbody tr')).toBeNull();
    expect(target.querySelector('.vb-facts, .vfoot')?.textContent).toContain('Waiting for the model file');
    expect(target.querySelector('section[aria-labelledby="pg-timing"]')?.textContent).toContain('Timing appears after a run.');
  });

  it('clears hidden class filters when switching models even if a pending backend switch already cleared pred', async () => {
    const { target } = await openPlaygroundSample(pg, { api: noWeightsApi(), path: '#/playground?model=m_hard_s' });
    clickTab(target, 'Classes');
    click(target.querySelector<HTMLButtonElement>('#pg-panel button[aria-pressed="true"]')!);
    expect(target.querySelector('.vb-facts')?.textContent).toContain('1 class hidden');

    await chooseRunOn(target, 'CPU');
    await until(() => target.textContent?.includes('Choose .folo file'), 'weights missing');

    const select = target.querySelector<HTMLSelectElement>('select[aria-label="Model"]')!;
    setInput(select, [...select.options].find((o) => o.value && o.value !== 'm_hard_s')!.value, 'change');
    await chooseRunOn(target, 'Server');
    await until(() => target.querySelector('#pg-panel button[aria-pressed]'), 'model B classes');
    expect(target.querySelector('.vb-facts')?.textContent).not.toContain('hidden');
  });

  it('closes the narrow thresholds sheet when widening to desktop so narrowing again does not re-open it', async () => {
    const { target } = mountPlaygroundView(pg, { path: '#/playground?model=m_hard_s' });
    await until(() => target.querySelector('aside.rail'), 'initial desktop rail');
    setViewportWidth(390);
    await until(() => !target.querySelector('aside.rail'), 'phone layout');

    (await until(() => target.querySelector<HTMLButtonElement>('button.sample'), 'sample')).click();
    await until(() => target.querySelector('#pg-panel tbody tr'), 'detections');
    btn(target, 'Thresholds', '.more-btn button').click();
    await until(() => target.querySelector('#pg-more'), 'sheet open');

    setViewportWidth(1280);
    await until(() => target.querySelector('aside.rail'), 'desktop rail');
    expect(target.querySelector('#pg-more')).toBeNull();

    setViewportWidth(390);
    await until(() => !target.querySelector('aside.rail'), 'phone layout again');
    expect(target.querySelector('#pg-more')).toBeNull();
  });

  it('remounts and refocuses #pg-more when transitioning between phone sheet and tablet popover while open', async () => {
    const { target } = mountPlaygroundView(pg, { path: '#/playground?model=m_hard_s' });
    await until(() => target.querySelector('aside.rail'), 'initial desktop rail');
    setViewportWidth(390);
    await until(() => !target.querySelector('aside.rail'), 'phone layout');

    (await until(() => target.querySelector<HTMLButtonElement>('button.sample'), 'sample')).click();
    await until(() => target.querySelector('#pg-panel tbody tr'), 'detections');
    btn(target, 'Thresholds', '.more-btn button').click();
    const sheet = await until(() => target.querySelector<HTMLElement>('#pg-more.sheet'), 'phone sheet open');
    const closeBtn = sheet.querySelector<HTMLButtonElement>('button[aria-label="Close thresholds"]')!;
    closeBtn.focus();
    expect(document.activeElement).toBe(closeBtn);

    setViewportWidth(800);
    const pop = await until(() => target.querySelector<HTMLElement>('#pg-more.pop'), 'tablet popover');
    expect(pop).not.toBe(sheet);
    expect(document.activeElement).toBe(pop);

    setViewportWidth(390);
    const sheetAgain = await until(() => target.querySelector<HTMLElement>('#pg-more.sheet'), 'phone sheet again');
    expect(sheetAgain).not.toBe(pop);
    expect(document.activeElement).toBe(sheetAgain);
  });
});
