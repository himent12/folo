// @vitest-environment happy-dom
// Labeling editor external-change conflicts (#318/#334), keyboard saves, stale ?image= links, browser history, and locked drafts.
import { flush as flushSync } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { boxRevision } from '$lib/label';
import { parse, router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import LabelJobPage from '../LabelJob';
import {
  asking, boxCount, button, captureLabelStream, click, deferred, editor, editorStatus, footer,
  holdApiMethod, inEditor, mockSoleImage, openEditor, pressKey, q, removeDialog, until, useLabelDom,
} from './testHelpers';

const env = useLabelDom();
const hash = () => decodeURIComponent(location.hash);

function holdLoad() {
  const gate = deferred<boolean>();
  const list = hub.api.labelImages.bind(hub.api);
  const spy = vi.spyOn(hub.api, 'labelImages').mockImplementation((...a) =>
    a[1]?.ids ? gate.promise.then((ok) => (ok ? list(...a) : Promise.reject(new Error('down')))) : list(...a),
  );
  return { spy, go: () => gate.resolve(true), fail: () => gate.resolve(false) };
}

async function openFromGrid(job = 'lb_7c21') {
  const at = `#/datasets/label/${job}`;
  history.replaceState(history.state, '', at);
  router.route = parse(at);
  env.open(LabelJobPage);
  const cell = await until(() => env.target.querySelector<HTMLElement>('[data-i="0"]'), 'grid tile');
  const depth = history.length;
  cell.click();
  await until(() => hash().includes('image=') && editor()?.open, 'editor open');
  return { depth };
}

describe('the labeling editor: boxes changed elsewhere while a click was on its way (sweep 4 #318)', () => {
  async function clearedUntold() {
    const events = captureLabelStream();
    await openEditor(env, '23', 'lb_51d0');
    await events.ready();
    const shown = boxCount();
    expect(shown).toBeGreaterThan(0);
    events.hold();
    await hub.api.updateLabelImage('lb_51d0', '23', []);
    await hub.api.reviewLabelImage('lb_51d0', '23', false);
    return { events, shown };
  }

  it('refuses "Looks right" once the boxes it was clicked on were replaced, and shows the new ones to review', async () => {
    await openEditor(env, '23', 'lb_51d0');
    const shown = boxCount();
    expect(shown).toBeGreaterThan(0);
    const review = holdApiMethod('reviewLabelImage');
    click(inEditor('Looks right'));
    await hub.api.updateLabelImage('lb_51d0', '23', []);
    await review.real('lb_51d0', '23', false);
    await until(() => boxCount() === 0, 'boxes cleared');
    review.go();
    await until(() => /Changed elsewhere/.test(editorStatus()), 'changed elsewhere');
    expect(review.spy.mock.calls[0]![3]).toMatch(new RegExp(`^${shown}-`));
    expect((await hub.api.labelImages('lb_51d0', { limit: 23 })).images[22]).toMatchObject({ id: '23', boxes: [], reviewed: false });
    expect(router.route.query.get('image')).toBe('23');
    expect(inEditor('Looks right')).toBeDefined();
  });

  it('refuses a save once another client saved other boxes, and keeps the edits over those', async () => {
    await openEditor(env, '1');
    const save = holdApiMethod('updateLabelImage');
    click(inEditor('Add box'));
    click(inEditor('Save'));
    const theirs = [{ class: 0, x1: 1, y1: 1, x2: 20, y2: 20 }, { class: 1, x1: 30, y1: 30, x2: 60, y2: 60 }];
    await save.real('lb_7c21', '1', theirs);
    save.go();
    await until(() => /Changed elsewhere while you edited/.test(editorStatus()), 'conflict status');
    expect((await hub.api.labelImages('lb_7c21', { limit: 1 })).images[0]!.boxes).toEqual(theirs);
    expect(boxCount()).toBe(1);
    expect(footer()).toMatch(/Unsaved changes/);
    click(inEditor('Discard'));
    expect(boxCount()).toBe(2);
  });

  it('after a refused "Looks right" the stream has not explained, loads the new boxes before asking to look again', async () => {
    const { events, shown } = await clearedUntold();
    const load = holdLoad();
    click(inEditor('Looks right'));
    await vi.waitFor(() => expect(load.spy).toHaveBeenCalledWith('lb_51d0', { ids: ['23'] }));
    flushSync();
    expect(editorStatus()).not.toMatch(/Changed elsewhere/);
    expect(boxCount()).toBe(shown);
    load.go();
    await until(() => /Changed elsewhere.*Check the labels shown now/.test(editorStatus()), 'reloaded status');
    expect(boxCount()).toBe(0);
    expect(router.route.query.get('image')).toBe('23');
    events.release();
    flushSync();
    expect(boxCount()).toBe(0);
    expect(inEditor('Looks right')).toBeDefined();
  });

  it('says the new boxes could not be loaded, never that the ones shown are current, when that load fails', async () => {
    const { shown } = await clearedUntold();
    holdLoad().fail();
    click(inEditor('Looks right'));
    await until(() => /Changed elsewhere.*could not be loaded/.test(editor()!.querySelector('[role="alert"]')?.textContent ?? ''), 'load failed');
    expect(editor()!.textContent).not.toMatch(/shown now/);
    expect(boxCount()).toBe(shown);
  });

  it('marks boxes saved again as another revision that looks the same here (0 as -0) with that newest revision', async () => {
    const events = captureLabelStream();
    await openEditor(env, '23', 'lb_51d0');
    await events.ready();
    const img = (await hub.api.labelImages('lb_51d0', { ids: ['23'] })).images[0]!;
    const zero = { ...img, boxes: img.boxes.map((b, i) => (i ? b : { ...b, x1: 0 })) };
    const negZero = { ...zero, boxes: zero.boxes.map((b, i) => (i ? b : { ...b, x1: -0 })) };
    expect(boxRevision(negZero.boxes)).not.toBe(boxRevision(zero.boxes));
    for (const next of [zero, negZero]) {
      events.send(next);
      await new Promise((r) => requestAnimationFrame(r));
      flushSync();
    }
    const review = vi.spyOn(hub.api, 'reviewLabelImage').mockImplementation(async (_job, _id, reviewed, exp) => {
      if (exp !== boxRevision(negZero.boxes)) throw new ApiError(409, 'label_boxes_changed', 'other boxes');
      return { ...negZero, reviewed };
    });
    click(inEditor('Looks right'));
    await until(() => router.route.query.get('image') !== '23', 'advanced image');
    expect(review).toHaveBeenCalledTimes(1);
  });
});

describe('the labeling editor: keyboard saving & missing linked image', () => {
  it('saves with Ctrl+S and stays, never the browser’s Save page', async () => {
    await openEditor(env, '23', 'lb_51d0');
    const sent = vi.spyOn(hub.api, 'updateLabelImage');
    expect(pressKey('s', { ctrlKey: true }).defaultPrevented).toBe(true);
    expect(sent).not.toHaveBeenCalled();
    click(inEditor('Add box'));
    expect(footer()).toMatch(/Unsaved changes\. .* saves them and opens the next image to review\./);
    expect(pressKey('s', { metaKey: true }).defaultPrevented).toBe(true);
    await vi.waitFor(() => expect(sent).toHaveBeenCalledTimes(1));
    await until(() => /^Reviewed\./.test(footer()), 'reviewed footer');
    expect(router.route.query.get('image')).toBe('23');
  });

  it('saves with Enter when there are changes, and opens the next image to review', async () => {
    await openEditor(env, '23', 'lb_51d0');
    click(inEditor('Add box'));
    expect(pressKey('Enter').defaultPrevented).toBe(true);
    await vi.waitFor(() => expect(router.route.query.get('image')).toBe('24'));
    const img = (await hub.api.labelImages('lb_51d0', { limit: 24 })).images[22]!;
    expect(img).toMatchObject({ id: '23', source: 'manual', reviewed: true });
    expect(img.boxes.length).toBeGreaterThan(0);
  });

  it('closes instead of opening empty when linked image is not in the job, and says why', async () => {
    const at = '#/datasets/label/lb_7c21?image=img_gone';
    history.replaceState(null, '', at);
    router.route = parse(at);
    const info = vi.spyOn(toast, 'info');
    env.open(LabelJobPage);
    await until(() => document.querySelector('.grid, [role=grid], .tile, .empty, .tiles') && router.route.query.get('image') === null, 'stale image dropped');
    expect(editor()?.open).toBeFalsy();
    expect(info).toHaveBeenCalled();
  });
});

describe('LabelJob editor history', () => {
  it('pushes a history entry when opening an image from the grid so Back and Close return to the job', async () => {
    const { depth } = await openFromGrid();
    expect(history.length).toBe(depth + 1);
    pressKey('j');
    await until(() => router.route.query.get('image') === '2', 'image 2');
    expect(history.length).toBe(depth + 1);
    const back = vi.spyOn(history, 'back');
    q<HTMLButtonElement>('button[aria-label="Close"]', editor()!).click();
    expect(back).toHaveBeenCalledOnce();
    await until(() => hash() === '#/datasets/label/lb_7c21', 'returned to job');
    expect(editor()?.open).toBeFalsy();
  });

  it('closes on browser Back and preserves originating view across Back and Forward', async () => {
    await openFromGrid();
    history.back();
    await until(() => hash() === '#/datasets/label/lb_7c21', 'closed on back');
    expect(editor()?.open).toBeFalsy();
    history.forward();
    await until(() => hash().includes('image=') && editor()?.open, 'reopened on forward');
    const back = vi.spyOn(history, 'back');
    const replace = vi.spyOn(history, 'replaceState');
    q<HTMLButtonElement>('button[aria-label="Close"]', editor()!).click();
    expect(back).toHaveBeenCalledOnce();
    expect(replace).not.toHaveBeenCalled();
    await until(() => hash() === '#/datasets/label/lb_7c21', 'closed via back');
  });

  it('replaces in place when closing an image opened directly via link (no grid entry behind it)', async () => {
    await openEditor(env, '1');
    const back = vi.spyOn(history, 'back');
    q<HTMLButtonElement>('button[aria-label="Close"]', editor()!).click();
    expect(back).not.toHaveBeenCalled();
    await until(() => hash() === '#/datasets/label/lb_7c21', 'replaced in place');
  });

  it.each([false, true])('removes the last image opened from grid (unsaved=%s) with one Back and no bogus toast', async (dirty) => {
    mockSoleImage();
    await openFromGrid();
    if (dirty) {
      click(inEditor('Add box'));
      expect(footer()).toMatch(/Unsaved changes/);
    }
    const back = vi.spyOn(history, 'back');
    const info = vi.spyOn(toast, 'info');
    click(inEditor('Remove image'));
    const confirm = await until(() => removeDialog() && button('Remove image', removeDialog()!), 'remove confirm');
    confirm.click();
    await until(() => hash() === '#/datasets/label/lb_7c21', 'returned to grid');
    expect(asking()).toBeUndefined();
    expect(editor()?.open).toBeFalsy();
    expect(back).toHaveBeenCalledTimes(1);
    expect(info).not.toHaveBeenCalled();
    if (!dirty) {
      back.mockClear();
      history.forward();
      await vi.waitFor(() => expect(info).toHaveBeenCalledWith('Image not in this job', '1 has been removed from it.'));
      await until(() => hash() === '#/datasets/label/lb_7c21', 'scrubbed forward');
      expect(back).not.toHaveBeenCalled();
    }
  });
});

describe('the labeling editor: unsaved draft while another tab starts relabeling (playtest R11)', () => {
  const dismissPrompt = () => {
    click(q<HTMLButtonElement>('button[aria-label="Close"]', asking()!));
    expect(asking()).toBeUndefined();
  };

  async function lockDirtyImage5() {
    const sse = captureLabelStream();
    await openEditor(env, '5', 'lb_51d0');
    await sse.ready();
    const orig = (await hub.api.labelImages('lb_51d0', { ids: ['5'] })).images[0]!;
    const before = boxCount();
    expect(before).toBeGreaterThan(0);
    click(q<HTMLButtonElement>('.boxes button', editor()!));
    pressKey('Delete');
    expect(boxCount()).toBe(before - 1);
    sse.send({ ...orig, status: 'labeling' });
    await until(() => editor()!.textContent?.includes('The agent is labeling this image'), 'locked');
    return { sse, orig, before };
  }

  it('asks before discarding unsaved boxes on Close, Esc, J/K, route leave, and beforeunload while locked, and lets Save work once unlocked', async () => {
    const { sse, orig, before } = await lockDirtyImage5();
    expect(boxCount()).toBe(before - 1);
    expect(inEditor('Save')!.disabled).toBe(true);
    expect(footer()).not.toContain('saves them');

    const saveSpy = vi.spyOn(hub.api, 'updateLabelImage');
    pressKey('s', { ctrlKey: true });
    pressKey('Enter');
    expect(saveSpy).not.toHaveBeenCalled();

    const triggerAndCheck = (trigger: () => void, checkCopy = false) => {
      trigger();
      expect(asking()).toBeDefined();
      if (checkCopy) expect(asking()!.textContent).toContain('The agent is labeling this image right now');
      expect(button('Save', asking()!)!.disabled).toBe(true);
      expect(button('Discard changes', asking()!)!.disabled).toBe(false);
      dismissPrompt();
      expect(router.route.query.get('image')).toBe('5');
      expect(boxCount()).toBe(before - 1);
    };
    triggerAndCheck(() => click(q<HTMLButtonElement>('header button[aria-label="Close"]', editor()!)), true);
    triggerAndCheck(() => (editor()!.dispatchEvent(new Event('cancel', { cancelable: true })), flushSync()));
    triggerAndCheck(() => pressKey('j'));
    triggerAndCheck(() => pressKey('k'));
    triggerAndCheck(() => (router.go('/datasets/label/lb_51d0'), flushSync()));

    const unload = new Event('beforeunload', { cancelable: true });
    window.dispatchEvent(unload);
    expect(unload.defaultPrevented).toBe(true);

    sse.send({ ...orig, status: 'labeled' });
    await until(() => !inEditor('Save')!.disabled, 'unlocked');
    click(inEditor('Save'));
    await until(() => saveSpy.mock.calls.length === 1 && !footer().includes('Unsaved changes'), 'saved after unlock');
    expect(saveSpy.mock.calls[0]![2]).toHaveLength(before - 1);
  });

  it('explicitly discarding from the prompt while locked navigates away without saving', async () => {
    await lockDirtyImage5();
    const saveSpy = vi.spyOn(hub.api, 'updateLabelImage');
    click(q<HTMLButtonElement>('header button[aria-label="Close"]', editor()!));
    click(button('Discard changes', asking()!));
    await until(() => router.route.query.get('image') === null, 'editor closed');
    expect(asking()).toBeUndefined();
    expect(saveSpy).not.toHaveBeenCalled();
  });
});
