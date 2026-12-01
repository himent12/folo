// @vitest-environment happy-dom
// Labeling editor integration tests: saving, leaving with unsaved changes, keyboard shortcuts, undo/redo, ask again, review, and removal guards.
import { flush as flushSync } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import type { Box, LabelImage } from '$lib/api/types';
import { router } from '$lib/router';
import { tabHistory } from '$lib/tabHistory.testing';
import {
  asking, boxCount, button, click, deferred, editor, editorStatus, firstSize, footer, inEditor,
  openEditor, pressKey, q, removeDialog, selectedSize, stubClientSize, tick, until, useLabelDom,
} from './testHelpers';

const env = useLabelDom();
const askBtn = () => until(() => { const b = inEditor('Ask Claude Code'); return b && !b.disabled ? b : null; }, 'agents loading');
const statusLine = () => editor()!.querySelector('.dialog-status')?.textContent ?? '';
const byAria = (label: string) => q<HTMLButtonElement>(`button[aria-label="${label}"]`, editor()!);
const waitImage = (id: string) => vi.waitFor(() => expect(router.route.query.get('image')).toBe(id));
const firstImage = async (job = 'lb_7c21') => (await hub.api.labelImages(job, { limit: 1 })).images[0]!;
const openModalOver = (html = '') => {
  const over = document.body.appendChild(document.createElement('dialog'));
  env.onCleanup(() => over.remove());
  if (html) over.innerHTML = html;
  over.showModal();
  return over;
};
function startPendingRemove() {
  const del = deferred();
  const spy = vi.spyOn(hub.api, 'deleteLabelImage').mockReturnValue(del.promise);
  click(inEditor('Remove image'));
  return { del, spy, confirm: () => click(button('Remove image', removeDialog()!)) };
}

describe('the labeling editor: saving', () => {
  it('applies a late answer to its own image only, not to the one opened meanwhile', async () => {
    await openEditor(env, '1');
    const answer = deferred<LabelImage>();
    const update = vi.spyOn(hub.api, 'updateLabelImage').mockReturnValue(answer.promise);
    click(inEditor('Add box'));
    expect(boxCount()).toBe(1);
    click(inEditor('Save'));
    const [, , sent] = update.mock.calls[0]!;
    pressKey('j');
    click(button(/Discard/, asking()!));
    await waitImage('2');
    flushSync();
    expect(boxCount()).toBe(0);
    click(inEditor('Add box'));
    click(inEditor('Add box'));
    answer.resolve({ ...(await firstImage()), status: 'labeled', source: 'manual', boxes: sent });
    await tick();
    flushSync();
    expect(boxCount()).toBe(2);
    expect(footer()).toMatch(/Unsaved changes/);
    expect(editorStatus()).not.toMatch(/Saved/);
  });

  it('keeps boxes changed while the save was on its way as unsaved changes', async () => {
    await openEditor(env, '1');
    const answer = deferred();
    const real = hub.api.updateLabelImage.bind(hub.api);
    vi.spyOn(hub.api, 'updateLabelImage').mockImplementation((job, id, boxes) => answer.promise.then(() => real(job, id, boxes)));
    click(inEditor('Add box'));
    click(inEditor('Save'));
    click(inEditor('Add box'));
    expect(boxCount()).toBe(2);
    answer.resolve();
    await until(() => /Saved/.test(editorStatus() || document.body.textContent || ''), 'saved status');
    expect([boxCount(), footer()]).toEqual([2, expect.stringMatching(/Unsaved changes/)]);
  });

  it('says so when another tab saves the image under unsaved edits (and in the leave dialog), and Discard goes back to those labels', async () => {
    await openEditor(env, '1');
    click(inEditor('Add box'));
    expect(boxCount()).toBe(1);
    await hub.api.updateLabelImage('lb_7c21', '1', [
      { class: 0, x1: 1, y1: 1, x2: 20, y2: 20 },
      { class: 1, x1: 30, y1: 30, x2: 60, y2: 60 },
    ]);
    await until(() => /Changed elsewhere/.test(editorStatus()), 'changed elsewhere');
    expect([boxCount(), footer()]).toEqual([1, expect.stringMatching(/Unsaved changes/)]);
    click(inEditor('Discard'));
    expect(boxCount()).toBe(2);

    // Also verifies leave dialog updates live when another tab saves while it is open.
    click(inEditor('Add box'));
    pressKey('j');
    expect(asking()?.textContent).not.toMatch(/another tab/);
    await hub.api.updateLabelImage('lb_7c21', '1', [{ class: 0, x1: 1, y1: 1, x2: 20, y2: 20 }]);
    await until(() => /also saved from another tab or window while you edited/.test(asking()!.textContent ?? ''), 'leave elsewhere note');
    click(button('Discard changes', asking()!));
    expect(asking()).toBeUndefined();
  });

  it('saves an image not labeled yet as it is: labeled by hand, a background image without boxes', async () => {
    await openEditor(env, '3');
    expect(boxCount()).toBe(0);
    expect(footer()).toMatch(/Save keeps it as labeled by hand, with no boxes/);
    const save = inEditor('Save')!;
    expect(save.disabled).toBe(false);
    click(save);
    await vi.waitFor(async () => {
      expect((await hub.api.labelImages('lb_7c21', { limit: 3 })).images[2]).toMatchObject({ id: '3', status: 'labeled', source: 'manual', boxes: [] });
    });
    await until(() => inEditor('Save')!.disabled, 'save disabled');
    expect(footer()).toMatch(/No changes yet/);
  });
});

describe('the labeling editor: leaving with unsaved boxes', () => {
  it('asks before any route change: Discard continues, Save saves and continues, Close cancels, beforeunload warns', async () => {
    await openEditor(env, '1');
    const unload = () => {
      const e = new Event('beforeunload', { cancelable: true });
      window.dispatchEvent(e);
      return e.defaultPrevented;
    };
    expect(unload()).toBe(false);
    click(inEditor('Add box'));
    expect(unload()).toBe(true);

    // Cancel keeps us on image 1 with unsaved changes.
    router.go('/datasets/label/lb_7c21?image=5', { replace: true });
    flushSync();
    click(q<HTMLButtonElement>('button[aria-label="Close"]', asking()!));
    expect([asking(), router.route.query.get('image'), boxCount()]).toEqual([undefined, '1', 1]);
    expect(footer()).toMatch(/Unsaved changes/);

    // Discard clears beforeunload warning and continues route leave.
    click(inEditor('Discard'));
    expect(unload()).toBe(false);
    click(inEditor('Add box'));
    router.go('/datasets');
    flushSync();
    expect([router.route.path, !!asking()]).toEqual(['/datasets/label/lb_7c21', true]);
    click(button(/Discard/, asking()!));
    expect(router.route.path).toBe('/datasets');
  });

  it('continues a followed link after Save with boxes saved', async () => {
    await openEditor(env, '1');
    click(inEditor('Add box'));
    const tab = tabHistory();
    tab.follow('#/runs');
    await tab.settle();
    flushSync();
    expect([router.route.path, location.hash]).toEqual(['/datasets/label/lb_7c21', '#/datasets/label/lb_7c21?image=1']);
    click(button('Save', asking()!));
    await vi.waitFor(() => expect(router.route.path).toBe('/runs'));
    expect(tab.hashes()).toEqual(['#/datasets/label/lb_7c21?image=1', '#/runs']);
    expect((await firstImage()).boxes).toHaveLength(1);
  });
});

describe('the labeling editor: keys', () => {
  it('acts only when topmost dialog, ignores arrows with no selection, and drops selection on Esc before closing', async () => {
    await openEditor(env, '1');
    expect(pressKey('ArrowRight').defaultPrevented).toBe(false);
    click(inEditor('Add box'));
    expect(boxCount()).toBe(1);
    const over = openModalOver('<button type="button">Close</button>');
    const close = over.querySelector('button')!;
    expect([pressKey('Delete', {}, close).defaultPrevented, pressKey('j', {}, close).defaultPrevented]).toEqual([false, false]);
    expect([boxCount(), router.route.query.get('image')]).toEqual([1, '1']);
    over.remove();

    expect(pressKey('Delete', {}, q('input', editor()!)).defaultPrevented).toBe(false);
    expect(pressKey('Delete', { ctrlKey: true }).defaultPrevented).toBe(false);
    expect(boxCount()).toBe(1);
    expect(pressKey('Escape').defaultPrevented).toBe(true);
    expect([selectedSize(), editor()!.open]).toEqual([undefined, true]);
    expect(pressKey('Escape').defaultPrevented).toBe(false);

    click(q<HTMLButtonElement>('.boxes button', editor()!));
    expect(pressKey('Delete').defaultPrevented).toBe(true);
    expect(boxCount()).toBe(0);
  });

  it('adds a box, moves it with arrows and resizes with Alt+arrows (Shift by 10), and recovers dropped focus after Save', async () => {
    await openEditor(env, '1');
    const sent = vi.spyOn(hub.api, 'updateLabelImage');
    click(inEditor('Add box'));
    const { width, height } = await firstImage();
    const side = Math.round(Math.min(width, height) / 4);
    expect(selectedSize()).toBe(`bolt, ${side} by ${side} pixels`);
    pressKey('ArrowRight');
    pressKey('ArrowDown', { shiftKey: true });
    pressKey('ArrowRight', { altKey: true });
    pressKey('ArrowDown', { altKey: true, shiftKey: true });
    expect(selectedSize()).toBe(`bolt, ${side + 1} by ${side + 10} pixels`);
    click(inEditor('Save'));
    await vi.waitFor(() => expect(sent).toHaveBeenCalled());
    const x1 = Math.round((width - side) / 2) + 1;
    const y1 = Math.round((height - side) / 2) + 10;
    expect(sent.mock.calls[0]![2]).toEqual([{ class: 0, x1, y1, x2: x1 + side + 1, y2: y1 + side + 10 } satisfies Box]);

    await until(() => /No changes yet/.test(footer()), 'saved footer');
    (document.activeElement as HTMLElement | null)?.blur();
    expect(pressKey('j', {}, document.body).defaultPrevented).toBe(true);
    await waitImage('2');
    expect(document.activeElement).toBe(editor());
    openModalOver();
    (document.activeElement as HTMLElement | null)?.blur();
    expect(pressKey('k', {}, document.body).defaultPrevented).toBe(false);
  });

  it('restores keyboard focus on box delete and scrolls only .boxes to keep selected box visible', async () => {
    await openEditor(env, '1');
    click(inEditor('Add box'));
    const list = q<HTMLElement>('.boxes', editor()!);
    const dialogBody = q<HTMLElement>('.body', editor()!);
    vi.spyOn(list, 'getBoundingClientRect').mockReturnValue({ top: 100, bottom: 200, left: 0, right: 200, width: 200, height: 100, x: 0, y: 100, toJSON: () => ({}) } as DOMRect);
    click(inEditor('Add box'));
    const secondBtn = list.querySelectorAll<HTMLButtonElement>('button')[1]!;
    vi.spyOn(secondBtn, 'getBoundingClientRect').mockReturnValue({ top: 230, bottom: 258, left: 0, right: 200, width: 200, height: 28, x: 0, y: 230, toJSON: () => ({}) } as DOMRect);
    await Promise.resolve();
    expect([list.scrollTop, dialogBody.scrollTop, boxCount()]).toEqual([58, 0, 2]);

    const delBtn = inEditor('Delete box')!;
    delBtn.focus();
    click(delBtn);
    await Promise.resolve();
    const remaining = q<HTMLButtonElement>('.boxes button', editor()!);
    expect([boxCount(), document.activeElement]).toEqual([1, remaining]);

    click(remaining);
    remaining.focus();
    pressKey('Delete', {}, remaining);
    await Promise.resolve();
    expect([boxCount(), document.activeElement]).toEqual([0, q<HTMLButtonElement>('[data-add-box]', editor()!)]);
  });

  it('clears hovered box highlight when stepping to another image', async () => {
    stubClientSize(env, 400, 300);
    vi.spyOn(hub.api, 'labelImageUrl').mockResolvedValue('data:,a');
    await openEditor(env, '1', 'lb_51d0');
    const loadCanvasImg = () =>
      until(() => {
        const im = editor()!.querySelector('.canvas img');
        if (!im) return false;
        im.dispatchEvent(new Event('load'));
        flushSync();
        return editor()!.querySelector('.canvas .box');
      }, 'canvas boxes');
    await loadCanvasImg();
    q<HTMLButtonElement>('.boxes button', editor()!).dispatchEvent(new PointerEvent('pointerenter', { pointerType: 'mouse', bubbles: true }));
    flushSync();
    expect(editor()!.querySelector('.canvas .box.active')).not.toBeNull();
    pressKey('j');
    await waitImage('2');
    await loadCanvasImg();
    expect(editor()!.querySelector('.canvas .box.active')).toBeNull();
  });
});

describe('the labeling editor: undo and redo (studio-label F4)', () => {
  it('coalesces arrow runs, separates across keyup/save, undoes Discard, resets on next image, and ignores Ctrl+Z in inputs', async () => {
    await openEditor(env, '1');
    expect(byAria('Undo').disabled).toBe(true);
    click(inEditor('Add box'));
    const added = firstSize();
    pressKey('ArrowRight');
    pressKey('ArrowRight');
    pressKey('ArrowRight');
    expect(pressKey('z', { ctrlKey: true }).defaultPrevented).toBe(true);
    expect([firstSize(), boxCount()]).toEqual([added, 1]);
    pressKey('z', { metaKey: true });
    expect([boxCount(), /Unsaved changes/.test(footer())]).toEqual([0, false]);
    pressKey('z', { ctrlKey: true, shiftKey: true });
    pressKey('y', { ctrlKey: true });
    expect(boxCount()).toBe(1);
    click(inEditor('Discard'));
    expect(boxCount()).toBe(0);
    click(byAria('Undo'));
    expect([boxCount(), /Unsaved changes/.test(footer())]).toEqual([1, true]);

    expect(pressKey('z', { ctrlKey: true }, q('input', editor()!)).defaultPrevented).toBe(false);
    click(inEditor('Discard'));
    click(byAria('Next image'));
    await waitImage('2');
    flushSync();
    expect([byAria('Undo').disabled, pressKey('z', { ctrlKey: true }).defaultPrevented, router.route.query.get('image')]).toEqual([true, true, '2']);
  });

  it('makes separate arrow presses, and presses either side of a save, separate steps', async () => {
    await openEditor(env, '1');
    click(inEditor('Add box'));
    pressKey('ArrowRight', { altKey: true });
    const one = firstSize();
    window.dispatchEvent(new KeyboardEvent('keyup', { key: 'ArrowRight' }));
    pressKey('ArrowRight', { altKey: true });
    pressKey('z', { ctrlKey: true });
    expect(firstSize()).toBe(one);
    click(q<HTMLButtonElement>('.boxes button', editor()!));
    pressKey('ArrowDown', { altKey: true });
    const saved = firstSize();
    pressKey('s', { ctrlKey: true });
    await until(() => /Reviewed|No changes yet/.test(footer()), 'saved');
    pressKey('ArrowDown', { altKey: true });
    expect(firstSize()).not.toBe(saved);
    pressKey('z', { ctrlKey: true });
    expect([firstSize(), /Unsaved changes/.test(footer())]).toEqual([saved, false]);
  });

  it('drops selection on undo (both count-changing and same-count Discard undo), so Delete never hits another box', async () => {
    await openEditor(env, '1');
    click(inEditor('Add box'));
    click(inEditor('Add box'));
    pressKey('Delete');
    click(q<HTMLButtonElement>('.boxes button', editor()!));
    expect(selectedSize()).toBeTruthy();
    pressKey('z', { ctrlKey: true });
    expect([boxCount(), selectedSize(), pressKey('Delete').defaultPrevented, boxCount()]).toEqual([2, undefined, true, 2]);

    click(inEditor('Discard'));
    click(inEditor('Add box'));
    pressKey('ArrowRight', { altKey: true, shiftKey: true });
    click(inEditor('Save'));
    await until(() => !/Unsaved changes/.test(footer()), 'saved');
    const saved = selectedSize();
    pressKey('Delete');
    click(inEditor('Add box'));
    click(inEditor('Discard'));
    click(q<HTMLButtonElement>('.boxes button', editor()!));
    expect(selectedSize()).toBe(saved);
    pressKey('z', { ctrlKey: true });
    expect([boxCount(), selectedSize()]).toEqual([1, undefined]);
    pressKey('Delete');
    expect(boxCount()).toBe(1);
  });
});

describe('the labeling editor: asking the agent again', () => {
  it("follows the run it started: the line becomes the image's new boxes once the run ends", async () => {
    await openEditor(env, '2');
    click(await askBtn());
    await until(() => /is labeling this image again/.test(statusLine()), 'labeling again');
    vi.spyOn(Date, 'now').mockReturnValue(Date.now() + 2000);
    await until(() => /New boxes/.test(statusLine()), 'new boxes');
    expect(statusLine()).not.toMatch(/is labeling this image again/);
  });

  it.each([
    ['Next', () => void pressKey('j')],
    ['closing and opening another image', () => (router.go('/datasets/label/lb_7c21'), router.go('/datasets/label/lb_7c21?image=3'))],
  ])('keeps its line and outcome on the image that asked, after %s', async (_, leave) => {
    await openEditor(env, '2');
    const ask = await askBtn();
    const answer = deferred();
    const start = hub.api.startLabeling.bind(hub.api);
    const started = vi.spyOn(hub.api, 'startLabeling').mockImplementation(async (...a) => (await answer.promise, start(...a)));
    click(ask);
    expect(started).toHaveBeenCalledWith('lb_7c21', expect.objectContaining({ image_ids: ['2'] }));
    leave();
    await until(() => router.route.query.get('image') === '3' && editor()?.open && editor()?.querySelector('.ed'), 'image 3');
    answer.resolve();
    await started.mock.results[0]!.value;
    await tick();
    flushSync();
    expect(statusLine()).not.toMatch(/again/);
    vi.spyOn(Date, 'now').mockReturnValue(Date.now() + 2000);
    await vi.waitFor(async () => {
      flushSync();
      expect((await hub.api.labelImages('lb_7c21', { limit: 5 })).images.find((i) => i.id === '2')?.status).toBe('labeled');
    });
    await tick(50);
    flushSync();
    expect([router.route.query.get('image'), /again|New boxes/.test(statusLine())]).toEqual(['3', false]);
  });
});

describe('the labeling editor: reviewing & async guards', () => {
  it('marks labels reviewed with Enter, unmarks reviewed, and keeps Enter on buttons local', async () => {
    await openEditor(env, '23', 'lb_51d0');
    expect([footer(), inEditor('Save')]).toEqual([expect.stringMatching(/Labels right\?/), undefined]);
    expect(pressKey('Enter').defaultPrevented).toBe(true);
    await waitImage('24');
    const page = await hub.api.labelImages('lb_51d0', { limit: 24 });
    expect(page.images[22]).toMatchObject({ id: '23', source: 'agent', reviewed: true });
    expect(page.images[23]!.reviewed).toBe(false);

    await openEditor(env, '5', 'lb_51d0');
    expect([footer(), inEditor('Looks right'), pressKey('Enter').defaultPrevented]).toEqual([expect.stringMatching(/^Reviewed\./), undefined, false]);
    click(inEditor('Mark not reviewed'));
    await until(() => inEditor('Looks right'), 'Looks right');
    expect([pressKey('Enter', {}, inEditor('Discard')!).defaultPrevented, router.route.query.get('image')]).toEqual([false, '5']);
  });

  it('says why the last ask failed on a labeled image that kept its labels, and nothing on one without an error', async () => {
    const list = hub.api.labelImages.bind(hub.api);
    vi.spyOn(hub.api, 'labelImages').mockImplementation(async (...a) => {
      const page = await list(...a);
      return { ...page, images: page.images.map((i) => (i.id === '5' ? { ...i, error: 'the reply has no JSON object' } : i)) };
    });
    const desc = () => editor()!.querySelector('header p')?.textContent ?? '';
    await openEditor(env, '5', 'lb_51d0');
    expect([desc(), footer()]).toEqual([expect.stringMatching(/reviewed\. Last ask failed: the reply has no JSON object$/), expect.stringMatching(/^Reviewed\./)]);
    pressKey('j');
    await until(() => router.route.query.get('image') === '6' && /reviewed$/.test(desc()), 'image 6');
    expect(desc()).not.toMatch(/Last ask failed/);
  });

  it('resets selection, undo history, note, and status when closed and reopened on the same image', async () => {
    await openEditor(env, '1');
    click(inEditor('Add box'));
    const note = q<HTMLInputElement>('input[placeholder*="differently"]', editor()!);
    note.value = 'catch small bolts';
    note.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    click(inEditor('Save'));
    await until(() => /Saved/.test(statusLine()), 'saved');
    router.go('/datasets/label/lb_7c21', { replace: true });
    await until(() => editor()?.open === false, 'editor closed');
    router.go('/datasets/label/lb_7c21?image=1', { replace: true });
    await until(() => editor()?.open && editor()?.querySelector('.ed'), 'reopened');
    expect([selectedSize(), q<HTMLInputElement>('input[placeholder*="differently"]', editor()!).value, statusLine().trim(), byAria('Undo').disabled]).toEqual([undefined, '', '', true]);
  });

  it('guards in-flight Save in leave dialog (cancel stays on image, Discard disabled while saving)', async () => {
    await openEditor(env, '1');
    const answer1 = deferred<LabelImage>();
    vi.spyOn(hub.api, 'updateLabelImage').mockReturnValueOnce(answer1.promise);
    click(inEditor('Add box'));
    pressKey('j');
    click(button('Save', asking()!));
    click(q<HTMLButtonElement>('button[aria-label="Close"]', asking()!));
    expect(asking()).toBeUndefined();
    const one = await firstImage();
    answer1.resolve({ ...one, status: 'labeled', source: 'manual', boxes: [{ class: 0, x1: 10, y1: 10, x2: 50, y2: 50 }] });
    await tick();
    flushSync();
    expect(router.route.query.get('image')).toBe('1');

    const answer2 = deferred<LabelImage>();
    vi.spyOn(hub.api, 'updateLabelImage').mockReturnValueOnce(answer2.promise);
    click(inEditor('Add box'));
    pressKey('j');
    const discard = button('Discard changes', asking()!)!;
    expect(discard.disabled).toBe(false);
    click(button('Save', asking()!));
    expect(discard.disabled).toBe(true);
    click(discard);
    expect(router.route.query.get('image')).toBe('1');
    answer2.resolve({ ...one, status: 'labeled', source: 'manual', boxes: [{ class: 0, x1: 10, y1: 10, x2: 50, y2: 50 }] });
    await waitImage('2');
  });

  it('does not leak a failed Save error onto another image, disables Discard while saving, and guards Remove against double submit/close', async () => {
    await openEditor(env, '1');
    const failSave = deferred<LabelImage>();
    vi.spyOn(hub.api, 'updateLabelImage').mockReturnValueOnce(failSave.promise);
    click(inEditor('Add box'));
    expect(inEditor('Discard')!.disabled).toBe(false);
    click(inEditor('Save'));
    expect(inEditor('Discard')!.disabled).toBe(true);
    pressKey('j');
    click(button('Discard changes', asking()!));
    await waitImage('2');
    failSave.reject(new Error('network blip'));
    await tick();
    flushSync();
    expect(statusLine().trim()).toBe('');

    const { del, spy, confirm } = startPendingRemove();
    confirm();
    confirm();
    expect(spy).toHaveBeenCalledTimes(1);
    expect(button('Keep it', removeDialog()!)!.disabled).toBe(true);
    click(q<HTMLButtonElement>('button[aria-label="Close"]', removeDialog()!));
    expect(removeDialog()).toBeDefined();
    del.resolve();
    await tick();
    flushSync();
    expect(removeDialog()).toBeUndefined();
  });

  it('dismisses Remove on URL switch, and ignores late delete settlement after unmount or under router.holdWhile', async () => {
    await openEditor(env, '1');
    const r1 = startPendingRemove();
    expect(removeDialog()?.querySelector('h2')?.textContent).toContain('0901');
    r1.confirm();
    router.go('/datasets/label/lb_7c21?image=3', { replace: true });
    await waitImage('3');
    flushSync();
    expect(removeDialog()).toBeUndefined();
    r1.del.resolve();
    await tick();
    flushSync();
    expect([router.route.query.get('image'), removeDialog()]).toEqual(['3', undefined]);

    // Under router.holdWhile: late delete does not override navigation to /runs.
    const r2 = startPendingRemove();
    r2.confirm();
    const release = router.holdWhile((to) => to.name === 'runs');
    env.onCleanup(release);
    router.go('/runs', { replace: true });
    flushSync();
    expect([router.location.path, router.route.name]).toEqual(['/runs', 'label-job']);
    r2.del.resolve();
    await tick();
    flushSync();
    expect(router.location.path).toBe('/runs');
    release();

    // After unmount: late delete does not redirect back.
    await openEditor(env, '1');
    const r3 = startPendingRemove();
    r3.confirm();
    router.go('/runs', { replace: true });
    env.unmount();
    flushSync();
    r3.del.resolve();
    await tick();
    flushSync();
    expect(router.route.path).toBe('/runs');
  });

  it('guards Ask agent against double-submit and ignores late settlement after unmount', async () => {
    await openEditor(env, '1');
    const pending = deferred<Awaited<ReturnType<typeof hub.api.startLabeling>>>();
    const startSpy = vi.spyOn(hub.api, 'startLabeling').mockReturnValue(pending.promise);
    const ask = button(/Ask /, editor()!)!;
    ask.click();
    ask.click();
    flushSync();
    expect(startSpy).toHaveBeenCalledTimes(1);
    env.unmount();
    pending.reject(new Error('network down'));
    await tick();
    flushSync();
  });

  it('reopens the unsaved-changes confirmation when J is pressed immediately after Escape before the async close event', async () => {
    await openEditor(env, '1');
    click(inEditor('Add box'));
    pressKey('j');
    const confirmDlg = asking()!;
    vi.spyOn(confirmDlg, 'close').mockImplementation(() => { confirmDlg.open = false; });
    confirmDlg.dispatchEvent(new Event('cancel', { cancelable: true }));
    expect(confirmDlg.open).toBe(false);
    pressKey('j');
    expect([!!asking(), confirmDlg.open]).toEqual([true, true]);
    confirmDlg.dispatchEvent(new Event('close'));
    flushSync();
    expect([!!asking(), confirmDlg.open]).toEqual([true, true]);
  });

  it('blocks concurrent save while review is in flight and cancels deferred save-and-leave navigation when hub.epoch changes', async () => {
    await openEditor(env, '23', 'lb_51d0');
    const reviewGate = deferred<LabelImage>();
    const reviewSpy = vi.spyOn(hub.api, 'reviewLabelImage').mockReturnValue(reviewGate.promise);
    const saveSpy = vi.spyOn(hub.api, 'updateLabelImage');
    pressKey('Enter');
    expect(reviewSpy).toHaveBeenCalledTimes(1);
    click(inEditor('Add box'));
    pressKey('s', { ctrlKey: true });
    expect(saveSpy).not.toHaveBeenCalled();

    const img23 = (await hub.api.labelImages('lb_51d0', { ids: ['23'] })).images[0]!;
    reviewGate.resolve({ ...img23, reviewed: true });
    await tick(10);
    env.unmount();
    reviewSpy.mockRestore();
    saveSpy.mockRestore();

    await openEditor(env, '1', 'lb_51d0');
    const one = (await hub.api.labelImages('lb_51d0', { ids: ['1'] })).images[0]!;
    const saveGate = deferred<LabelImage>();
    vi.spyOn(hub.api, 'updateLabelImage').mockReturnValue(saveGate.promise);
    click(inEditor('Add box'));
    pressKey('j');
    click(button('Save', asking()!));
    hub.epoch++;
    flushSync();
    saveGate.resolve({ ...one, status: 'labeled', source: 'manual', reviewed: true });
    await tick(10);
    flushSync();
    expect(router.route.query.get('image')).toBe('1');
  });
});
