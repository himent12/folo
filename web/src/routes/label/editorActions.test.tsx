// @vitest-environment happy-dom
// Labeling editor actions & history tests: external-change conflicts (#318/#334), Ctrl+S/Enter, stale ?image=, browser Back/Forward, locked draft R11, 1–9/U/D/P shortcuts, undo depth tooltips, and EditorHints.
import { flush as flushSync, signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { boxRevision } from '$lib/label';
import { parse, router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import LabelJobPage from '../LabelJob';
import { EditorHints } from './EditCanvas';
import {
  addBox, asking, boxBtn, boxCount, button, byAria, captureLabelStream, click, deferred, editor,
  editorStatus, footer, holdApiMethod, inEditor, loadEditorImage, mockSoleImage, noteInput, openEditor, pressKey,
  q, qa, removeDialog, until, useLabelDom,
} from './testHelpers';

const env = useLabelDom();
const hash = () => decodeURIComponent(location.hash);
const chips = () => qa<HTMLButtonElement>('.class-keys button.ck', editor()!);
const hoverTip = (el: Element) => {
  el.dispatchEvent(new PointerEvent('pointerenter', { bubbles: true })); vi.advanceTimersByTime(500);
  const text = document.getElementById('folo-tooltip')?.textContent ?? '';
  el.dispatchEvent(new PointerEvent('pointerleave', { bubbles: true })); vi.advanceTimersByTime(200);
  return text;
};
function holdLoad() {
  const gate = deferred<boolean>(), list = hub.api.labelImages.bind(hub.api);
  const spy = vi.spyOn(hub.api, 'labelImages').mockImplementation((...a) => a[1]?.ids ? gate.promise.then((ok) => (ok ? list(...a) : Promise.reject(new Error('down')))) : list(...a));
  return { spy, go: () => gate.resolve(true), fail: () => gate.resolve(false) };
}
async function openFromGrid(job = 'lb_7c21') {
  const at = `#/datasets/label/${job}`;
  history.replaceState(history.state, '', at); router.route = parse(at); env.open(LabelJobPage);
  const cell = await until(() => env.target.querySelector<HTMLElement>('[data-i="0"]'), 'grid tile');
  const depth = history.length; cell.click();
  await until(() => hash().includes('image=') && editor()?.open, 'editor open');
  await loadEditorImage();
  return { depth };
}

describe('Editor external-change conflicts (#318/#334), keyboard saves, and stale links', () => {
  it('requires a decoded image for approval and edits, and keeps the draft across a retry', async () => {
    vi.spyOn(hub, 'suspect').mockResolvedValue(false);
    const review = vi.spyOn(hub.api, 'reviewLabelImage'), save = vi.spyOn(hub.api, 'updateLabelImage');
    await openEditor(env, '23', 'lb_51d0');
    const fail = () => {
      q('.canvas img', editor()!).dispatchEvent(new Event('error')); flushSync();
      expect(inEditor('Retry')).toBeDefined();
      expect(inEditor('Add box')?.disabled).toBe(true);
      expect(inEditor('Looks right')).toBeUndefined();
      expect(byAria('Next image').disabled).toBe(false);
    };
    const count = boxCount();
    expect(inEditor('Looks right')).toBeDefined();
    fail();
    pressKey('Enter'); pressKey('p'); pressKey('d'); pressKey('s', { ctrlKey: true });
    expect(review).not.toHaveBeenCalled();
    expect(save).not.toHaveBeenCalled();
    expect(boxCount()).toBe(count);
    const retry = inEditor('Retry')!;
    retry.focus();
    click(retry);
    expect(inEditor('Add box')?.disabled).toBe(true);
    await loadEditorImage();
    expect(document.activeElement).toBe(q('.canvas-box', editor()!));
    expect(pressKey('Enter', { repeat: true }, document.activeElement!).defaultPrevented).toBe(true);
    expect(review).not.toHaveBeenCalled();
    addBox();
    expect(boxCount()).toBe(count + 1);
    fail();
    expect(inEditor('Save')?.disabled).toBe(true);
    pressKey('Delete'); pressKey('z', { ctrlKey: true }); pressKey('Enter');
    expect(save).not.toHaveBeenCalled();
    inEditor('Retry')!.focus();
    click(inEditor('Retry'));
    byAria('Next image').focus();
    await loadEditorImage();
    expect(document.activeElement).toBe(byAria('Next image'));
    expect(pressKey('Enter', { repeat: true }, document.body).defaultPrevented).toBe(true);
    expect(save).not.toHaveBeenCalled();
    expect(boxCount()).toBe(count + 1);
    expect(inEditor('Save')?.disabled).toBe(false);
    expect(footer()).toMatch(/Unsaved changes/);
  });

  it('requires a fresh Enter after approval even when the next image is already decoded', async () => {
    const review = vi.spyOn(hub.api, 'reviewLabelImage'), save = vi.spyOn(hub.api, 'updateLabelImage');
    await openEditor(env, '23', 'lb_51d0');
    const canvas = () => q('.canvas-box', editor()!);
    expect(pressKey('Enter', {}, canvas()).defaultPrevented).toBe(true);
    await vi.waitFor(() => expect(router.route.query.get('image')).toBe('24'));
    await loadEditorImage();
    expect(pressKey('Enter', { repeat: true }, canvas()).defaultPrevented).toBe(true);
    expect(pressKey('Enter', { repeat: true }, inEditor('Looks right')!).defaultPrevented).toBe(true);
    addBox();
    expect(pressKey('Enter', { repeat: true }, canvas()).defaultPrevented).toBe(true);
    expect(review).toHaveBeenCalledTimes(1);
    expect(save).not.toHaveBeenCalled();
    expect(router.route.query.get('image')).toBe('24');
    expect(pressKey('Enter', {}, canvas()).defaultPrevented).toBe(true);
    await vi.waitFor(() => expect(router.route.query.get('image')).toBe('25'));
    expect(save).toHaveBeenCalledTimes(1);
  });

  async function clearedUntold() {
    const events = captureLabelStream();
    await openEditor(env, '23', 'lb_51d0'); await events.ready();
    const shown = boxCount(); expect(shown).toBeGreaterThan(0);
    events.hold();
    await hub.api.updateLabelImage('lb_51d0', '23', []);
    await hub.api.reviewLabelImage('lb_51d0', '23', false);
    return { events, shown };
  }

  it('refuses stale Looks right and Save, reloads or reports load failure, and tracks -0 revisions', async () => {
    await openEditor(env, '23', 'lb_51d0');
    const shown = boxCount(); expect(shown).toBeGreaterThan(0);
    const review = holdApiMethod('reviewLabelImage');
    click(inEditor('Looks right'));
    await hub.api.updateLabelImage('lb_51d0', '23', []); await review.real('lb_51d0', '23', false);
    await until(() => boxCount() === 0, 'boxes cleared');
    review.go(); await until(() => /Changed elsewhere/.test(editorStatus()), 'changed elsewhere');
    expect([review.spy.mock.calls[0]![3], router.route.query.get('image'), !!inEditor('Looks right')]).toEqual([expect.stringMatching(new RegExp(`^${shown}-`)), '23', true]);
    expect((await hub.api.labelImages('lb_51d0', { limit: 23 })).images[22]).toMatchObject({ id: '23', boxes: [], reviewed: false });

    env.resetSubcase();
    await openEditor(env, '1');
    const save = holdApiMethod('updateLabelImage');
    addBox(); click(inEditor('Save'));
    const theirs = [{ class: 0, x1: 1, y1: 1, x2: 20, y2: 20 }, { class: 1, x1: 30, y1: 30, x2: 60, y2: 60 }];
    await save.real('lb_7c21', '1', theirs); save.go();
    await until(() => /Changed elsewhere while you edited/.test(editorStatus()), 'conflict status');
    expect((await hub.api.labelImages('lb_7c21', { limit: 1 })).images[0]!.boxes).toEqual(theirs);
    expect([boxCount(), footer()]).toEqual([1, expect.stringMatching(/Unsaved changes/)]);
    click(inEditor('Discard')); expect(boxCount()).toBe(2);

    env.resetSubcase();
    const untold = await clearedUntold(), load = holdLoad();
    click(inEditor('Looks right'));
    await vi.waitFor(() => expect(load.spy).toHaveBeenCalledWith('lb_51d0', { ids: ['23'] }));
    flushSync(); expect([/Changed elsewhere/.test(editorStatus()), boxCount()]).toEqual([false, untold.shown]);
    load.go(); await until(() => /Changed elsewhere.*Check the labels shown now/.test(editorStatus()), 'reloaded status');
    expect([boxCount(), router.route.query.get('image')]).toEqual([0, '23']);
    untold.events.release(); flushSync();
    expect([boxCount(), !!inEditor('Looks right')]).toEqual([0, true]);

    env.resetSubcase();
    const failed = await clearedUntold();
    holdLoad().fail(); click(inEditor('Looks right'));
    await until(() => /Changed elsewhere.*could not be loaded/.test(editor()!.querySelector('[role="alert"]')?.textContent ?? ''), 'load failed');
    expect([/shown now/.test(editor()!.textContent ?? ''), boxCount()]).toEqual([false, failed.shown]);

    env.resetSubcase();
    const events = captureLabelStream();
    await openEditor(env, '23', 'lb_51d0'); await events.ready();
    const img = (await hub.api.labelImages('lb_51d0', { ids: ['23'] })).images[0]!;
    const zero = { ...img, boxes: img.boxes.map((b, i) => (i ? b : { ...b, x1: 0 })) };
    const negZero = { ...zero, boxes: zero.boxes.map((b, i) => (i ? b : { ...b, x1: -0 })) };
    expect(boxRevision(negZero.boxes)).not.toBe(boxRevision(zero.boxes));
    for (const next of [zero, negZero]) { events.send(next); await new Promise((r) => requestAnimationFrame(r)); flushSync(); }
    const revSpy = vi.spyOn(hub.api, 'reviewLabelImage').mockImplementation(async (_job, _id, reviewed, exp) => {
      if (exp !== boxRevision(negZero.boxes)) throw new ApiError(409, 'label_boxes_changed', 'other boxes');
      return { ...negZero, reviewed };
    });
    click(inEditor('Looks right'));
    await until(() => router.route.query.get('image') !== '23', 'advanced image');
    expect(revSpy).toHaveBeenCalledTimes(1);
  });

  it('saves with Ctrl+S (stays) or Enter (advances), and drops stale ?image= links with a toast', async () => {
    await openEditor(env, '23', 'lb_51d0');
    const sent = vi.spyOn(hub.api, 'updateLabelImage');
    expect([pressKey('s', { ctrlKey: true }).defaultPrevented, sent.mock.calls.length]).toEqual([true, 0]);
    addBox();
    expect([footer(), pressKey('s', { metaKey: true }).defaultPrevented]).toEqual([expect.stringMatching(/Unsaved changes\. .* saves them and opens the next image to review\./), true]);
    await vi.waitFor(() => expect(sent).toHaveBeenCalledTimes(1));
    await until(() => /^Reviewed\./.test(footer()), 'reviewed footer');
    expect(router.route.query.get('image')).toBe('23');

    env.resetSubcase();
    await openEditor(env, '23', 'lb_51d0'); addBox();
    expect(pressKey('Enter').defaultPrevented).toBe(true);
    await vi.waitFor(() => expect(router.route.query.get('image')).toBe('24'));
    const img = (await hub.api.labelImages('lb_51d0', { limit: 24 })).images[22]!;
    expect(img).toMatchObject({ id: '23', source: 'manual', reviewed: true });
    expect(img.boxes.length).toBeGreaterThan(0);

    env.resetSubcase();
    const at = '#/datasets/label/lb_7c21?image=img_gone';
    history.replaceState(null, '', at); router.route = parse(at);
    const info = vi.spyOn(toast, 'info');
    env.open(LabelJobPage);
    await until(() => document.querySelector('.grid, [role=grid], .tile, .empty, .tiles') && router.route.query.get('image') === null, 'stale image dropped');
    expect([!!editor()?.open, info.mock.calls.length > 0]).toEqual([false, true]);
  });
});

describe('Editor browser history and locked-draft protection (R11)', () => {
  it('manages grid push/Back/Forward/direct-link close and sole-image removal history', async () => {
    const { depth } = await openFromGrid();
    expect(history.length).toBe(depth + 1);
    pressKey('j'); await until(() => router.route.query.get('image') === '2', 'image 2');
    expect(history.length).toBe(depth + 1);
    const back1 = vi.spyOn(history, 'back');
    byAria('Close').click(); expect(back1).toHaveBeenCalledOnce();
    await until(() => hash() === '#/datasets/label/lb_7c21', 'returned to job');
    expect(editor()?.open).toBeFalsy();

    env.resetSubcase();
    await openFromGrid();
    history.back(); await until(() => hash() === '#/datasets/label/lb_7c21', 'closed on back');
    expect(editor()?.open).toBeFalsy();
    history.forward(); await until(() => hash().includes('image=') && editor()?.open, 'reopened on forward');
    const back2 = vi.spyOn(history, 'back'), replace = vi.spyOn(history, 'replaceState');
    byAria('Close').click();
    expect([back2.mock.calls.length, replace.mock.calls.length]).toEqual([1, 0]);
    await until(() => hash() === '#/datasets/label/lb_7c21', 'closed via back');

    env.resetSubcase();
    await openEditor(env, '1');
    const back3 = vi.spyOn(history, 'back');
    byAria('Close').click(); expect(back3).not.toHaveBeenCalled();
    await until(() => hash() === '#/datasets/label/lb_7c21', 'replaced in place');

    for (const dirty of [false, true]) {
      env.resetSubcase();
      mockSoleImage(); await openFromGrid();
      if (dirty) { addBox(); expect(footer()).toMatch(/Unsaved changes/); }
      const back = vi.spyOn(history, 'back'), info = vi.spyOn(toast, 'info');
      click(inEditor('Remove image'));
      (await until(() => removeDialog() && button('Remove image', removeDialog()!), 'remove confirm')).click();
      await until(() => hash() === '#/datasets/label/lb_7c21', 'returned to grid');
      expect([asking(), !!editor()?.open, back.mock.calls.length, info.mock.calls.length]).toEqual([undefined, false, 1, 0]);
      if (!dirty) {
        back.mockClear(); history.forward();
        await vi.waitFor(() => expect(info).toHaveBeenCalledWith('Image not in this job', '1 has been removed from it.'));
        await until(() => hash() === '#/datasets/label/lb_7c21', 'scrubbed forward');
        expect(back).not.toHaveBeenCalled();
      }
    }
  });

  it('guards unsaved edits when another tab starts relabeling, unlocks Save after, and supports explicit discard (R11)', async () => {
    const lockDirtyImage5 = async () => {
      const sse = captureLabelStream();
      await openEditor(env, '5', 'lb_51d0'); await sse.ready();
      const orig = (await hub.api.labelImages('lb_51d0', { ids: ['5'] })).images[0]!;
      const before = boxCount(); expect(before).toBeGreaterThan(0);
      click(boxBtn()); pressKey('Delete'); expect(boxCount()).toBe(before - 1);
      sse.send({ ...orig, status: 'labeling' });
      await until(() => editor()!.textContent?.includes('The agent is labeling this image'), 'locked');
      return { sse, orig, before };
    };

    const { sse, orig, before } = await lockDirtyImage5();
    expect([boxCount(), inEditor('Save')!.disabled, footer().includes('saves them')]).toEqual([before - 1, true, false]);
    const saveSpy = vi.spyOn(hub.api, 'updateLabelImage');
    pressKey('s', { ctrlKey: true }); pressKey('Enter'); expect(saveSpy).not.toHaveBeenCalled();

    const triggerAndCheck = (trigger: () => void, checkCopy = false) => {
      trigger(); expect(asking()).toBeDefined();
      if (checkCopy) expect(asking()!.textContent).toContain('The agent is labeling this image right now');
      expect([button('Save', asking()!)!.disabled, button('Discard changes', asking()!)!.disabled]).toEqual([true, false]);
      click(byAria('Close', asking()!));
      expect([asking(), router.route.query.get('image'), boxCount()]).toEqual([undefined, '5', before - 1]);
    };
    triggerAndCheck(() => click(q<HTMLButtonElement>('header button[aria-label="Close"]', editor()!)), true);
    triggerAndCheck(() => (editor()!.dispatchEvent(new Event('cancel', { cancelable: true })), flushSync()));
    triggerAndCheck(() => pressKey('j'));
    triggerAndCheck(() => pressKey('k'));
    triggerAndCheck(() => (router.go('/datasets/label/lb_51d0'), flushSync()));

    const unload = new Event('beforeunload', { cancelable: true });
    window.dispatchEvent(unload); expect(unload.defaultPrevented).toBe(true);

    sse.send({ ...orig, status: 'labeled' });
    await until(() => !inEditor('Save')!.disabled, 'unlocked');
    click(inEditor('Save'));
    await until(() => saveSpy.mock.calls.length === 1 && !footer().includes('Unsaved changes'), 'saved after unlock');
    expect(saveSpy.mock.calls[0]![2]).toHaveLength(before - 1);

    env.resetSubcase();
    await lockDirtyImage5();
    const saveSpy2 = vi.spyOn(hub.api, 'updateLabelImage');
    click(q<HTMLButtonElement>('header button[aria-label="Close"]', editor()!));
    click(button('Discard changes', asking()!));
    await until(() => router.route.query.get('image') === null, 'editor closed');
    expect([asking(), saveSpy2.mock.calls.length]).toEqual([undefined, 0]);
  });
});

describe('Editor keyboard ergonomics (1–9, Undo tooltips, EditorHints, U, D, P)', () => {
  it('supports 1–9 quick class selection/reclassification, live undo/redo depth tooltips, and locked tooltips', async () => {
    await openEditor(env, '1');
    expect(chips().length).toBeGreaterThanOrEqual(2);
    expect([editor()!.querySelector('.class-keys')?.hasAttribute('data-scrolls'), editor()!.querySelector('.key-strip')?.textContent?.includes('Undo'), chips()[0]!.getAttribute('aria-pressed')]).toEqual([true, true, 'true']);
    pressKey('2'); expect(chips()[1]!.getAttribute('aria-pressed')).toBe('true');
    addBox();
    const firstBoxLabel = () => editor()!.querySelector('.boxes button.on')?.getAttribute('aria-label') ?? '';
    const [firstClass, secondClass] = [0, 1].map((i) => chips()[i]!.querySelector('.cname')!.textContent!.trim());
    expect(firstBoxLabel()).toContain(secondClass);
    pressKey('1'); expect([firstBoxLabel().includes(firstClass!), chips()[0]!.getAttribute('aria-pressed')]).toEqual([true, 'true']);
    click(chips()[1]); expect(firstBoxLabel()).toContain(secondClass);
    const note = noteInput(); note.focus();
    expect([pressKey('1', {}, note).defaultPrevented, firstBoxLabel().includes(secondClass!)]).toEqual([false, true]);

    env.resetSubcase();
    vi.useFakeTimers();
    await openEditor(env, '1');
    const undoBtn = byAria('Undo'), redoBtn = byAria('Redo');
    const depth = () => editor()!.querySelector('.hist-depth')?.textContent?.trim();
    expect([undoBtn.disabled, redoBtn.disabled, undoBtn.parentElement!.classList.contains('off'), redoBtn.parentElement!.classList.contains('off'), depth()]).toEqual([true, true, true, true, undefined]);
    expect(hoverTip(undoBtn.parentElement!)).toContain('Nothing to undo');
    addBox(); pressKey('2');
    expect([undoBtn.parentElement!.classList.contains('off'), redoBtn.parentElement!.classList.contains('off'), depth()]).toEqual([false, true, 'History: 2 undo · 0 redo']);
    click(undoBtn); expect([depth(), hoverTip(undoBtn.parentElement!)]).toEqual(['History: 1 undo · 1 redo', expect.stringContaining('Undo (1 step)')]);
    click(undoBtn); expect([depth(), redoBtn.parentElement!.classList.contains('off'), hoverTip(redoBtn.parentElement!)]).toEqual(['History: 0 undo · 2 redo', false, expect.stringContaining('Redo (2 steps)')]);
    addBox(); expect([depth(), redoBtn.parentElement!.classList.contains('off')]).toEqual(['History: 1 undo · 0 redo', true]);

    env.resetSubcase();
    vi.useFakeTimers();
    const orig = env.api.labelImages.bind(env.api);
    vi.spyOn(env.api, 'labelImages').mockImplementation(async (jobId, query) => {
      const page = await orig(jobId, query);
      return { ...page, images: page.images.map((im) => (im.id === '1' ? { ...im, status: 'labeling' as const } : im)) };
    });
    await openEditor(env, '1');
    expect(chips()[0]!.disabled).toBe(true);
    pressKey('2');
    const undoWrap = byAria('Undo').parentElement!;
    expect([chips()[0]!.getAttribute('aria-pressed'), undoWrap.classList.contains('off'), hoverTip(undoWrap)]).toEqual(['true', true, expect.stringContaining('Undo unavailable while the agent is labeling')]);
  });

  it('scrolls EditorHints active class into view, caps at 9, hides hints on touch, and handles U next-unlabeled', async () => {
    const active = signal(0);
    env.mount(() => <EditorHints classes={Array.from({ length: 10 }, (_, i) => `c${i + 1}`)} activeClass={active.get()} hasSelection={false} disabled={false} touch={false} onselectclass={() => {}} />);
    const strip = q<HTMLDivElement>('.class-keys', env.target), allChips = qa<HTMLButtonElement>('button.ck', strip);
    expect([allChips.length, env.target.querySelector('.key-strip')?.getAttribute('role')]).toEqual([9, 'group']);
    Object.defineProperty(strip, 'clientWidth', { configurable: true, value: 300 });
    Object.defineProperty(strip, 'scrollWidth', { configurable: true, value: 900 });
    strip.scrollLeft = 0; strip.getBoundingClientRect = () => new DOMRect(0, 0, 300, 32);
    allChips.forEach((chip, i) => { chip.getBoundingClientRect = () => new DOMRect(i * 100 - strip.scrollLeft, 0, 90, 28); });
    active.set(8); flushSync(); expect(strip.scrollLeft).toBeGreaterThanOrEqual(590); expect(strip.scrollLeft).toBeLessThanOrEqual(600);
    active.set(0); flushSync(); expect(strip.scrollLeft).toBe(0);

    env.mount(() => <EditorHints classes={[]} activeClass={0} hasSelection={false} disabled={false} touch onselectclass={() => {}} />);
    expect([env.target.querySelector('.class-keys'), env.target.querySelector('.key-strip')]).toEqual([null, null]);
    env.mount(() => <EditorHints classes={['A', 'B']} activeClass={0} hasSelection={false} disabled={false} touch onselectclass={() => {}} />);
    expect([qa('.class-keys button.ck', env.target).length, env.target.querySelector('.class-keys .kbd'), env.target.querySelector('.key-strip')]).toEqual([2, null, null]);

    env.resetSubcase();
    const statuses = ['pending', 'labeled', 'labeling', 'failed', 'labeled'] as const;
    const orig = env.api.labelImages.bind(env.api);
    vi.spyOn(env.api, 'labelImages').mockImplementation(async (jobId, query) => {
      const page = await orig(jobId, query);
      return { ...page, total: 5, images: page.images.slice(0, 5).map((im, i) => ({ ...im, status: statuses[i]! })) };
    });
    await openEditor(env, '1');
    expect([editor()!.querySelector('.key-strip')?.textContent?.includes('Next unlabeled'), pressKey('u').defaultPrevented]).toEqual([true, true]);
    await until(() => router.route.query.get('image') === '4', 'jumped to 4');
    expect(pressKey('U').defaultPrevented).toBe(true);
    await until(() => router.route.query.get('image') === '1', 'wrapped to 1');

    env.resetSubcase();
    await openEditor(env, '1');
    const note = noteInput(); note.focus();
    expect([pressKey('u', {}, note).defaultPrevented, router.route.query.get('image')]).toEqual([false, '1']);
    addBox();
    expect([pressKey('u').defaultPrevented, !!asking(), router.route.query.get('image')]).toEqual([true, true, '1']);
    env.resetSubcase();
    await openEditor(env, '1', 'lb_51d0');
    expect([pressKey('u').defaultPrevented, router.route.query.get('image'), editor()!.querySelector('[role="status"]')?.textContent]).toEqual([true, '1', expect.stringContaining('No more unlabeled images')]);
  });

  it('supports Duplicate (D) and Copy prev (P) across filters, undo/redo, and pending-save errors', async () => {
    await openEditor(env, '1');
    expect(editor()!.querySelector('.key-strip')?.textContent).toMatch(/Duplicate.*Copy prev/);
    pressKey('d'); expect(boxCount()).toBe(0);
    addBox(); click(q<HTMLButtonElement>('[data-duplicate-box]', editor()!));
    expect([boxCount(), footer().includes('Unsaved changes')]).toEqual([2, true]);
    expect([pressKey('d').defaultPrevented, boxCount(), pressKey('d', { repeat: true }).defaultPrevented, boxCount()]).toEqual([true, 3, true, 3]);
    const note = noteInput(); note.focus();
    expect([pressKey('d', {}, note).defaultPrevented, boxCount()]).toEqual([false, 3]);
    note.blur(); pressKey('z', { ctrlKey: true }); expect(boxCount()).toBe(2);
    pressKey('z', { ctrlKey: true, shiftKey: true }); expect(boxCount()).toBe(3);

    env.resetSubcase();
    await openEditor(env, '1');
    expect(q<HTMLButtonElement>('[data-copy-prev]', editor()!).disabled).toBe(true);
    addBox(); pressKey('d'); click(inEditor('Save'));
    await until(() => !footer().includes('Unsaved changes'), 'saved');
    pressKey('j'); await until(() => router.route.query.get('image') === '2', 'image 2');
    await loadEditorImage();
    const copyBtn2 = q<HTMLButtonElement>('[data-copy-prev]', editor()!);
    expect([boxCount(), copyBtn2.disabled, copyBtn2.textContent?.includes('(2)')]).toEqual([0, false, true]);
    click(copyBtn2);
    expect([boxCount(), footer().includes('Unsaved changes'), editorStatus().includes('Copied 2 boxes')]).toEqual([2, true, true]);
    pressKey('p'); expect([boxCount(), editorStatus().includes('Already copied')]).toEqual([2, true]);
    pressKey('z', { ctrlKey: true });
    expect([boxCount(), footer().includes('Unsaved changes'), editorStatus().includes('Already copied')]).toEqual([0, false, false]);
    expect([pressKey('P').defaultPrevented, boxCount()]).toEqual([true, 2]);

    env.resetSubcase();
    await hub.api.updateLabelImage('lb_7c21', '1', [{ class: 0, x1: 20, y1: 20, x2: 120, y2: 120 }]);
    await openEditor(env, '2', 'lb_7c21', '&show=pending');
    const copyBtn = q<HTMLButtonElement>('[data-copy-prev]', editor()!);
    expect([copyBtn.disabled, copyBtn.textContent?.includes('(1)')]).toEqual([false, true]);
    click(copyBtn); expect(boxCount()).toBe(1);

    env.resetSubcase();
    await hub.api.updateLabelImage('lb_7c21', '1', [{ class: 0, x1: 20, y1: 20, x2: 120, y2: 120 }]);
    await openEditor(env, '2', 'lb_7c21');
    const fail = deferred<never>();
    vi.spyOn(hub.api, 'updateLabelImage').mockReturnValue(fail.promise);
    addBox(); click(inEditor('Save')); pressKey('p'); fail.reject(new Error('disk full'));
    await until(() => editor()!.querySelector('[role="alert"]')?.textContent?.includes('Could not save the boxes'), 'save error');
    pressKey('z', { ctrlKey: true });
    expect(editor()!.querySelector('[role="alert"]')?.textContent ?? '').toContain('Could not save the boxes');
  });
});
