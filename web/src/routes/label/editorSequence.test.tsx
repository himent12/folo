// @vitest-environment happy-dom
// Labeling editor sequence accelerators: Duplicate selected box (`D`) and Copy previous frame boxes (`P`).
import { describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { router } from '$lib/router';
import { adaptBoxesToImage, duplicateBox, previousLabeledImage } from './boxEdit';
import {
  boxCount, click, deferred, editor, editorStatus, footer, inEditor, makeLabelImage,
  openEditor, pressKey, q, until, useLabelDom,
} from './testHelpers';

const env = useLabelDom();

describe('boxEdit sequence helpers', () => {
  it('duplicates a box with a visible offset and flips direction near the bottom-right corner', () => {
    const mid = duplicateBox({ class: 1, x1: 100, y1: 100, x2: 200, y2: 180 }, 640, 480);
    expect(mid.class).toBe(1);
    expect([mid.x1 > 100, mid.y1 > 100, mid.x2 - mid.x1, mid.y2 - mid.y1]).toEqual([true, true, 100, 80]);

    const corner = duplicateBox({ class: 0, x1: 540, y1: 400, x2: 640, y2: 480 }, 640, 480);
    expect([corner.x1 < 540, corner.y1 < 400, corner.x2 <= 640, corner.y2 <= 480]).toEqual([true, true, true, true]);
  });

  it('scales boxes across different image dimensions and filters invalid classes or tiny boxes', () => {
    const out = adaptBoxesToImage(
      [
        { class: 0, x1: 100, y1: 50, x2: 200, y2: 150 },
        { class: 9, x1: 10, y1: 10, x2: 50, y2: 50 },
        { class: 1, x1: 10, y1: 10, x2: 10.5, y2: 10.5 },
      ],
      400, 200, 800, 400, 3,
    );
    expect(out).toEqual([{ class: 0, x1: 200, y1: 100, x2: 400, y2: 300 }]);
  });

  it('finds the nearest preceding image with boxes in the active filter, falling back to full job order', () => {
    const all = [
      makeLabelImage({ id: '1', status: 'labeled', source: 'manual', boxes: [{ class: 0, x1: 10, y1: 10, x2: 50, y2: 50 }] }),
      makeLabelImage({ id: '2', status: 'labeled', source: 'manual', boxes: [] }),
      makeLabelImage({ id: '3', status: 'pending', boxes: [] }),
    ];
    expect(previousLabeledImage(all, [all[2]!], '3')?.id).toBe('1');
    expect(previousLabeledImage(all, all, '1')).toBeNull();
  });
});

describe('Labeling editor: Duplicate box (D) and Copy previous frame boxes (P)', () => {
  it('duplicates the selected box via button and D key, integrates with undo/redo and dirty state, and guards inputs', async () => {
    await openEditor(env, '1');
    expect(editor()!.querySelector('.key-strip')?.textContent).toMatch(/Duplicate.*Copy prev/);

    pressKey('d');
    expect(boxCount()).toBe(0);

    click(inEditor('Add box'));
    expect(boxCount()).toBe(1);
    click(q<HTMLButtonElement>('[data-duplicate-box]', editor()!));
    expect(boxCount()).toBe(2);
    expect(footer()).toContain('Unsaved changes');

    expect(pressKey('d').defaultPrevented).toBe(true);
    expect(boxCount()).toBe(3);
    expect(pressKey('d', { repeat: true }).defaultPrevented).toBe(true);
    expect(boxCount()).toBe(3);

    const noteInput = q<HTMLInputElement>('input[placeholder*="differently"]', editor()!);
    noteInput.focus();
    expect(pressKey('d', {}, noteInput).defaultPrevented).toBe(false);
    expect(boxCount()).toBe(3);

    noteInput.blur();
    pressKey('z', { ctrlKey: true });
    expect(boxCount()).toBe(2);
    pressKey('z', { ctrlKey: true, shiftKey: true });
    expect(boxCount()).toBe(3);
  });

  it('copies boxes from the previous labeled image via button and P key, disables cleanly when unavailable, and undoes in one step', async () => {
    await openEditor(env, '1');
    expect(q<HTMLButtonElement>('[data-copy-prev]', editor()!).disabled).toBe(true);

    click(inEditor('Add box'));
    pressKey('d');
    expect(boxCount()).toBe(2);
    click(inEditor('Save'));
    await until(() => !footer().includes('Unsaved changes'), 'saved');

    pressKey('j');
    await until(() => router.route.query.get('image') === '2', 'image 2');
    expect(boxCount()).toBe(0);
    const copyBtn2 = q<HTMLButtonElement>('[data-copy-prev]', editor()!);
    expect(copyBtn2.disabled).toBe(false);
    expect(copyBtn2.textContent).toContain('(2)');

    click(copyBtn2);
    expect(boxCount()).toBe(2);
    expect(footer()).toContain('Unsaved changes');
    expect(editorStatus()).toContain('Copied 2 boxes');

    pressKey('p');
    expect(boxCount()).toBe(2);
    expect(editorStatus()).toContain('Already copied');

    pressKey('z', { ctrlKey: true });
    expect(boxCount()).toBe(0);
    expect(footer()).not.toContain('Unsaved changes');
    expect(editorStatus()).not.toContain('Already copied');

    expect(pressKey('P').defaultPrevented).toBe(true);
    expect(boxCount()).toBe(2);
  });

  it('finds the previous labeled image even when viewing the Pending filter', async () => {
    await hub.api.updateLabelImage('lb_7c21', '1', [{ class: 0, x1: 20, y1: 20, x2: 120, y2: 120 }]);
    await openEditor(env, '2', 'lb_7c21', '&show=pending');
    const copyBtn = q<HTMLButtonElement>('[data-copy-prev]', editor()!);
    expect(copyBtn.disabled).toBe(false);
    expect(copyBtn.textContent).toContain('(1)');
    click(copyBtn);
    expect(boxCount()).toBe(1);
  });

  it('preserves a subsequent save error when P was pressed while save was pending', async () => {
    await hub.api.updateLabelImage('lb_7c21', '1', [{ class: 0, x1: 20, y1: 20, x2: 120, y2: 120 }]);
    await openEditor(env, '2', 'lb_7c21');
    const fail = deferred<never>();
    vi.spyOn(hub.api, 'updateLabelImage').mockReturnValue(fail.promise);

    click(inEditor('Add box'));
    click(inEditor('Save'));
    pressKey('p');
    fail.reject(new Error('disk full'));
    await until(() => editor()!.querySelector('[role="alert"]')?.textContent?.includes('Could not save the boxes'), 'save error');

    pressKey('z', { ctrlKey: true });
    expect(editor()!.querySelector('[role="alert"]')?.textContent ?? '').toContain('Could not save the boxes');
  });
});
