// @vitest-environment happy-dom
// End-to-end bindings, validation edge cases, and async Start navigation/draft guards for New run.
import { flush } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { MockApi } from '$lib/api/mock';
import type { TrainConfig } from '$lib/api/types';
import { parse, router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import { chooseOpt, mountRunNew, pressKey, setViewportWidth, submitForm, teardownRunNew, typeIn, until } from './testHelpers';

afterEach(teardownRunNew);

const open = (query = '') => mountRunNew({ query, stubRouterGo: true, waitFor: 'dataset' });
const checked = (root: ParentNode, group: string) => root.querySelector(`#${group} [aria-checked="true"]`)?.textContent?.trim();
const row = (root: ParentNode, k: string) =>
  [...root.querySelectorAll('.summary .rv')].find((r) => r.querySelector('.rv-k')?.textContent === k)?.querySelector('.rv-v')?.textContent;

async function start(api: MockApi, target: HTMLElement): Promise<TrainConfig> {
  const create = vi.spyOn(api, 'createRun');
  await submitForm(target);
  await until(() => create.mock.calls.length, 'the request');
  return create.mock.calls[0]![0];
}

function openAdvanced(target: HTMLElement) {
  const adv = target.querySelector<HTMLDetailsElement>('#sec-train details.advanced')!;
  adv.open = true;
  adv.dispatchEvent(new Event('toggle'));
  flush();
}

describe('New run: bindings', () => {
  it('keeps a typed run name through dataset and size changes, and sends it', async () => {
    const { api, target } = await open();
    typeIn(target, 'input#name', 'my-run');
    target.querySelector<HTMLInputElement>('input[name="dataset"]:not(:checked)')!.click();
    target.querySelector<HTMLInputElement>('input[name="arch"][value="folo-m"]')!.click();
    flush();
    expect(target.querySelector<HTMLInputElement>('input#name')!.value).toBe('my-run');
    expect((await start(api, target)).name).toBe('my-run');
  });

  it('is one dataset in the phone select and the cards, whichever is used', async () => {
    const { api, target } = await open();
    const other = target.querySelector<HTMLInputElement>('input[name="dataset"]:not(:checked)')!.value;
    chooseOpt(target, 'select#dataset-pick', other);
    expect(target.querySelector<HTMLInputElement>(`input[name="dataset"][value="${other}"]`)!.checked).toBe(true);
    expect(target.querySelector(`input[name="dataset"][value="${other}"]`)!.closest('.card')!.classList.contains('on')).toBe(true);
    const back = target.querySelector<HTMLInputElement>('input[name="dataset"]:not(:checked)')!;
    back.click();
    flush();
    expect(target.querySelector<HTMLSelectElement>('select#dataset-pick')!.value).toBe(back.value);
    expect((await start(api, target)).dataset_id).toBe(back.value);
  });

  it('moves the size with the arrow keys on the phone pick, the table rows following', async () => {
    setViewportWidth(390);
    const { api, target } = await open();
    expect(checked(target, 'arch-pick')).toBe('S');
    pressKey(target, '#arch-pick', 'ArrowRight');
    expect(checked(target, 'arch-pick')).toBe('M');
    expect(target.querySelector<HTMLInputElement>('input[name="arch"]:checked')!.value).toBe('folo-m');
    pressKey(target, '#arch-pick', 'Home');
    expect(checked(target, 'arch-pick')).toBe('N');
    expect(row(target, 'Model')).toBe('folo-n');
    expect((await start(api, target)).arch).toBe('folo-n');
  });

  it('moves batch and image size with the keyboard; a size picked by hand stays when the dataset changes', async () => {
    const { api, target } = await mountRunNew({ query: '?dataset=ds_shapes', stubRouterGo: true, waitFor: 'none' });
    const real = api.datasetImages.bind(api);
    vi.spyOn(api, 'datasetImages').mockImplementation(async (id, q) => {
      const r = await real(id, q);
      return { ...r, images: r.images.map((i) => ({ ...i, width: 320, height: 320 })) };
    });
    await until(() => checked(target, 'imgsz') === '320', 'the dataset’s own size');
    pressKey(target, '#batch', 'ArrowLeft');
    expect(checked(target, 'batch')).toBe('8');
    expect(row(target, 'Batch')).toBe('8');
    [...target.querySelectorAll<HTMLElement>('#imgsz [role="radio"]')].find((b) => b.textContent?.trim() === '480')!.click();
    flush();
    expect(row(target, 'Image size')).toBe('480 px');
    target.querySelector<HTMLInputElement>('input[name="dataset"]:not([value="ds_shapes"])')!.click();
    flush();
    await new Promise((r) => setTimeout(r, 50));
    flush();
    expect(checked(target, 'imgsz')).toBe('480');
    const config = await start(api, target);
    expect([config.batch, config.imgsz]).toEqual([8, 480]);
  });

  it('sends the optimizer, learning rate and seed as set in Advanced', async () => {
    const { api, target } = await open();
    openAdvanced(target);
    chooseOpt(target, 'select#opt', 'sgd');
    typeIn(target, 'input#lr0', '0.02');
    typeIn(target, 'input#seed', '7');
    expect(row(target, 'Optimizer')).toBe('SGD');
    const config = await start(api, target);
    expect([config.optimizer, config.lr0, config.seed]).toEqual(['sgd', 0.02, 7]);
  });

  it('sends any seed a browser holds exactly, names the limit past it, and refuses non-digit text', async () => {
    const { api, target } = await open();
    openAdvanced(target);
    const create = vi.spyOn(api, 'createRun');
    for (const bad of ['9007199254740992', '-1', '9007199254740990.5', '1e3', '5.0', '+5', '1,000', '']) {
      typeIn(target, 'input#seed', bad);
      expect(target.querySelector('#seed-error')!.textContent).toBe('A whole number from 0 to 9,007,199,254,740,991.');
    }
    typeIn(target, 'input#seed', '9007199254740990.5');
    await submitForm(target);
    expect(create).not.toHaveBeenCalled();

    for (const [raw, expected] of [['9007199254740991', 9007199254740991], [' 007 ', 7], ['4294967296', 4294967296]] as const) {
      typeIn(target, 'input#seed', raw);
      expect(target.querySelector('#seed-error')).toBeNull();
      create.mockClear();
      expect((await start(api, target)).seed).toBe(expected);
      await until(() => !target.querySelector<HTMLButtonElement>('button[type="submit"]')?.disabled, 'submit idle');
    }
  });

  it('says the learning rate is not used while the optimizer is Auto, which picks its own', async () => {
    const { target } = await open();
    const hint = () => {
      const id = target.querySelector<HTMLInputElement>('input#lr0')!.getAttribute('aria-describedby');
      return id ? target.querySelector(`#${id}`)?.textContent?.trim() : undefined;
    };
    expect(hint()).toBe('Not used with Auto, which picks 0.01. Choose an optimizer to set it.');
    const famBtn = [...target.querySelectorAll<HTMLButtonElement>('#sec-model .seg button')].find((b) => b.textContent?.includes('FOLO v2'));
    expect(famBtn).toBeTruthy();
    famBtn!.click();
    flush();
    expect(hint()).toBe('Not used with Auto, which picks 0.012. Choose an optimizer to set it.');
    const weightOpt = [...target.querySelector<HTMLSelectElement>('select#weights')!.options].find((o) => o.value !== 'none');
    expect(weightOpt).toBeTruthy();
    chooseOpt(target, 'select#weights', weightOpt!.value);
    expect(hint()).toBe('Not used with Auto, which picks 0.01. Choose an optimizer to set it.');
    chooseOpt(target, 'select#opt', 'adamw');
    expect(hint()).toBe('Warmup 3 epochs, then linear to 1%.');
  });

  it('edits the augmentation from its sliders, and Defaults puts every one back', async () => {
    const { api, target } = await open();
    target.querySelector<HTMLButtonElement>('.aug-toggle')!.click();
    flush();
    const slider = (label: string) => [...target.querySelectorAll('#sec-aug .slider')].find((s) => s.querySelector('label')?.textContent === label)!;
    const slide = (label: string, v: string) => {
      const input = slider(label).querySelector<HTMLInputElement>('input[type="range"]')!;
      input.value = v;
      input.dispatchEvent(new Event('input', { bubbles: true }));
      flush();
    };
    slide('Mosaic', '0.5');
    slide('Colour jitter (saturation)', '0.3');
    expect(slider('Mosaic').querySelector('output')?.textContent).toBe('0.50');
    expect([...target.querySelectorAll('.aug-line.wide-only .changed')].map((s) => s.textContent)).toEqual(['mosaic 0.5', 'colour 0.3']);
    typeIn(target, 'input#close', '3');
    const sent = (await start(api, target)).augment;
    expect([sent.mosaic, sent.hsv[1], sent.close_mosaic]).toEqual([0.5, 0.3, 3]);
    [...target.querySelectorAll<HTMLButtonElement>('#sec-aug .aug-actions button')].find((b) => b.textContent?.trim() === 'Defaults')!.click();
    flush();
    expect(slider('Mosaic').querySelector<HTMLInputElement>('input')!.value).toBe('1');
    expect(slider('Colour jitter (saturation)').querySelector<HTMLInputElement>('input')!.value).toBe('0.7');
    expect(target.querySelectorAll('.aug-line.wide-only .changed')).toHaveLength(0);
    typeIn(target, 'input#epochs', '8');
    expect(target.querySelector<HTMLInputElement>('input#close')!.value).toBe('4');
  });

  it('opens the Summary sheet from the dock, closes it on Keep editing or row jump, and shares steps state', async () => {
    const { target } = await open();
    const dialog = target.querySelector<HTMLDialogElement>('dialog')!;
    expect(dialog.open).toBe(false);
    target.querySelector<HTMLButtonElement>('.dock-est')!.click();
    flush();
    expect(dialog.open).toBe(true);
    [...dialog.querySelectorAll<HTMLButtonElement>('button')].find((b) => b.textContent?.trim() === 'Keep editing')!.click();
    flush();
    expect(dialog.open).toBe(false);
    target.querySelector<HTMLButtonElement>('.dock-est')!.click();
    flush();
    [...dialog.querySelectorAll<HTMLButtonElement>('.rv')].find((b) => b.querySelector('.rv-k')?.textContent === 'Epochs')!.click();
    flush();
    expect(dialog.open).toBe(false);

    const rail = target.querySelector<HTMLButtonElement>('.summary button.steps')!;
    rail.click();
    flush();
    expect(document.getElementById('rail-steps-why')).not.toBeNull();
    expect(document.getElementById('sheet-steps-why')).not.toBeNull();
    target.querySelector<HTMLButtonElement>('dialog button.steps')!.click();
    flush();
    expect(document.getElementById('rail-steps-why')).toBeNull();
    expect(rail.getAttribute('aria-expanded')).toBe('false');
  });
});

describe('New run: Start while the user moves on (round s2-runs)', () => {
  async function startHeld(api: MockApi, target: HTMLElement) {
    let answer!: () => Promise<void>;
    const real = api.createRun.bind(api);
    vi.spyOn(api, 'createRun').mockImplementation((c) => new Promise((ok, fail) => (answer = () => real(c).then(ok, fail))));
    await submitForm(target);
    await until(() => answer, 'the request');
    return answer;
  }
  const wentToRun = () => vi.mocked(router.go).mock.calls.some(([to]) => /^\/runs\/(?!new)/.test(String(to)));
  async function answered(answer: () => Promise<void>) {
    const shown = vi.spyOn(toast, 'success');
    await answer();
    await until(() => shown.mock.calls.length, 'the start’s toast');
    flush();
  }

  it('opens the new run when the form is still showing and clears its own draft', async () => {
    const { api, target } = await open();
    typeIn(target, 'input#name', 'first-form');
    expect(sessionStorage.getItem('folo.runNew.draft')).not.toBeNull();
    await answered(await startHeld(api, target));
    expect(wentToRun()).toBe(true);
    expect(sessionStorage.getItem('folo.runNew.draft')).toBeNull();
  });

  it('leaves the user where they went when leaving before answer or while the next chunk loads', async () => {
    const first = await open();
    const answer1 = await startHeld(first.api, first.target);
    router.route = parse('#/datasets');
    flush();
    await answered(answer1);
    expect(wentToRun()).toBe(false);
    first.view.unmount();

    const second = await open();
    const answer2 = await startHeld(second.api, second.target);
    const release = router.holdWhile((to) => to.name === 'datasets');
    try {
      router.route = parse('#/datasets');
      flush();
      expect(router.route.name).toBe('run-new');
      expect(second.target.querySelector('form')).not.toBeNull();
      await answered(answer2);
      expect(wentToRun()).toBe(false);
    } finally {
      release();
    }
  });

  it('a start answered after the user left and opened New run again keeps the new form and its draft', async () => {
    const first = await open();
    const answer = await startHeld(first.api, first.target);
    first.view.unmount();
    const second = await open();
    typeIn(second.target, 'input#name', 'second-form');
    await answered(answer);
    expect(wentToRun()).toBe(false);
    await until(() => {
      const draft = sessionStorage.getItem('folo.runNew.draft');
      return draft && JSON.parse(draft).name === 'second-form';
    }, 'the second form’s debounced draft');
  });

  it('refuses a learning rate the server reads as 0 or 10 (32-bit), s2-runs-3', async () => {
    const { target } = await open();
    for (const [v, bad] of [['1e-46', true], ['9.9999999999', true], ['1e-30', false], ['0.01', false]] as const) {
      typeIn(target, 'input#lr0', v);
      expect(target.querySelector<HTMLInputElement>('input#lr0')!.getAttribute('aria-invalid'), v).toBe(bad ? 'true' : null);
    }
  });

  it('keeps a hand-typed 0 -> 0.25 cloud time limit without snapping back to the default when the estimate updates', async () => {
    const { api, target } = await open();
    await until(() => target.querySelectorAll('select#runon option').length > 1, 'cloud connection options');
    chooseOpt(target, 'select#runon', target.querySelectorAll<HTMLOptionElement>('select#runon option')[1]!.value);
    const hours = await until(() => target.querySelector<HTMLInputElement>('input#hours'), 'Stop after input');
    await until(() => Number(hours.value) >= 1, 'default stop-after limit');
    await new Promise((r) => setTimeout(r, 400));
    flush();

    typeIn(target, 'input#hours', '0', false);
    expect(hours.value).toBe('0');
    expect(hours.getAttribute('aria-invalid')).toBe('true');

    typeIn(target, 'input#hours', '0.25');
    expect(hours.value).toBe('0.25');
    expect(hours.getAttribute('aria-invalid')).toBeNull();
    expect((await start(api, target)).compute?.max_hours).toBe(0.25);
  });
});
