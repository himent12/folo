// @vitest-environment happy-dom
import { flush, tick } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/index';
import { MockApi, type Scenario } from '$lib/api/mock';
import { page } from '$lib/shell/crumbs';
import { undescribedFields } from '$lib/ui/fieldA11y';
import { chooseOpt, mountRunNew, setViewportWidth, submitForm, teardownRunNew, typeIn, until } from './runnew/testHelpers';

afterEach(teardownRunNew);

const open = (query = '', scenario: Scenario = 'gpu-unplugged', api?: MockApi) =>
  mountRunNew({ query, scenario, api, waitFor: 'name' });

describe('New run: a device the server cannot use', () => {
  it('says so at the Device field in one line from the adapters it has, lists them again and keeps the form', async () => {
    const { api, target } = await open();
    await until(() => target.querySelector('select#device option[value="gpu:1"]'));
    const name = target.querySelector<HTMLInputElement>('input#name')!.value;
    chooseOpt(target, 'select#device', 'gpu:1');
    const create = vi.spyOn(api, 'createRun');
    await submitForm(target);
    const msg = await until(() => target.querySelector('#device-error'), 'the device error');
    expect(create).toHaveBeenCalledOnce();
    await until(() => msg.textContent === 'GPU 1 (gpu:1) is no longer available. Pick Auto, GPU 0 (gpu:0) or CPU.', 'the short line');
    const detail = target.querySelector('.dev-detail')!;
    expect(detail.querySelector('summary')?.textContent).toBe('Technical details');
    expect(detail.textContent).toContain('This machine has gpu:0 (NVIDIA GeForce RTX 4080 SUPER, vulkan), cpu');
    expect(detail.textContent).not.toContain('`');
    const opt = await until(() => {
      const o = target.querySelector<HTMLOptionElement>('select#device option[value="gpu:1"]');
      return o?.textContent?.includes('not found') ? o : null;
    });
    expect(opt.selected).toBe(true);
    expect(target.querySelector<HTMLInputElement>('input#name')!.value).toBe(name);
    expect([...target.querySelectorAll<HTMLButtonElement>('button[type="submit"]')].every((b) => b.disabled)).toBe(true);
    expect(target.querySelector('#start-why')?.textContent).toBe('Device: GPU 1 (gpu:1) is not available.');
    const starts = [...target.querySelectorAll<HTMLButtonElement>('.start button[type="submit"], .dock button[type="submit"]')];
    expect(starts.map((b) => b.getAttribute('aria-describedby'))).toEqual(['start-why', 'dock-why']);
    const sel = target.querySelector<HTMLSelectElement>('select#device')!;
    expect(sel.getAttribute('aria-invalid')).toBe('true');
    expect(sel.getAttribute('aria-describedby')).toBe('device-error');
    sel.blur();
    target.querySelector<HTMLButtonElement>('#start-why button')!.click();
    await until(() => document.activeElement === sel, 'focus on Device');
    [...target.querySelectorAll<HTMLButtonElement>('.dev-err button')].find((b) => b.textContent?.trim() === 'Use Auto')!.click();
    flush();
    expect(sel.value).toBe('auto');
    expect(target.querySelector('#device-error')).toBeNull();
    expect(target.querySelector('#start-why')).toBeNull();
    expect(sel.hasAttribute('aria-invalid')).toBe(false);
  });

  it('stops Start before the server for a GPU from the draft that the device list lacks', async () => {
    const api = new MockApi('gpu-unplugged', 0);
    const first = await open('', 'gpu-unplugged', api);
    await until(() => first.target.querySelector('select#device option[value="gpu:1"]'));
    chooseOpt(first.target, 'select#device', 'gpu:1');
    expect(first.target.querySelector('#device-error')).toBeNull();
    first.view.unmount();
    first.target.remove();
    (api as unknown as { state: { unplugged: boolean } }).state.unplugged = true;
    const create = vi.spyOn(api, 'createRun');
    const { target } = await open('', 'gpu-unplugged', api);
    expect(target.querySelector<HTMLSelectElement>('select#device')!.value).toBe('gpu:1');
    const msg = await until(() => target.querySelector('#device-error'), 'the device error');
    expect(msg.textContent).toBe('GPU 1 (gpu:1) is no longer available. Pick Auto, GPU 0 (gpu:0) or CPU.');
    expect(target.querySelector('.dev-detail')).toBeNull();
    expect([...target.querySelectorAll<HTMLButtonElement>('button[type="submit"]')].every((b) => b.disabled)).toBe(true);
    expect(target.querySelector('#start-why')?.textContent).toBe('Device: GPU 1 (gpu:1) is not available.');
    await submitForm(target);
    expect(create).not.toHaveBeenCalled();
    chooseOpt(target, 'select#device', 'gpu:0');
    expect(target.querySelector('#device-error')).toBeNull();
    expect(target.querySelector('#start-why')).toBeNull();
  });

  it('reads a copied run whose device is spelled another way the trainer accepts as the GPU the list names', async () => {
    const api = new MockApi('gpu-unplugged', 0);
    const run = api.run.bind(api);
    vi.spyOn(api, 'run').mockImplementation(async (id: string) => {
      const r = await run(id);
      return { ...r, config: { ...r.config, device: ' GPU:00' as typeof r.config.device } };
    });
    const { target } = await open('?from=run_a2f0', 'gpu-unplugged', api);
    await until(() => target.querySelector<HTMLSelectElement>('select#device')!.value === 'gpu:0', 'the copied device');
    expect(target.querySelector('#device-error')).toBeNull();
    expect(target.querySelector('#start-why')?.textContent ?? '').not.toContain('Device');
  });

  it('treats a 501 for a GPU from servers before device_not_found the same way', async () => {
    const { api, target } = await open();
    chooseOpt(target, 'select#device', 'gpu:0');
    vi.spyOn(api, 'createRun').mockRejectedValue(
      new ApiError(501, 'not_implemented', 'device gpu:0 cannot be used by this build', 'use device `cpu` (or `auto`, which falls back to the CPU)'),
    );
    await submitForm(target);
    const msg = await until(() => target.querySelector('#device-error'));
    expect(msg.textContent).toBe('This server cannot train on GPU 0 (gpu:0). Pick Auto or CPU.');
    expect(target.querySelector('.dev-detail p')?.textContent).toBe(
      'Device gpu:0 cannot be used by this build. Use device cpu (or auto, which falls back to the CPU).',
    );
  });
});

describe('New run after running out of GPU memory', () => {
  it('names what failed and what changed, and marks the changed field', async () => {
    const { target } = await open('?from=run_a2f0&batch=16');
    const note = await until(() => target.querySelector('.oom-note'));
    expect(note.textContent?.replace(/\s+/g, ' ')).toMatch(/shapes-hard-m ran out of GPU memory at batch 32\. Batch 16 still won't fit: ~26\.\d GiB of 16\.0 GiB\./);
    expect(target.querySelector('#batch [aria-checked="true"]')?.textContent?.trim()).toBe('16');
    expect(target.querySelector('#batch')!.closest('.field')!.querySelector('.with-was .was')?.textContent).toBe('was 32');
    expect(target.querySelector('#imgsz [aria-checked="true"]')?.textContent?.trim()).toBe('960');
    expect(target.querySelector('#imgsz')!.closest('.field')!.querySelector('.was')).toBeNull();
  });

  it('says "Now" with the figure only when the change fits (the run page retry link)', async () => {
    const { target } = await open('?from=run_a2f0&batch=8');
    const note = await until(() => (target.querySelector('.oom-note')?.textContent?.includes('Now') ? target.querySelector('.oom-note') : null), 'the note');
    expect(note!.textContent?.replace(/\s+/g, ' ')).toMatch(/at batch 32\. Now batch 8 · ~13\.\d GiB\./);
  });

  it("gives the figure and says the fit can't be checked where the GPU doesn't report its memory (memory_bytes 0)", async () => {
    const api = new MockApi('normal', 0);
    const sys = api.system.bind(api);
    vi.spyOn(api, 'system').mockImplementation(async () => ({ ...(await sys()), gpus: (await sys()).gpus.map((g) => ({ ...g, memory_bytes: 0 })) }));
    const { target } = await open('?from=run_a2f0&batch=16', 'normal', api);
    const note = await until(() => (target.querySelector('.oom-note')?.textContent?.includes('Now') ? target.querySelector('.oom-note') : null), 'the note');
    const text = note!.textContent!.replace(/\s+/g, ' ');
    expect(text).toMatch(/at batch 32\. Now batch 16 · ~[\d.]+ GiB · this GPU doesn't report its memory, so the fit can't be checked\./);
    expect(text).not.toContain("won't fit");
  });

  it('makes the change that fits the one primary while the settings are forecast not to fit, and Start a secondary', async () => {
    const { target } = await open('?from=run_a2f0&batch=16', 'normal');
    const fix = await until(() => [...target.querySelectorAll<HTMLElement>('.start .btn.primary')].find((b) => b.textContent?.includes('Use batch 8')), 'the fix');
    expect(fix.textContent).toMatch(/Use batch 8 · ~13\.\d GiB/);
    const startBtn = target.querySelector<HTMLButtonElement>('.start button[type="submit"]')!;
    expect(startBtn.className).toContain('secondary');
    expect(startBtn.getAttribute('aria-describedby')).toContain('rail-nofit');
    expect([...target.querySelectorAll('.dock .btn')].map((b) => b.textContent?.trim())).toEqual(['Use batch 8']);
    fix.click();
    flush();
    expect(target.querySelector('#batch [aria-checked="true"]')?.textContent?.trim()).toBe('8');
    await until(() => !target.querySelector('#rail-nofit'), 'the fit');
    await until(() => target.querySelector('.start button[type="submit"]')?.className.includes('primary'), 'Start as the primary');
    expect(target.querySelectorAll('.start .btn.primary')).toHaveLength(1);
  });

  it('finds the fit after a change is taken back before its estimate came in (settings A, then B, then A again)', async () => {
    const api = new MockApi('normal', 0);
    const real = api.estimateRun.bind(api);
    let release!: () => void;
    const held = new Promise<void>((r) => (release = r));
    const isA = (b: { arch: string; imgsz: number; batch: number }) => b.arch === 'folo-m' && b.imgsz === 960 && b.batch === 16;
    let answeredA = false;
    let fitAsks = 0;
    vi.spyOn(api, 'estimateRun').mockImplementation(async (b) => {
      if (isA(b)) return real(b).finally(() => (answeredA = true));
      if (answeredA) fitAsks++;
      await held;
      return real(b);
    });
    const { target } = await open('?from=run_a2f0&batch=16', 'normal', api);
    await until(() => fitAsks > 0, "A's fit, after A's estimate");
    expect(target.querySelector('.start .btn.primary')?.textContent?.trim()).toBe('Finding settings that fit');
    const batchTo = (v: string) => {
      [...target.querySelectorAll<HTMLElement>('#batch [role="radio"]')].find((o) => o.textContent?.trim() === v)!.click();
      flush();
    };
    batchTo('32');
    batchTo('16');
    release();
    const fix = await until(() => [...target.querySelectorAll<HTMLElement>('.start .btn.primary')].find((b) => b.textContent?.includes('Use batch 8')), 'the fit');
    expect(fix.textContent).toMatch(/Use batch 8 · ~13\.\d GiB/);
  });

  it("ignores an image size the trainer would reject and keeps the run's", async () => {
    const { target } = await open('?from=run_a2f0&imgsz=333');
    await until(() => target.querySelector('.oom-note'));
    expect(target.querySelector('#imgsz [aria-checked="true"]')?.textContent?.trim()).toBe('960');
    expect(target.querySelector('#imgsz')!.closest('.field')!.querySelector('.was')).toBeNull();
  });
});

describe('New run: short runs', () => {
  it('warns as the trainer does about a short run from scratch, and offers the epochs that clear it', async () => {
    const { target } = await open();
    expect(target.querySelector('.short')).toBeNull();
    typeIn(target, 'input#epochs', 5);
    const warn = await until(() => target.querySelector('.summary .short'));
    expect(warn.querySelector('p.callout')?.textContent).toContain('150 optimizer steps');
    expect(warn.querySelector('button.fix')).toBeNull();
    const more = warn.querySelector<HTMLButtonElement>('button.more')!;
    more.click();
    flush();
    expect(more.getAttribute('aria-expanded')).toBe('true');
    const text = warn.querySelector(`#${more.getAttribute('aria-controls')}`)!.textContent!.replace(/\s+/g, ' ');
    expect(text).toContain('Warmup takes 90 of the 150 optimizer steps');
    expect(text).not.toMatch(/lr0|warmup_epochs/);
    warn.querySelector<HTMLButtonElement>('button.fix')!.click();
    flush();
    expect(target.querySelector<HTMLInputElement>('input#epochs')!.value).toBe('7');
    expect(target.querySelector('.short')).toBeNull();
  });

  it('warns about a mostly-warmup run from trained weights too, but not about its length', async () => {
    const { target } = await open();
    await until(() => target.querySelectorAll('select#weights option').length > 1, 'weights to start from');
    chooseOpt(target, 'select#weights', target.querySelectorAll<HTMLOptionElement>('select#weights option')[1]!.value);
    typeIn(target, 'input#epochs', 5);
    const warn = await until(() => target.querySelector('.summary .short'));
    expect(warn.querySelector('p.callout span')?.textContent?.trim()).toBe('Mostly warmup: 90 of 150 optimizer steps.');
    warn.querySelector<HTMLButtonElement>('button.more')!.click();
    flush();
    expect(warn.textContent).not.toContain('Too short');
    expect(warn.textContent).toContain('Warmup takes 90 of the 150 optimizer steps');
    warn.querySelector<HTMLButtonElement>('button.fix')!.click();
    flush();
    expect(target.querySelector<HTMLInputElement>('input#epochs')!.value).toBe('6');
    expect(target.querySelector('.short')).toBeNull();
  });

  it('keeps mosaic in a short run: close mosaic is capped at half the run, as the trainer caps it', async () => {
    const { target } = await open();
    typeIn(target, 'input#epochs', 8);
    expect(target.querySelector<HTMLInputElement>('input#close')!.value).toBe('4');
    typeIn(target, 'input#close', 8);
    expect(target.querySelector('#close-hint')?.textContent).toContain('last 4 epochs');
    typeIn(target, 'input#epochs', 100);
    expect(target.querySelector('#close-hint')?.textContent).not.toContain('4 epochs');
  });
});

describe('New run: the schedule in the Summary', () => {
  it('counts optimizer steps in plain words, with the batches behind them one tap away (ui/InfoButton)', async () => {
    const { target } = await open();
    const est = target.querySelector('.summary .est')!;
    expect(est.querySelector('dt')?.textContent).toBe('Schedule');
    const steps = est.querySelector<HTMLButtonElement>('dd button.steps')!;
    expect(steps.textContent).toBe('30 optimizer steps / epoch. How the steps are counted');
    expect(est.querySelector('dd.sched-acc')?.textContent).toBe('4 batches per optimizer step · effective batch 64');
    expect(steps.getAttribute('aria-expanded')).toBe('false');
    const why = () => document.getElementById(steps.getAttribute('aria-controls')!)?.textContent?.trim();
    steps.click();
    flush();
    expect(steps.getAttribute('aria-expanded')).toBe('true');
    const line = document.getElementById(steps.getAttribute('aria-controls')!)!;
    expect(line.tagName).toBe('DD');
    expect(est.contains(line)).toBe(true);
    expect(why()).toBe('120 batches of 16 an epoch, 4 to each optimizer step.');
    target.querySelector<HTMLButtonElement>('#batch button[role="radio"]:nth-child(4)')!.click();
    flush();
    expect(why()).toBe('30 batches of 64 an epoch, one optimizer step each.');
    expect(est.querySelector('dd.sched-acc')).toBeNull();
  });

  it("matches the short-run scenario's run: shapes at batch 32 for 5 epochs suggests its 16 epochs", async () => {
    const { target } = await open('?dataset=ds_shapes');
    target.querySelector<HTMLButtonElement>('#batch button[role="radio"]:nth-child(3)')!.click();
    typeIn(target, 'input#epochs', 5);
    const warn = await until(() => target.querySelector('.summary .short'));
    expect(warn.querySelector('p.callout span')?.textContent?.trim()).toBe('Too short to learn: 65 optimizer steps.');
    warn.querySelector<HTMLButtonElement>('button.more')!.click();
    flush();
    expect(warn.querySelector('button.fix')?.textContent).toBe('Train 16 epochs');
  });
});

describe('New run: chrome, start weights, phone, image size, and form a11y', () => {
  it('owns the create action and has a bottom dock while mounted, so the top bar and tab bar step aside', async () => {
    const before = page.creators;
    const { view } = await open();
    expect(page.ownsCreate).toBe(true);
    expect(document.documentElement.hasAttribute('data-dock')).toBe(true);
    view.unmount();
    expect(page.creators).toBe(before);
    expect(document.documentElement.hasAttribute('data-dock')).toBe(false);
  });

  it('never offers fused weights (an export loads for inference only) as a starting point', async () => {
    const { target } = await open();
    target.querySelector<HTMLInputElement>('input[name="arch"][value="folo-n"]')!.click();
    flush();
    const sel = target.querySelector<HTMLSelectElement>('select#weights')!;
    await until(() => sel.querySelector('option:not([value="none"])'), 'trained folo-n weights');
    const ids = [...sel.options].map((o) => o.value);
    expect(ids).toContain('m_fast_n');
    expect(ids).not.toContain('m_fast_n_f16');
  });

  it('picks the size from a segmented control on a phone, or from the comparison rows, which replace it while open', async () => {
    setViewportWidth(390);
    const { target } = await open();
    const pick = target.querySelector('#arch-pick')!;
    const compare = target.querySelector<HTMLDetailsElement>('details.a-compare')!;
    expect(compare.open).toBe(false);
    pick.querySelectorAll('button')[2]!.click();
    flush();
    expect(compare.querySelector<HTMLInputElement>('input[name="arch"]:checked')?.value).toBe('folo-m');
    compare.open = true;
    compare.dispatchEvent(new Event('toggle'));
    flush();
    expect(target.querySelector('#arch-pick')).toBeNull();
    expect(target.querySelector('.a-sel')).toBeNull();
    compare.querySelectorAll<HTMLInputElement>('input[name="arch"]')[0]!.click();
    flush();
    compare.open = false;
    compare.dispatchEvent(new Event('toggle'));
    flush();
    expect(target.querySelector('#arch-pick [aria-checked="true"]')?.textContent?.trim()).toBe('N');
  });

  it("defaults to a small dataset's own size when every training image shares it", async () => {
    const api = new MockApi('gpu-unplugged', 0);
    const real = api.datasetImages.bind(api);
    vi.spyOn(api, 'datasetImages').mockImplementation(async (id, q) => {
      const r = await real(id, q);
      return { ...r, images: r.images.map((i) => ({ ...i, width: 320, height: 320 })) };
    });
    const { target } = await open('?dataset=ds_shapes', 'gpu-unplugged', api);
    await until(() => target.querySelector('#imgsz [aria-checked="true"]')?.textContent?.trim() === '320', 'image size 320');
    expect(target.querySelector('#imgsz')!.closest('.field')!.textContent).toContain('images are all 320 px');
  });

  it('drops the size fitted to one dataset when another is picked whose sizes cannot be read', async () => {
    const api = new MockApi('gpu-unplugged', 0);
    const real = api.datasetImages.bind(api);
    vi.spyOn(api, 'datasetImages').mockImplementation(async (id, q) => {
      if (id !== 'ds_shapes') throw new Error('listing failed');
      const r = await real(id, q);
      return { ...r, images: r.images.map((i) => ({ ...i, width: 320, height: 320 })) };
    });
    const { target } = await open('?dataset=ds_shapes', 'gpu-unplugged', api);
    await until(() => target.querySelector('#imgsz [aria-checked="true"]')?.textContent?.trim() === '320', 'image size 320');
    target.querySelector<HTMLInputElement>('input[name="dataset"]:not([value="ds_shapes"])')!.click();
    flush();
    await until(() => target.querySelector('#imgsz [aria-checked="true"]')?.textContent?.trim() === '640', 'back to 640');
  });

  it('lets a size from the link win', async () => {
    const api = new MockApi('gpu-unplugged', 0);
    const list = vi.spyOn(api, 'datasetImages').mockResolvedValue({ total: 1, images: [{ id: 'img_0', file: 'a.jpg', split: 'train', width: 320, height: 320, boxes: [] }] });
    const { target } = await open('?imgsz=960', 'gpu-unplugged', api);
    await until(() => list.mock.results.length, 'the image sizes');
    await list.mock.results.at(-1)!.value;
    await tick();
    flush();
    expect(target.querySelector('#imgsz [aria-checked="true"]')?.textContent?.trim()).toBe('960');
  });

  it('describes every control by the hint or error under it (Batch size and Image size included)', async () => {
    const { target } = await open();
    target.querySelector<HTMLDetailsElement>('#sec-train details.advanced')!.open = true;
    flush();
    expect(undescribedFields(target)).toEqual([]);
    const batch = target.querySelector('#batch')!.getAttribute('aria-describedby')!;
    expect(document.getElementById(batch)?.textContent).toBe('Images per batch. Lower it if GPU memory runs out.');
    expect(target.querySelector('#imgsz')!.getAttribute('aria-describedby')).toBe('imgsz-hint');
    const el = typeIn(target, 'input#seed', '-1');
    expect(undescribedFields(target)).toEqual([]);
    expect(el.getAttribute('aria-describedby')).toBe('seed-error');
  });

  it('ties an invalid field to its message with aria-invalid and aria-describedby', async () => {
    const { target } = await open();
    const el = target.querySelector<HTMLInputElement>('input#epochs')!;
    expect(el.hasAttribute('aria-invalid')).toBe(false);
    typeIn(target, 'input#epochs', '0');
    expect(el.getAttribute('aria-invalid')).toBe('true');
    expect(el.getAttribute('aria-describedby')).toBe('epochs-error');
    expect(target.querySelector('#dock-why')?.textContent).toContain(target.querySelector('#epochs-error')!.textContent!);
  });

  it('folds augmentation behind its one-line summary until opened', async () => {
    const { target } = await open();
    const toggle = target.querySelector<HTMLButtonElement>('.aug-toggle')!;
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    expect(target.querySelector('#aug-body')?.classList.contains('shut')).toBe(true);
    toggle.click();
    flush();
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    expect(target.querySelector('#aug-body')?.classList.contains('shut')).toBe(false);
  });
});
