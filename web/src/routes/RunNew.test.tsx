// @vitest-environment happy-dom
import { flush, tick } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/index';
import { MockApi, type Scenario } from '$lib/api/mock';
import { page } from '$lib/shell/crumbs';
import { undescribedFields } from '$lib/ui/fieldA11y';
import {
  btn,
  chooseOpt,
  click,
  deferred,
  openRunNew,
  q,
  qa,
  setViewportWidth,
  submitForm,
  teardownRoute,
  textOf,
  typeIn,
  unmountViews,
  until,
} from './routeTestHarness.testing';

afterEach(teardownRoute);

const open = (query = '', scenario: Scenario = 'gpu-unplugged', api?: MockApi, clearSession = true) =>
  openRunNew({ query, scenario, api, clearSession });
const sel = (t: HTMLElement, id: string) => q<HTMLSelectElement>(`select#${id}`, t)!;
const inp = (t: HTMLElement, id: string) => q<HTMLInputElement>(`input#${id}`, t)!;
const segVal = (t: HTMLElement, id: string) => q(`#${id} [aria-checked="true"]`, t)?.textContent?.trim();
const startsDisabled = (t: HTMLElement) => qa<HTMLButtonElement>('button[type="submit"]', t).every((b) => b.disabled);

describe('New run: unavailable devices and OOM recovery', () => {
  it('reports unavailable/draft/501 GPU devices at Device field, normalizes copied spelling, and lets Use Auto recover', async () => {
    const { api, target } = await open();
    await until(() => q('select#device option[value="gpu:1"]', target));
    const name = inp(target, 'name').value;
    chooseOpt(sel(target, 'device'), 'gpu:1');
    const create = vi.spyOn(api, 'createRun');
    await submitForm(target);
    const msg = await until(() => q('#device-error', target), 'the device error');
    expect(create).toHaveBeenCalledOnce();
    await until(() => msg.textContent === 'GPU 1 (gpu:1) is no longer available. Pick Auto, GPU 0 (gpu:0) or CPU.', 'the short line');
    const detail = q('.dev-detail', target)!;
    expect([q('summary', detail)?.textContent, detail.textContent?.includes('This machine has gpu:0 (NVIDIA GeForce RTX 4080 SUPER, vulkan), cpu'), detail.textContent?.includes('`')]).toEqual([
      'Technical details', true, false,
    ]);
    const opt = await until(() => {
      const o = q<HTMLOptionElement>('select#device option[value="gpu:1"]', target);
      return o?.textContent?.includes('not found') ? o : null;
    });
    expect([opt.selected, inp(target, 'name').value, startsDisabled(target), q('#start-why', target)?.textContent]).toEqual([
      true, name, true, 'Device: GPU 1 (gpu:1) is not available.',
    ]);
    expect(qa('.start button[type="submit"], .dock button[type="submit"]', target).map((b) => b.getAttribute('aria-describedby'))).toEqual(['start-why', 'dock-why']);
    const dSel = sel(target, 'device');
    expect([dSel.getAttribute('aria-invalid'), dSel.getAttribute('aria-describedby')]).toEqual(['true', 'device-error']);
    dSel.blur();
    q<HTMLButtonElement>('#start-why button', target)!.click();
    await until(() => document.activeElement === dSel, 'focus on Device');
    click(btn(target, 'Use Auto', '.dev-err button'));
    expect([dSel.value, q('#device-error', target), q('#start-why', target), dSel.hasAttribute('aria-invalid')]).toEqual(['auto', null, null, false]);

    // Draft with unplugged GPU blocks Start before hitting the server.
    const api2 = new MockApi('gpu-unplugged', 0);
    const first = await open('', 'gpu-unplugged', api2);
    await until(() => q('select#device option[value="gpu:1"]', first.target));
    chooseOpt(sel(first.target, 'device'), 'gpu:1');
    expect(q('#device-error', first.target)).toBeNull();
    unmountViews();
    (api2 as unknown as { state: { unplugged: boolean } }).state.unplugged = true;
    const c2 = vi.spyOn(api2, 'createRun');
    const { target: t2 } = await open('', 'gpu-unplugged', api2, false);
    expect(sel(t2, 'device').value).toBe('gpu:1');
    expect((await until(() => q('#device-error', t2), 'the device error')).textContent).toBe('GPU 1 (gpu:1) is no longer available. Pick Auto, GPU 0 (gpu:0) or CPU.');
    expect([q('.dev-detail', t2), startsDisabled(t2), q('#start-why', t2)?.textContent]).toEqual([null, true, 'Device: GPU 1 (gpu:1) is not available.']);
    await submitForm(t2);
    expect(c2).not.toHaveBeenCalled();
    chooseOpt(sel(t2, 'device'), 'gpu:0');
    expect([q('#device-error', t2), q('#start-why', t2)]).toEqual([null, null]);

    // Copied alternate device spelling normalizes; 501 GPU rejection routes to Device field.
    const api3 = new MockApi('gpu-unplugged', 0);
    const realRun = api3.run.bind(api3);
    vi.spyOn(api3, 'run').mockImplementation(async (id: string) => ({ ...(await realRun(id)), config: { ...(await realRun(id)).config, device: ' GPU:00' as 'gpu:0' } }));
    const { target: t3 } = await open('?from=run_a2f0', 'gpu-unplugged', api3);
    await until(() => sel(t3, 'device').value === 'gpu:0', 'the copied device');
    expect([q('#device-error', t3), (q('#start-why', t3)?.textContent ?? '').includes('Device')]).toEqual([null, false]);
    chooseOpt(sel(t3, 'device'), 'gpu:0');
    vi.spyOn(api3, 'createRun').mockRejectedValue(
      new ApiError(501, 'not_implemented', 'device gpu:0 cannot be used by this build', 'use device `cpu` (or `auto`, which falls back to the CPU)'),
    );
    await submitForm(t3);
    expect((await until(() => q('#device-error', t3))).textContent).toBe('This server cannot train on GPU 0 (gpu:0). Pick Auto or CPU.');
    expect(q('.dev-detail p', t3)?.textContent).toBe('Device gpu:0 cannot be used by this build. Use device cpu (or auto, which falls back to the CPU).');
  });

  it('shows OOM diff notes, handles memory_bytes 0, promotes fitting fix to primary, and recovers fit across A->B->A revert', async () => {
    const { target } = await open('?from=run_a2f0&batch=16');
    const note = await until(() => q('.oom-note', target));
    expect(textOf(note)).toMatch(/shapes-hard-m ran out of GPU memory at batch 32\. Batch 16 still won't fit: ~26\.\d GiB of 16\.0 GiB\./);
    expect([
      segVal(target, 'batch'),
      q('#batch', target)!.closest('.field')!.querySelector('.with-was .was')?.textContent,
      segVal(target, 'imgsz'),
      q('#imgsz', target)!.closest('.field')!.querySelector('.was'),
    ]).toEqual(['16', 'was 32', '960', null]);

    const { target: tFit } = await open('?from=run_a2f0&batch=8');
    expect(textOf(await until(() => (q('.oom-note', tFit)?.textContent?.includes('Now') ? q('.oom-note', tFit) : null), 'the note'))).toMatch(/at batch 32\. Now batch 8 · ~13\.\d GiB\./);

    const { target: tBad } = await open('?from=run_a2f0&imgsz=333');
    await until(() => q('.oom-note', tBad));
    expect([segVal(tBad, 'imgsz'), q('#imgsz', tBad)!.closest('.field')!.querySelector('.was')]).toEqual(['960', null]);

    // GPU with memory_bytes 0 states estimate without claiming fit failure.
    const zApi = new MockApi('normal', 0);
    const zSys = zApi.system.bind(zApi);
    vi.spyOn(zApi, 'system').mockImplementation(async () => ({ ...(await zSys()), gpus: (await zSys()).gpus.map((g) => ({ ...g, memory_bytes: 0 })) }));
    const { target: tZ } = await open('?from=run_a2f0&batch=16', 'normal', zApi);
    const zNote = textOf(await until(() => (q('.oom-note', tZ)?.textContent?.includes('Now') ? q('.oom-note', tZ) : null), 'the note'));
    expect(zNote).toMatch(/at batch 32\. Now batch 16 · ~[\d.]+ GiB · this GPU doesn't report its memory, so the fit can't be checked\./);
    expect(zNote).not.toContain("won't fit");

    // Fitting suggestion becomes primary action and demotes Start until applied.
    const { target: tFix } = await open('?from=run_a2f0&batch=16', 'normal');
    const fix = await until(() => qa('.start .btn.primary', tFix).find((b) => b.textContent?.includes('Use batch 8')), 'the fix');
    expect(fix.textContent).toMatch(/Use batch 8 · ~13\.\d GiB/);
    const startBtn = q<HTMLButtonElement>('.start button[type="submit"]', tFix)!;
    expect([startBtn.className.includes('secondary'), startBtn.getAttribute('aria-describedby')?.includes('rail-nofit'), qa('.dock .btn', tFix).map(textOf)]).toEqual([
      true, true, ['Use batch 8'],
    ]);
    click(fix);
    expect(segVal(tFix, 'batch')).toBe('8');
    await until(() => !q('#rail-nofit', tFix), 'the fit');
    await until(() => q('.start button[type="submit"]', tFix)?.className.includes('primary'), 'Start as the primary');
    expect(qa('.start .btn.primary', tFix)).toHaveLength(1);

    // Settings A -> B -> A while A's fit search is in flight still resolves A's fit.
    const rApi = new MockApi('normal', 0);
    const realEst = rApi.estimateRun.bind(rApi);
    const held = deferred();
    let [answeredA, fitAsks] = [false, 0];
    vi.spyOn(rApi, 'estimateRun').mockImplementation(async (b) => {
      if (b.arch === 'folo-m' && b.imgsz === 960 && b.batch === 16) return realEst(b).finally(() => (answeredA = true));
      if (answeredA) fitAsks++;
      await held.promise;
      return realEst(b);
    });
    const { target: tRev } = await open('?from=run_a2f0&batch=16', 'normal', rApi);
    await until(() => fitAsks > 0, "A's fit, after A's estimate");
    expect(q('.start .btn.primary', tRev)?.textContent?.trim()).toBe('Finding settings that fit');
    click(btn(tRev, '32', '#batch [role="radio"]'));
    click(btn(tRev, '16', '#batch [role="radio"]'));
    held.resolve();
    expect((await until(() => qa('.start .btn.primary', tRev).find((b) => b.textContent?.includes('Use batch 8')), 'the fit')).textContent).toMatch(/Use batch 8 · ~13\.\d GiB/);
  });
});

describe('New run: short runs, schedule, chrome, phone layout, image size, and a11y', () => {
  it('explains optimizer steps, warns on short scratch/fine-tune/shapes runs, and caps close mosaic', async () => {
    const { target } = await open();
    expect(q('.short', target)).toBeNull();
    const est = q('.summary .est', target)!;
    const steps = q<HTMLButtonElement>('dd button.steps', est)!;
    expect([q('dt', est)?.textContent, steps.textContent, q('dd.sched-acc', est)?.textContent, steps.getAttribute('aria-expanded')]).toEqual([
      'Schedule', '30 optimizer steps / epoch. How the steps are counted', '4 batches per optimizer step · effective batch 64', 'false',
    ]);
    const why = () => document.getElementById(steps.getAttribute('aria-controls')!)?.textContent?.trim();
    click(steps);
    const line = document.getElementById(steps.getAttribute('aria-controls')!)!;
    expect([steps.getAttribute('aria-expanded'), line.tagName, est.contains(line), why()]).toEqual([
      'true', 'DD', true, '120 batches of 16 an epoch, 4 to each optimizer step.',
    ]);
    click(q<HTMLButtonElement>('#batch button[role="radio"]:nth-child(4)', target)!);
    expect([why(), q('dd.sched-acc', est)]).toEqual(['30 batches of 64 an epoch, one optimizer step each.', null]);

    click(q<HTMLButtonElement>('#batch button[role="radio"]:nth-child(2)', target)!);
    typeIn(inp(target, 'epochs'), 5);
    const warn = await until(() => q('.summary .short', target));
    expect([q('p.callout', warn)?.textContent?.includes('150 optimizer steps'), q('button.fix', warn)]).toEqual([true, null]);
    const more = q<HTMLButtonElement>('button.more', warn)!;
    click(more);
    const text = textOf(q(`#${more.getAttribute('aria-controls')}`, warn));
    expect([more.getAttribute('aria-expanded'), text.includes('Warmup takes 90 of the 150 optimizer steps'), /lr0|warmup_epochs/.test(text)]).toEqual(['true', true, false]);
    click(q<HTMLButtonElement>('button.fix', warn)!);
    expect([inp(target, 'epochs').value, q('.short', target)]).toEqual(['7', null]);

    typeIn(inp(target, 'epochs'), 8);
    expect(inp(target, 'close').value).toBe('4');
    typeIn(inp(target, 'close'), 8);
    expect(q('#close-hint', target)?.textContent).toContain('last 4 epochs');
    typeIn(inp(target, 'epochs'), 100);
    expect(q('#close-hint', target)?.textContent).not.toContain('4 epochs');

    // Fine-tune mostly-warmup warning.
    const { target: t2 } = await open();
    await until(() => qa('select#weights option', t2).length > 1, 'weights to start from');
    chooseOpt(sel(t2, 'weights'), qa<HTMLOptionElement>('select#weights option', t2)[1]!.value);
    typeIn(inp(t2, 'epochs'), 5);
    const w2 = await until(() => q('.summary .short', t2));
    expect(q('p.callout span', w2)?.textContent?.trim()).toBe('Mostly warmup: 90 of 150 optimizer steps.');
    click(q<HTMLButtonElement>('button.more', w2)!);
    expect([w2.textContent?.includes('Too short'), w2.textContent?.includes('Warmup takes 90 of the 150 optimizer steps')]).toEqual([false, true]);
    click(q<HTMLButtonElement>('button.fix', w2)!);
    expect([inp(t2, 'epochs').value, q('.short', t2)]).toEqual(['6', null]);

    // Shapes at batch 32 for 5 epochs suggests 16 epochs.
    const { target: t3 } = await open('?dataset=ds_shapes');
    click(q<HTMLButtonElement>('#batch button[role="radio"]:nth-child(3)', t3)!);
    typeIn(inp(t3, 'epochs'), 5);
    const w3 = await until(() => q('.summary .short', t3));
    expect(q('p.callout span', w3)?.textContent?.trim()).toBe('Too short to learn: 65 optimizer steps.');
    click(q<HTMLButtonElement>('button.more', w3)!);
    expect(q('button.fix', w3)?.textContent).toBe('Train 16 epochs');
  });

  it('owns chrome, excludes fused weights, checks a11y/augmentation fold, switches phone arch UI, and defaults small-dataset imgsz', async () => {
    const before = page.creators;
    const { target, unmount } = await open();
    expect([page.ownsCreate, document.documentElement.hasAttribute('data-dock')]).toEqual([true, true]);
    const aug = q<HTMLButtonElement>('.aug-toggle', target)!;
    expect([aug.getAttribute('aria-expanded'), q('#aug-body', target)?.classList.contains('shut')]).toEqual(['false', true]);
    click(aug);
    expect([aug.getAttribute('aria-expanded'), q('#aug-body', target)?.classList.contains('shut')]).toEqual(['true', false]);

    click(q<HTMLInputElement>('input[name="arch"][value="folo-n"]', target)!);
    const wSel = sel(target, 'weights');
    await until(() => q('option:not([value="none"])', wSel), 'trained folo-n weights');
    const ids = [...wSel.options].map((o) => o.value);
    expect([ids.includes('m_fast_n'), ids.includes('m_fast_n_f16')]).toEqual([true, false]);

    q<HTMLDetailsElement>('#sec-train details.advanced', target)!.open = true;
    flush();
    expect([
      undescribedFields(target),
      document.getElementById(q('#batch', target)!.getAttribute('aria-describedby')!)?.textContent,
      q('#imgsz', target)!.getAttribute('aria-describedby'),
    ]).toEqual([[], 'Images per batch. Lower it if GPU memory runs out.', 'imgsz-hint']);
    const seed = typeIn(inp(target, 'seed'), '-1');
    expect([undescribedFields(target), seed.getAttribute('aria-describedby')]).toEqual([[], 'seed-error']);
    const epochs = inp(target, 'epochs');
    expect(epochs.hasAttribute('aria-invalid')).toBe(false);
    typeIn(epochs, '0');
    expect([epochs.getAttribute('aria-invalid'), epochs.getAttribute('aria-describedby'), q('#dock-why', target)?.textContent?.includes(q('#epochs-error', target)!.textContent!)]).toEqual([
      'true', 'epochs-error', true,
    ]);
    unmount();
    expect([page.creators, document.documentElement.hasAttribute('data-dock')]).toEqual([before, false]);

    // Phone segmented arch picker replaced by open comparison rows.
    setViewportWidth(390);
    const { target: tPh } = await open();
    const compare = q<HTMLDetailsElement>('details.a-compare', tPh)!;
    expect(compare.open).toBe(false);
    click(qa<HTMLButtonElement>('#arch-pick button', tPh)[2]!);
    expect(q<HTMLInputElement>('input[name="arch"]:checked', compare)?.value).toBe('folo-m');
    compare.open = true;
    compare.dispatchEvent(new Event('toggle'));
    flush();
    expect([q('#arch-pick', tPh), q('.a-sel', tPh)]).toEqual([null, null]);
    click(qa<HTMLInputElement>('input[name="arch"]', compare)[0]!);
    compare.open = false;
    compare.dispatchEvent(new Event('toggle'));
    flush();
    expect(segVal(tPh, 'arch-pick')).toBe('N');

    // Small dataset defaults to 320 px, reverts to 640 on unreadable sizes, and ?imgsz= wins.
    const sApi = new MockApi('gpu-unplugged', 0);
    const realImgs = sApi.datasetImages.bind(sApi);
    vi.spyOn(sApi, 'datasetImages').mockImplementation(async (id, query) => {
      if (id !== 'ds_shapes') throw new Error('listing failed');
      const r = await realImgs(id, query);
      return { ...r, images: r.images.map((i) => ({ ...i, width: 320, height: 320 })) };
    });
    const { target: tSm } = await open('?dataset=ds_shapes', 'gpu-unplugged', sApi);
    await until(() => segVal(tSm, 'imgsz') === '320', 'image size 320');
    expect(q('#imgsz', tSm)!.closest('.field')!.textContent).toContain('images are all 320 px');
    click(q<HTMLInputElement>('input[name="dataset"]:not([value="ds_shapes"])', tSm)!);
    await until(() => segVal(tSm, 'imgsz') === '640', 'back to 640');

    const wApi = new MockApi('gpu-unplugged', 0);
    const list = vi.spyOn(wApi, 'datasetImages').mockResolvedValue({ total: 1, images: [{ id: 'img_0', file: 'a.jpg', split: 'train', width: 320, height: 320, boxes: [] }] });
    const { target: tWin } = await open('?imgsz=960', 'gpu-unplugged', wApi);
    await until(() => list.mock.results.length, 'the image sizes');
    await list.mock.results.at(-1)!.value;
    await tick();
    flush();
    expect(segVal(tWin, 'imgsz')).toBe('960');
  });
});
