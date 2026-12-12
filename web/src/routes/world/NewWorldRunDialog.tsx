// New World Training Run dialog: rectangular W×H presets & custom dims, cloud compute picker, and SOTA recipe controls.
import ChevronRight from '$icons/chevron-right';
import RotateCcw from '$icons/rotate-ccw';
import { computed, css, effect, For, signal, untrack, type Signal } from 'fw';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import type { CloudConnection, CloudProvider, Compute, CreateWorldRun, SystemInfo, WorldArch, WorldDataset, WorldModel, WorldOdeSolver, WorldRun } from '$lib/api/types';
import { availabilityNote, DEFAULT_HOURS, hasCloud, MAX_HOURS, maxCost, menuOrder, MIN_HOURS, offerLine, pickOffer, providerName, stopAfterHint, validHours } from '$lib/cloud';
import { pricePerHour, sentence, usd } from '$lib/format';
import { prefs } from '$lib/prefs';
import { href } from '$lib/router';
import Button from '$lib/ui/Button';
import Dialog from '$lib/ui/Dialog';
import Field from '$lib/ui/Field';
import { DialogStatus } from '$lib/ui/feedback';
import Input from '$lib/ui/Input';
import Meta from '$lib/ui/Meta';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Switch from '$lib/ui/Switch';
import { errMsg, parseWholeInt, SOLVER_OPTIONS } from './worldCanvas';

interface NewWorldRunDialogProps {
  open: boolean; onOpenChange: (next: boolean) => void;
  datasets: WorldDataset[]; models: WorldModel[]; system: SystemInfo | undefined; onCreated: (run: WorldRun) => void;
}

const LOCAL = 'local';
const ARCH_OPTIONS: { value: WorldArch; label: string }[] = (['folo-world-n', 'folo-world-s', 'folo-world-m'] as const).map((v) => ({ value: v, label: v }));
const MEMORY_OPTIONS = [{ value: '0', label: 'Off' }, { value: '16', label: '16 ch' }, { value: '32', label: '32 ch' }, { value: '64', label: '64 ch' }];
const WORLD_SIZE_PRESETS = [
  { label: '64×64', width: 64, height: 64 }, { label: '128×72', width: 128, height: 72 }, { label: '128×128', width: 128, height: 128 },
  { label: '256×144', width: 256, height: 144 }, { label: '256×256', width: 256, height: 256 },
] as const;

const onInput = (s: Signal<string>) => (e: Event) => s.set((e.currentTarget as HTMLInputElement).value);

export default function NewWorldRunDialog(props: NewWorldRunDialogProps) {
  const formDatasetId = signal(''), formName = signal(''), formArch = signal<WorldArch>('folo-world-n');
  const formEpochs = signal('40'), formBatch = signal('16'), formWidth = signal('64'), formHeight = signal('64');
  const formContext = signal('4'), formSolver = signal<WorldOdeSolver>('euler'), formDenoise = signal('4');
  const formReward = signal(true), formDone = signal(false);
  const advancedOpen = signal(false), formMemory = signal('0'), formBptt = signal('1');
  const formSelfForcing = signal(''), formTerminalOversample = signal(''), formCacheRam = signal(false), formFlipAugment = signal(false), formVaeId = signal('');
  const cloudTarget = signal(LOCAL), cloudOfferId = signal<string | null>(null), cloudOfferChosen = signal(false), cloudHours = signal(String(DEFAULT_HOURS));
  const createBusy = signal(false);
  const status = new DialogStatus();
  let refreshOffers = false;

  const cloudOn = computed(() => hasCloud(props.system));
  const onCloud = computed(() => cloudOn.get() && cloudTarget.get() !== LOCAL);
  const connections = new Resource<CloudConnection[] | null>((s) => (cloudOn.get() ? hub.api.cloudConnections(s) : Promise.resolve(null)));
  const providers = new Resource<CloudProvider[] | null>((s) => (cloudOn.get() ? hub.api.cloudProviders(s) : Promise.resolve(null)));
  const offers = new Resource(async (s) => {
    const id = cloudTarget.get();
    if (!cloudOn.get() || id === LOCAL) return null;
    const fresh = refreshOffers; refreshOffers = false;
    return { id, ...(await hub.api.cloudOffers(id, s, fresh)) };
  });

  const selectedConn = computed(() => (cloudTarget.get() === LOCAL ? undefined : connections.data?.find((c) => c.id === cloudTarget.get())));
  const offerList = computed(() => (offers.data?.id === cloudTarget.get() ? offers.data.offers : null));
  const selectedOffer = computed(() => offerList.get()?.find((o) => o.id === cloudOfferId.get()));
  const selectedProvider = computed(() => { const c = selectedConn.get(); return c ? providerName(c.provider, providers.data ?? undefined) : ''; });
  const selectedProvisions = computed(() => { const c = selectedConn.get(); return !!c && !!providers.data?.find((p) => p.id === c.provider)?.provisions; });

  effect(() => {
    const cur = untrack(() => formDatasetId.get());
    if (props.datasets.length && (!cur || !props.datasets.some((d) => d.id === cur))) formDatasetId.set(props.datasets[0]!.id);
  });
  effect(() => {
    const list = offerList.get();
    if (list) untrack(() => { if (!(cloudOfferChosen.get() && selectedOffer.get())) cloudOfferId.set(pickOffer(list, null)); });
  });
  effect(() => { if (props.open) untrack(() => status.clear()); });

  const datasetOptions = computed(() => props.datasets.map((d) => ({ value: d.id, label: d.name })));
  const vaeSuggestions = computed(() => props.models.filter((m) => m.imgsz === 0 || m.id.startsWith('wvae_')));
  const runOnOptions = computed(() => [
    { value: LOCAL, label: 'This machine' },
    ...(connections.data ?? []).map((c) => ({
      value: c.id, short: c.name, disabled: c.status === 'error', title: c.error ?? undefined,
      label: c.status === 'error' ? `${c.name} · ${c.error ?? 'check failed'}` : c.account ? `${c.name} · ${c.account}` : c.name,
    })),
  ]);
  const offerOptions = computed(() => {
    const list = offerList.get();
    if (!list) return [{ value: cloudOfferId.get() ?? '', label: 'Loading offers…' }];
    return menuOrder(list).map((o) => ({
      value: o.id, short: offerLine({ ...o, detail: null }, prefs.units), disabled: o.availability === 'none',
      label: [offerLine(o, prefs.units), pricePerHour(o.price_per_hour), availabilityNote(o.availability)].filter(Boolean).join(' · '),
    }));
  });
  const maxCostUsd = computed(() => {
    const o = selectedOffer.get(), h = Number(cloudHours.get());
    return o && Number.isFinite(h) && validHours(h) ? maxCost(o.price_per_hour, h) : null;
  });

  const chooseTarget = (next: string) => { cloudTarget.set(next); cloudOfferId.set(null); cloudOfferChosen.set(false); };
  const retryOffers = () => { refreshOffers = true; void offers.refresh(); };
  const fail = (msg: string, adv = false) => { status.show('error', msg); if (adv) advancedOpen.set(true); return null; };
  const checkInt = (raw: string, min: number, max: number, msg: string, step = 1, adv = false) => {
    const v = parseWholeInt(raw);
    return v === null || v < min || v > max || v % step !== 0 ? fail(msg, adv) : v;
  };

  async function submitCreate(e: SubmitEvent) {
    e.preventDefault();
    if (createBusy.peek()) return;
    if (!formDatasetId.peek()) return void fail('Select a world dataset first.');
    const epochs = checkInt(formEpochs.peek(), 1, 10_000, 'Epochs must be an integer between 1 and 10,000.');
    const batch = epochs !== null ? checkInt(formBatch.peek(), 1, 1024, 'Batch size must be an integer between 1 and 1,024.') : null;
    const width = batch !== null ? checkInt(formWidth.peek(), 8, 512, 'Width must be a multiple of 8 between 8 and 512 px.', 8) : null;
    const height = width !== null ? checkInt(formHeight.peek(), 8, 512, 'Height must be a multiple of 8 between 8 and 512 px.', 8) : null;
    const contextFrames = height !== null ? checkInt(formContext.peek(), 1, 16, 'Context frames must be an integer between 1 and 16.') : null;
    const denoiseSteps = contextFrames !== null ? checkInt(formDenoise.peek(), 1, 128, 'Denoise steps must be an integer between 1 and 128.') : null;
    const bpttSteps = denoiseSteps !== null ? checkInt(formBptt.peek(), 1, 64, 'BPTT steps must be an integer between 1 and 64.', 1, true) : null;
    if (epochs === null || batch === null || width === null || height === null || contextFrames === null || denoiseSteps === null || bpttSteps === null) return;

    let selfForcingProb: number | undefined;
    const sfRaw = formSelfForcing.peek().trim();
    if (sfRaw !== '') {
      const sf = Number(sfRaw);
      if (!Number.isFinite(sf) || sf < 0 || sf > 1) return void fail('Self-forcing probability must be a number between 0 and 1.', true);
      selfForcingProb = sf;
    }
    let terminalOversample: number | undefined;
    const termRaw = formTerminalOversample.peek().trim();
    if (termRaw !== '') {
      const t = checkInt(termRaw, 1, 64, 'Terminal oversample must be an integer between 1 and 64.', 1, true);
      if (t === null) return;
      terminalOversample = t;
    }

    let compute: Compute | undefined;
    if (onCloud.peek()) {
      const offer = selectedOffer.peek();
      if (!offer) return void fail('Pick a cloud GPU offer first.');
      const hours = Number(cloudHours.peek());
      if (!Number.isFinite(hours) || !validHours(hours)) return void fail(`Stop-after limit must be between ${MIN_HOURS} and ${MAX_HOURS} hours.`);
      compute = { connection_id: cloudTarget.peek(), offer_id: offer.id, max_hours: hours };
    }
    const memoryChannels = Number(formMemory.peek()) || 0;
    const vaeId = onCloud.peek() ? '' : formVaeId.peek().trim();
    const payload: CreateWorldRun = {
      dataset_id: formDatasetId.peek(), name: formName.peek().trim() || undefined, arch: formArch.peek(),
      epochs, batch, imgsz: Math.max(width, height), width, height, context_frames: contextFrames,
      solver: formSolver.peek(), denoise_steps: denoiseSteps, predict_reward: formReward.peek(), predict_done: formDone.peek(),
      ...(memoryChannels > 0 ? { memory_channels: memoryChannels } : {}),
      ...(bpttSteps > 1 ? { bptt_steps: bpttSteps } : {}),
      ...(selfForcingProb !== undefined ? { self_forcing_prob: selfForcingProb } : {}),
      ...(terminalOversample !== undefined ? { terminal_oversample: terminalOversample } : {}),
      ...(formCacheRam.peek() ? { cache_ram: true } : {}),
      ...(formFlipAugment.peek() ? { flip_augment: true } : {}),
      ...(vaeId ? { vae_id: vaeId } : {}),
      ...(compute ? { device: 'auto', compute } : {}),
    };

    createBusy.set(true); status.clear();
    try {
      const created = await hub.api.createWorldRun(payload);
      props.onOpenChange(false); formName.set(''); props.onCreated(created);
    } catch (err) { status.show('error', errMsg(err)); } finally { createBusy.set(false); }
  }

  return (
    <Dialog size="lg" open={props.open} onclose={() => props.onOpenChange(false)} title="New world run" status={status} footer={() => (
      <>
        <Button variant="ghost" onclick={() => props.onOpenChange(false)}>Cancel</Button>
        <Button variant="primary" type="submit" form="world-run-form" loading={createBusy.get()}>Start training</Button>
      </>
    )}>
      <form id="world-run-form" class="dialog-form" onsubmit={(e) => void submitCreate(e)}>
        <div class="two-col source">
          <Field label="World dataset" for="wrun-ds">
            <Select id="wrun-ds" label="World dataset" value={formDatasetId.get()} options={datasetOptions.get()} onchange={(v) => formDatasetId.set(v)} />
          </Field>
          <Field label="Run name" for="wrun-name" optional>
            <Input id="wrun-name" placeholder="Use dataset and architecture" value={formName.get()} oninput={onInput(formName)} />
          </Field>
        </div>
        <section class="group">
          <h3>Model and frames</h3>
          <Field label="Architecture">
            <Segmented<WorldArch> wrap label="World model architecture" size="sm" value={formArch.get()} onchange={(v) => formArch.set(v)} options={ARCH_OPTIONS} />
          </Field>
          <Field label="Resolution presets" hint="Multiples of 8 between 8 and 512 px.">
            <div class="res-stack">
              <div class="preset-row" role="group" aria-label="Resolution presets">
                <For each={WORLD_SIZE_PRESETS} key={(p) => p.label}>
                  {(p) => {
                    const active = () => Number(formWidth.get()) === p().width && Number(formHeight.get()) === p().height;
                    return (
                      <button type="button" class="preset-chip num" class:on={active()} aria-pressed={active()}
                        onclick={() => { formWidth.set(String(p().width)); formHeight.set(String(p().height)); }}>{p().label}</button>
                    );
                  }}
                </For>
              </div>
              <div class="two-col">
                <Field label="Width (px)" for="wrun-width"><Input id="wrun-width" type="number" min={8} max={512} step={8} value={formWidth.get()} oninput={onInput(formWidth)} /></Field>
                <Field label="Height (px)" for="wrun-height"><Input id="wrun-height" type="number" min={8} max={512} step={8} value={formHeight.get()} oninput={onInput(formHeight)} /></Field>
              </div>
            </div>
          </Field>
        </section>
        <section class="group">
          <h3>Training</h3>
          <div class="two-col">
            <Field label="Epochs" for="wrun-ep"><Input id="wrun-ep" type="number" min={1} max={10000} value={formEpochs.get()} oninput={onInput(formEpochs)} /></Field>
            <Field label="Batch size" for="wrun-batch"><Input id="wrun-batch" type="number" min={1} max={1024} value={formBatch.get()} oninput={onInput(formBatch)} /></Field>
          </div>
          <div class="two-col">
            <Field label="Context frames" for="wrun-ctx"><Input id="wrun-ctx" type="number" min={1} max={16} value={formContext.get()} oninput={onInput(formContext)} /></Field>
            <Field label="Denoise steps" for="wrun-denoise"><Input id="wrun-denoise" type="number" min={1} max={128} value={formDenoise.get()} oninput={onInput(formDenoise)} /></Field>
          </div>
          <Field label="ODE solver">
            <Segmented<WorldOdeSolver> wrap label="ODE solver" size="sm" value={formSolver.get()} onchange={(v) => formSolver.set(v)} options={SOLVER_OPTIONS} />
          </Field>
          <div class="switches prediction">
            <Switch label="Predict reward" checked={formReward.get()} onchange={(v) => formReward.set(v)} />
            <Switch label="Predict episode end" checked={formDone.get()} onchange={(v) => formDone.set(v)} />
          </div>
        </section>

        {cloudOn.get() ? (
          <div class="cloud-box">
            <Field label="Run on" for="wrun-runon">
              <Select id="wrun-runon" label="Run on" value={cloudTarget.get()} options={runOnOptions.get()} onchange={chooseTarget} />
            </Field>
            {selectedConn.get() ? (
              <p class="cloud-hint num">
                <Meta>
                  {selectedConn.get()!.name !== selectedProvider.get() ? <span>{selectedProvider.get()}</span> : null}
                  {selectedConn.get()!.account ? <span>{selectedConn.get()!.account}</span> : null}
                  {selectedConn.get()!.balance_usd !== null ? <span>{`Balance ${usd(selectedConn.get()!.balance_usd)}`}</span> : null}
                </Meta>
              </p>
            ) : connections.data && !connections.data.length ? (
              <p class="cloud-hint">Connect a cloud in <a class="hint-link" href={href('/settings?section=cloud')}>Settings</a> to train on a rented GPU.</p>
            ) : <p class="cloud-hint">This server’s own GPU or CPU.</p>}

            {onCloud.get() ? (
              <div class="two-col">
                <Field label="Cloud GPU" for="wrun-offer">
                  {offers.error && !offerList.get() ? (
                    <div class="offer-err">
                      <span class="err-inline">{sentence(errMsg(offers.error), true)}</span>
                      <Button size="sm" icon={RotateCcw} onclick={retryOffers}>Retry</Button>
                    </div>
                  ) : (
                    <Select id="wrun-offer" label="Cloud GPU" value={cloudOfferId.get() ?? ''} options={offerOptions.get()} disabled={!offerList.get()}
                      onchange={(v) => { cloudOfferId.set(v); cloudOfferChosen.set(true); }} />
                  )}
                </Field>
                <Field label="Stop after" for="wrun-hours" hint={stopAfterHint(selectedProvisions.get(), maxCostUsd.get())}>
                  <Input id="wrun-hours" type="number" min={MIN_HOURS} max={MAX_HOURS} step={0.25} suffix="hours" value={cloudHours.get()} oninput={onInput(cloudHours)} />
                </Field>
              </div>
            ) : null}
          </div>
        ) : null}

        <details class="advanced" open={advancedOpen.get()} ontoggle={(e) => advancedOpen.set((e.currentTarget as HTMLDetailsElement).open)}>
          <summary>
            <ChevronRight size={14} aria-hidden="true" /><span>Advanced settings</span>
            <span class="faint">Memory, BPTT, self-forcing, cache and VAE</span>
          </summary>
          <div class="adv-body">
            <Field label="Recurrent spatial memory" hint="Keep these channels between rollout steps.">
              <Segmented<string> wrap label="Recurrent spatial memory channels" size="sm" value={formMemory.get()} onchange={(v) => formMemory.set(v)} options={MEMORY_OPTIONS} />
            </Field>
            <div class="two-col">
              <Field label="BPTT steps" for="wrun-bptt" hint="1–64 rollout steps per batch">
                <Input id="wrun-bptt" type="number" min={1} max={64} value={formBptt.get()} oninput={onInput(formBptt)} />
              </Field>
              <Field label="Self-forcing probability" for="wrun-sf" optional hint="0–1, or leave blank for the default">
                <Input id="wrun-sf" type="number" min={0} max={1} step="any" placeholder="Default" value={formSelfForcing.get()} oninput={onInput(formSelfForcing)} />
              </Field>
            </div>
            <div class="two-col">
              <Field label="Terminal oversample" for="wrun-term" optional hint="1–64× for done frames">
                <Input id="wrun-term" type="number" min={1} max={64} step={1} placeholder="Default" value={formTerminalOversample.get()} oninput={onInput(formTerminalOversample)} />
              </Field>
              <Field label="Spatial VAE" for="wrun-vae" optional
                hint={onCloud.get() ? 'Cloud runs train in pixel space.' : vaeSuggestions.get().length ? 'Choose a VAE or leave blank for pixel space.' : 'Leave empty for pixel space'}>
                <Input id="wrun-vae" disabled={onCloud.get()} list={!onCloud.get() && vaeSuggestions.get().length ? 'wrun-vae-options' : undefined}
                  placeholder={onCloud.get() ? 'Local only' : 'VAE ID'} value={onCloud.get() ? '' : formVaeId.get()} oninput={onInput(formVaeId)} />
                {vaeSuggestions.get().length ? (
                  <datalist id="wrun-vae-options">
                    <For each={vaeSuggestions.get()} key={(m) => m.id}>{(m) => <option value={m().id}>{m().name}</option>}</For>
                  </datalist>
                ) : null}
              </Field>
            </div>
            <div class="switches">
              <Switch label="RAM frame cache" hint="Cache resized training episodes in RAM for faster epochs." checked={formCacheRam.get()} onchange={(v) => formCacheRam.set(v)} />
              <Switch label="Horizontal flip augmentation" hint="Mirror episode frames and symmetric actions horizontally." checked={formFlipAugment.get()} onchange={(v) => formFlipAugment.set(v)} />
            </div>
          </div>
        </details>
      </form>
    </Dialog>
  );
}

css`
  .dialog-form, .group { display: flex; flex-direction: column; min-width: 0; gap: var(--space-4); }
  .group { gap: var(--space-3); border-top: 1px solid var(--line-subtle); padding-top: var(--space-4); }
  h3 { font-size: var(--type-md-size); font-weight: var(--weight-semibold); }
  .dialog-form :global(.seg) { width: 100%; }
  .dialog-form :global(.seg button) { flex: 1; }
  .two-col { display: grid; align-items: start; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-3); }
  .res-stack { display: flex; flex-direction: column; gap: var(--space-2); container-type: inline-size; }
  .preset-row { display: flex; flex-wrap: wrap; gap: var(--space-2); }
  @container (max-width: 379px) { .preset-row .preset-chip { flex-basis: 27%; } }
  .preset-chip { flex: 1 1 auto; min-height: var(--control-md); padding: 0 var(--space-2); border-radius: var(--radius-sm); border: 1px solid var(--line-control); background: var(--bg-inset); color: var(--text-secondary); font-size: var(--type-sm-size); cursor: pointer; }
  .preset-chip.on { background: var(--bg-active); border-color: var(--text-primary); color: var(--text-primary); font-weight: var(--weight-medium); }
  .prediction { display: grid; gap: var(--space-6); grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .adv-body .switches { display: flex; flex-direction: column; gap: var(--space-2); }
  .cloud-box { display: flex; flex-direction: column; gap: var(--space-2); padding: var(--space-3); border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-subtle); }
  .cloud-hint { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .hint-link { color: var(--accent-text); text-decoration: underline; }
  .offer-err { display: flex; align-items: center; gap: var(--space-2); flex-wrap: wrap; }
  .err-inline { font-size: var(--type-sm-size); color: var(--danger-text); }
  .advanced { border-top: 1px solid var(--line-subtle); padding-top: var(--space-3); }
  .advanced summary { display: flex; flex-wrap: wrap; min-height: var(--control-lg); align-items: center; gap: var(--space-2); cursor: pointer; font-size: var(--type-sm-size); font-weight: var(--weight-medium); color: var(--text-primary); list-style: none; }
  .advanced summary::-webkit-details-marker { display: none; }
  .advanced[open] summary :global(svg) { transform: rotate(90deg); }
  .adv-body { display: flex; flex-direction: column; gap: var(--space-3); margin-top: var(--space-3); }
  @media (hover: hover) { .preset-chip:hover { border-color: var(--line-control-hover); } }
  @media (pointer: coarse) { .preset-chip, .advanced summary, .switches :global(.switch) { min-height: 44px; } .dialog-form :global(.seg button) { padding-inline: var(--space-2); } }
  @media (max-width: 767px) {
    .source, .prediction, .adv-body .two-col, .cloud-box .two-col { grid-template-columns: minmax(0, 1fr); }
    .prediction { gap: var(--space-2); }
    .advanced summary .faint { width: 100%; }
  }
`;
