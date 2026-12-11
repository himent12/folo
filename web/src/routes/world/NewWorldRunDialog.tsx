// New World Training Run dialog: rectangular W×H presets & custom dims, cloud compute picker, and SOTA recipe controls.
import ChevronRight from '$icons/chevron-right';
import RotateCcw from '$icons/rotate-ccw';
import { computed, css, effect, For, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import type {
  CloudConnection, CloudProvider, Compute, CreateWorldRun, SystemInfo, WorldArch, WorldDataset, WorldModel,
  WorldOdeSolver, WorldRun,
} from '$lib/api/types';
import {
  availabilityNote, DEFAULT_HOURS, hasCloud, MAX_HOURS, maxCost, menuOrder, MIN_HOURS, offerLine, pickOffer,
  providerName, validHours,
} from '$lib/cloud';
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

export interface NewWorldRunDialogProps {
  open: boolean;
  onOpenChange: (next: boolean) => void;
  datasets: WorldDataset[];
  models: WorldModel[];
  system: SystemInfo | undefined;
  onCreated: (run: WorldRun) => void;
}

const LOCAL = 'local';

const ARCH_OPTIONS: { value: WorldArch; label: string }[] = [
  { value: 'folo-world-n', label: 'folo-world-n' },
  { value: 'folo-world-s', label: 'folo-world-s' },
  { value: 'folo-world-m', label: 'folo-world-m' },
];

const SOLVER_OPTIONS: { value: WorldOdeSolver; label: string }[] = [
  { value: 'euler', label: 'Euler' },
  { value: 'midpoint', label: 'Midpoint' },
  { value: 'heun', label: 'Heun' },
];

const MEMORY_OPTIONS: { value: string; label: string }[] = [
  { value: '0', label: 'Off' },
  { value: '16', label: '16 ch' },
  { value: '32', label: '32 ch' },
  { value: '64', label: '64 ch' },
];

export const WORLD_SIZE_PRESETS: readonly { label: string; width: number; height: number }[] = [
  { label: '64×64', width: 64, height: 64 },
  { label: '128×72', width: 128, height: 72 },
  { label: '128×128', width: 128, height: 128 },
  { label: '256×144', width: 256, height: 144 },
  { label: '256×256', width: 256, height: 256 },
];

function parseWholeInt(raw: string): number | null {
  const t = raw.trim();
  if (!/^-?\d+$/.test(t)) return null;
  const n = Number(t);
  return Number.isSafeInteger(n) ? n : null;
}

export default function NewWorldRunDialog(props: NewWorldRunDialogProps) {
  const formDatasetId = signal('');
  const formName = signal('');
  const formArch = signal<WorldArch>('folo-world-n');
  const formEpochs = signal('40');
  const formBatch = signal('16');
  const formWidth = signal('64');
  const formHeight = signal('64');
  const formContext = signal('4');
  const formSolver = signal<WorldOdeSolver>('euler');
  const formDenoise = signal('4');
  const formReward = signal(true);
  const formDone = signal(false);

  // Advanced / SOTA recipe state
  const advancedOpen = signal(false);
  const formMemory = signal('0');
  const formBptt = signal('1');
  const formSelfForcing = signal('');
  const formTerminalOversample = signal('');
  const formCacheRam = signal(false);
  const formFlipAugment = signal(false);
  const formVaeId = signal('');

  // Cloud compute target state (mirrors detector New Run pattern)
  const cloudTarget = signal<string>(LOCAL);
  const cloudOfferId = signal<string | null>(null);
  const cloudOfferChosen = signal(false);
  const cloudHours = signal<string>(String(DEFAULT_HOURS));
  let refreshOffers = false;

  const createBusy = signal(false);
  const status = new DialogStatus();

  const cloudOn = computed(() => hasCloud(props.system));
  const onCloud = computed(() => cloudOn.get() && cloudTarget.get() !== LOCAL);

  const connections = new Resource<CloudConnection[] | null>((s) => (cloudOn.get() ? hub.api.cloudConnections(s) : Promise.resolve(null)));
  const providers = new Resource<CloudProvider[] | null>((s) => (cloudOn.get() ? hub.api.cloudProviders(s) : Promise.resolve(null)));
  const offers = new Resource(async (s) => {
    const id = cloudTarget.get();
    if (!cloudOn.get() || id === LOCAL) return null;
    const fresh = refreshOffers;
    refreshOffers = false;
    return { id, ...(await hub.api.cloudOffers(id, s, fresh)) };
  });

  const selectedConn = computed(() => (cloudTarget.get() === LOCAL ? undefined : connections.data?.find((c) => c.id === cloudTarget.get())));
  const offerList = computed(() => (offers.data?.id === cloudTarget.get() ? offers.data.offers : null));
  const selectedOffer = computed(() => offerList.get()?.find((o) => o.id === cloudOfferId.get()));
  const selectedProvider = computed(() => {
    const c = selectedConn.get();
    return c ? providerName(c.provider, providers.data ?? undefined) : '';
  });
  const selectedProvisions = computed(() => {
    const c = selectedConn.get();
    return !!c && !!providers.data?.find((p) => p.id === c.provider)?.provisions;
  });

  // Auto-select first dataset
  effect(() => {
    const cur = untrack(() => formDatasetId.get());
    if (props.datasets.length && (!cur || !props.datasets.some((d) => d.id === cur))) {
      formDatasetId.set(props.datasets[0]!.id);
    }
  });

  // Auto-pick cheapest available GPU offer when cloud offers arrive
  effect(() => {
    const list = offerList.get();
    if (!list) return;
    untrack(() => {
      if (!(cloudOfferChosen.get() && selectedOffer.get())) {
        cloudOfferId.set(pickOffer(list, null));
      }
    });
  });

  // Clear stale error when dialog re-opens
  effect(() => {
    if (props.open) untrack(() => status.clear());
  });

  const datasetOptions = computed(() => props.datasets.map((d) => ({ value: d.id, label: d.name })));
  const vaeSuggestions = computed(() => props.models.filter((m) => m.imgsz === 0 || m.id.startsWith('wvae_')));

  const runOnOptions = computed(() => [
    { value: LOCAL, label: 'This machine' },
    ...(connections.data ?? []).map((c) => ({
      value: c.id,
      label: c.status === 'error' ? `${c.name} · ${c.error ?? 'check failed'}` : c.account ? `${c.name} · ${c.account}` : c.name,
      short: c.name,
      disabled: c.status === 'error',
      title: c.error ?? undefined,
    })),
  ]);

  const offerOptions = computed(() => {
    const list = offerList.get();
    if (!list) return [{ value: cloudOfferId.get() ?? '', label: 'Loading offers…' }];
    return menuOrder(list).map((o) => ({
      value: o.id,
      label: [offerLine(o, prefs.units), pricePerHour(o.price_per_hour), availabilityNote(o.availability)].filter(Boolean).join(' · '),
      short: offerLine({ ...o, detail: null }, prefs.units),
      disabled: o.availability === 'none',
    }));
  });

  const maxCostUsd = computed(() => {
    const o = selectedOffer.get();
    const h = Number(cloudHours.get());
    return o && Number.isFinite(h) && validHours(h) ? maxCost(o.price_per_hour, h) : null;
  });

  function chooseTarget(next: string) {
    cloudTarget.set(next);
    cloudOfferId.set(null);
    cloudOfferChosen.set(false);
  }

  function retryOffers() {
    refreshOffers = true;
    void offers.refresh();
  }

  function applyPreset(w: number, h: number) {
    formWidth.set(String(w));
    formHeight.set(String(h));
  }

  async function submitCreate(e: SubmitEvent) {
    e.preventDefault();
    if (createBusy.peek()) return;
    if (!formDatasetId.peek()) { status.show('error', 'Select a world dataset first.'); return; }

    const epochs = parseWholeInt(formEpochs.peek());
    if (epochs === null || epochs < 1 || epochs > 10_000) {
      status.show('error', 'Epochs must be an integer between 1 and 10,000.');
      return;
    }
    const batch = parseWholeInt(formBatch.peek());
    if (batch === null || batch < 1 || batch > 1024) {
      status.show('error', 'Batch size must be an integer between 1 and 1,024.');
      return;
    }
    const width = parseWholeInt(formWidth.peek());
    if (width === null || width < 8 || width > 512 || width % 8 !== 0) {
      status.show('error', 'Width must be a multiple of 8 between 8 and 512 px.');
      return;
    }
    const height = parseWholeInt(formHeight.peek());
    if (height === null || height < 8 || height > 512 || height % 8 !== 0) {
      status.show('error', 'Height must be a multiple of 8 between 8 and 512 px.');
      return;
    }
    const contextFrames = parseWholeInt(formContext.peek());
    if (contextFrames === null || contextFrames < 1 || contextFrames > 16) {
      status.show('error', 'Context frames must be an integer between 1 and 16.');
      return;
    }
    const denoiseSteps = parseWholeInt(formDenoise.peek());
    if (denoiseSteps === null || denoiseSteps < 1 || denoiseSteps > 128) {
      status.show('error', 'Denoise steps must be an integer between 1 and 128.');
      return;
    }

    const memoryChannels = Number(formMemory.peek()) || 0;
    const bpttSteps = parseWholeInt(formBptt.peek());
    if (bpttSteps === null || bpttSteps < 1 || bpttSteps > 64) {
      status.show('error', 'BPTT steps must be an integer between 1 and 64.');
      advancedOpen.set(true);
      return;
    }

    let selfForcingProb: number | undefined;
    const sfRaw = formSelfForcing.peek().trim();
    if (sfRaw !== '') {
      const sf = Number(sfRaw);
      if (!Number.isFinite(sf) || sf < 0 || sf > 1) {
        status.show('error', 'Self-forcing probability must be a number between 0 and 1.');
        advancedOpen.set(true);
        return;
      }
      selfForcingProb = sf;
    }

    let terminalOversample: number | undefined;
    const termRaw = formTerminalOversample.peek().trim();
    if (termRaw !== '') {
      const t = parseWholeInt(termRaw);
      if (t === null || t < 1 || t > 64) {
        status.show('error', 'Terminal oversample must be an integer between 1 and 64.');
        advancedOpen.set(true);
        return;
      }
      terminalOversample = t;
    }

    const vaeId = onCloud.peek() ? '' : formVaeId.peek().trim();

    let compute: Compute | undefined;
    if (onCloud.peek()) {
      const offer = selectedOffer.peek();
      if (!offer) {
        status.show('error', 'Pick a cloud GPU offer first.');
        return;
      }
      const hours = Number(cloudHours.peek());
      if (!Number.isFinite(hours) || !validHours(hours)) {
        status.show('error', `Stop-after limit must be between ${MIN_HOURS} and ${MAX_HOURS} hours.`);
        return;
      }
      compute = { connection_id: cloudTarget.peek(), offer_id: offer.id, max_hours: hours };
    }

    const payload: CreateWorldRun = {
      dataset_id: formDatasetId.peek(),
      name: formName.peek().trim() || undefined,
      arch: formArch.peek(),
      epochs,
      batch,
      imgsz: Math.max(width, height),
      width,
      height,
      context_frames: contextFrames,
      solver: formSolver.peek(),
      denoise_steps: denoiseSteps,
      predict_reward: formReward.peek(),
      predict_done: formDone.peek(),
      ...(memoryChannels > 0 ? { memory_channels: memoryChannels } : {}),
      ...(bpttSteps > 1 ? { bptt_steps: bpttSteps } : {}),
      ...(selfForcingProb !== undefined ? { self_forcing_prob: selfForcingProb } : {}),
      ...(terminalOversample !== undefined ? { terminal_oversample: terminalOversample } : {}),
      ...(formCacheRam.peek() ? { cache_ram: true } : {}),
      ...(formFlipAugment.peek() ? { flip_augment: true } : {}),
      ...(vaeId ? { vae_id: vaeId } : {}),
      ...(compute ? { device: 'auto', compute } : {}),
    };

    createBusy.set(true);
    status.clear();
    try {
      const created = await hub.api.createWorldRun(payload);
      props.onOpenChange(false);
      formName.set('');
      props.onCreated(created);
    } catch (err) {
      status.show('error', err instanceof Error ? err.message : String(err));
    } finally {
      createBusy.set(false);
    }
  }

  return (
    <Dialog
      size="lg"
      open={props.open}
      onclose={() => props.onOpenChange(false)}
      title="New world run"
      status={status}
      footer={() => (
        <>
          <Button variant="ghost" onclick={() => props.onOpenChange(false)}>Cancel</Button>
          <Button variant="primary" type="submit" form="world-run-form" loading={createBusy.get()}>Start training</Button>
        </>
      )}
    >
      <form id="world-run-form" class="dialog-form" onsubmit={(e) => void submitCreate(e)}>
        <div class="two-col source">
          <Field label="World dataset" for="wrun-ds">
            <Select id="wrun-ds" label="World dataset" value={formDatasetId.get()} options={datasetOptions.get()} onchange={(v) => formDatasetId.set(v)} />
          </Field>
          <Field label="Run name" for="wrun-name" optional>
            <Input id="wrun-name" placeholder="Use dataset and architecture" value={formName.get()} oninput={(e) => formName.set((e.currentTarget as HTMLInputElement).value)} />
          </Field>
        </div>
        <section class="group">
          <h3>Model and frames</h3>
          <Field label="Architecture">
            <Segmented<WorldArch> wrap label="World model architecture" size="sm" value={formArch.get()} onchange={(v) => formArch.set(v)} options={ARCH_OPTIONS} />
          </Field>

          {/* Rectangular Width × Height resolution presets + custom inputs */}
          <Field label="Resolution presets" hint="Multiples of 8 between 8 and 512 px.">
            <div class="res-stack">
              <div class="preset-row" role="group" aria-label="Resolution presets">
                <For each={WORLD_SIZE_PRESETS} key={(p) => p.label}>
                  {(p) => {
                    const active = () => Number(formWidth.get()) === p().width && Number(formHeight.get()) === p().height;
                    return (
                      <button
                        type="button"
                        class="preset-chip num"
                        class:on={active()}
                        aria-pressed={active()}
                        onclick={() => applyPreset(p().width, p().height)}
                      >
                        {p().label}
                      </button>
                    );
                  }}
                </For>
              </div>
              <div class="two-col">
                <Field label="Width (px)" for="wrun-width">
                  <Input id="wrun-width" type="number" min={8} max={512} step={8} value={formWidth.get()} oninput={(e) => formWidth.set((e.currentTarget as HTMLInputElement).value)} />
                </Field>
                <Field label="Height (px)" for="wrun-height">
                  <Input id="wrun-height" type="number" min={8} max={512} step={8} value={formHeight.get()} oninput={(e) => formHeight.set((e.currentTarget as HTMLInputElement).value)} />
                </Field>
              </div>
            </div>
          </Field>
        </section>
        <section class="group">
          <h3>Training</h3>
          <div class="two-col">
            <Field label="Epochs" for="wrun-ep">
              <Input id="wrun-ep" type="number" min={1} max={10000} value={formEpochs.get()} oninput={(e) => formEpochs.set((e.currentTarget as HTMLInputElement).value)} />
            </Field>
            <Field label="Batch size" for="wrun-batch">
              <Input id="wrun-batch" type="number" min={1} max={1024} value={formBatch.get()} oninput={(e) => formBatch.set((e.currentTarget as HTMLInputElement).value)} />
            </Field>
          </div>

          <div class="two-col">
            <Field label="Context frames" for="wrun-ctx">
              <Input id="wrun-ctx" type="number" min={1} max={16} value={formContext.get()} oninput={(e) => formContext.set((e.currentTarget as HTMLInputElement).value)} />
            </Field>
            <Field label="Denoise steps" for="wrun-denoise">
              <Input id="wrun-denoise" type="number" min={1} max={128} value={formDenoise.get()} oninput={(e) => formDenoise.set((e.currentTarget as HTMLInputElement).value)} />
            </Field>
          </div>

          <Field label="ODE solver">
            <Segmented<WorldOdeSolver> wrap label="ODE solver" size="sm" value={formSolver.get()} onchange={(v) => formSolver.set(v)} options={SOLVER_OPTIONS} />
          </Field>

          <div class="switches prediction">
            <Switch label="Predict reward" checked={formReward.get()} onchange={(v) => formReward.set(v)} />
            <Switch label="Predict episode end" checked={formDone.get()} onchange={(v) => formDone.set(v)} />
          </div>
        </section>

        {/* Cloud compute picker (reuses detector New Run cloud connection/offer pattern) */}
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
              <p class="cloud-hint">
                Connect a cloud in <a class="hint-link" href={href('/settings?section=cloud')}>Settings</a> to train on a rented GPU.
              </p>
            ) : (
              <p class="cloud-hint">This server’s own GPU or CPU.</p>
            )}

            {onCloud.get() ? (
              <div class="two-col">
                <Field label="Cloud GPU" for="wrun-offer">
                  {offers.error && !offerList.get() ? (
                    <div class="offer-err">
                      <span class="err-inline">{sentence(offers.error instanceof Error ? offers.error.message : String(offers.error), true)}</span>
                      <Button size="sm" icon={RotateCcw} onclick={retryOffers}>Retry</Button>
                    </div>
                  ) : (
                    <Select
                      id="wrun-offer"
                      label="Cloud GPU"
                      value={cloudOfferId.get() ?? ''}
                      options={offerOptions.get()}
                      disabled={!offerList.get()}
                      onchange={(v) => { cloudOfferId.set(v); cloudOfferChosen.set(true); }}
                    />
                  )}
                </Field>
                <Field
                  label="Stop after"
                  for="wrun-hours"
                  hint={selectedProvisions.get() && maxCostUsd.get() !== null ? `Max ${usd(maxCostUsd.get()!)}` : '0.25–720 hours'}
                >
                  <Input
                    id="wrun-hours"
                    type="number"
                    min={MIN_HOURS}
                    max={MAX_HOURS}
                    step={0.25}
                    suffix="hours"
                    value={cloudHours.get()}
                    oninput={(e) => cloudHours.set((e.currentTarget as HTMLInputElement).value)}
                  />
                </Field>
              </div>
            ) : null}
          </div>
        ) : null}

        {/* Advanced / SOTA recipe section */}
        <details
          class="advanced"
          open={advancedOpen.get()}
          ontoggle={(e) => advancedOpen.set((e.currentTarget as HTMLDetailsElement).open)}
        >
          <summary>
            <ChevronRight size={14} aria-hidden="true" />
            <span>Advanced settings</span>
            <span class="faint">Memory, BPTT, self-forcing, cache and VAE</span>
          </summary>
          <div class="adv-body">
            <Field label="Recurrent spatial memory" hint="Keep these channels between rollout steps.">
              <Segmented<string> wrap
                label="Recurrent spatial memory channels"
                size="sm"
                value={formMemory.get()}
                onchange={(v) => formMemory.set(v)}
                options={MEMORY_OPTIONS}
              />
            </Field>
            <div class="two-col">
              <Field label="BPTT steps" for="wrun-bptt" hint="1–64 rollout steps per batch">
                <Input id="wrun-bptt" type="number" min={1} max={64} value={formBptt.get()} oninput={(e) => formBptt.set((e.currentTarget as HTMLInputElement).value)} />
              </Field>
              <Field label="Self-forcing probability" for="wrun-sf" optional hint="0–1, or leave blank for the default">
                <Input id="wrun-sf" type="number" min={0} max={1} step="any" placeholder="Default" value={formSelfForcing.get()} oninput={(e) => formSelfForcing.set((e.currentTarget as HTMLInputElement).value)} />
              </Field>
            </div>
            <div class="two-col">
              <Field label="Terminal oversample" for="wrun-term" optional hint="1–64× for done frames">
                <Input id="wrun-term" type="number" min={1} max={64} step={1} placeholder="Default" value={formTerminalOversample.get()} oninput={(e) => formTerminalOversample.set((e.currentTarget as HTMLInputElement).value)} />
              </Field>
              <Field
                label="Spatial VAE"
                for="wrun-vae"
                optional
                hint={
                  onCloud.get()
                    ? 'Cloud runs train in pixel space.'
                    : vaeSuggestions.get().length
                      ? 'Choose a VAE or leave blank for pixel space.'
                      : 'Leave empty for pixel space'
                }
              >
                <Input
                  id="wrun-vae"
                  disabled={onCloud.get()}
                  list={!onCloud.get() && vaeSuggestions.get().length ? 'wrun-vae-options' : undefined}
                  placeholder={onCloud.get() ? 'Local only' : 'VAE ID'}
                  value={onCloud.get() ? '' : formVaeId.get()}
                  oninput={(e) => formVaeId.set((e.currentTarget as HTMLInputElement).value)}
                />
                {vaeSuggestions.get().length ? (
                  <datalist id="wrun-vae-options">
                    <For each={vaeSuggestions.get()} key={(m) => m.id}>
                      {(m) => <option value={m().id}>{m().name}</option>}
                    </For>
                  </datalist>
                ) : null}
              </Field>
            </div>
            <div class="switches">
              <Switch
                label="RAM frame cache"
                hint="Cache resized training episodes in RAM for faster epochs."
                checked={formCacheRam.get()}
                onchange={(v) => formCacheRam.set(v)}
              />
              <Switch
                label="Horizontal flip augmentation"
                hint="Mirror episode frames and symmetric actions horizontally."
                checked={formFlipAugment.get()}
                onchange={(v) => formFlipAugment.set(v)}
              />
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
  .res-stack { display: flex; flex-direction: column; gap: var(--space-2); }
  .preset-row { display: flex; flex-wrap: wrap; gap: var(--space-2); }
  .res-stack { container-type: inline-size; }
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
  @media (pointer: coarse) {
    .preset-chip, .advanced summary, .switches :global(.switch) { min-height: 44px; }
    .dialog-form :global(.seg button) { padding-inline: var(--space-2); }
  }
  @media (max-width: 767px) {
    .source, .prediction, .adv-body .two-col, .cloud-box .two-col { grid-template-columns: minmax(0, 1fr); }
    .prediction { gap: var(--space-2); }
    .advanced summary .faint { width: 100%; }
  }
`;
