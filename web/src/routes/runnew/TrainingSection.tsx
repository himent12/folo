// New run, section 3: epochs, batch/image size, cloud/local compute target, device, mixed precision, and advanced settings.
import ChevronRight from '$icons/chevron-right';
import CircleAlert from '$icons/circle-alert';
import RotateCcw from '$icons/rotate-ccw';
import { computed, css } from 'fw';
import { isFolo2Arch } from '$lib/arch';
import { availabilityNote, maxCost, menuOrder, offerLine, validHours } from '$lib/cloud';
import { deviceName, pricePerHour, sentence, usd } from '$lib/format';
import { prefs } from '$lib/prefs';
import { href } from '$lib/router';
import { seedArrows } from '$lib/seed';
import Button from '$lib/ui/Button';
import DriverReport from '$lib/ui/DriverReport';
import Field from '$lib/ui/Field.tsx';
import Input from '$lib/ui/Input';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Remedy from '$lib/ui/Remedy';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Switch from '$lib/ui/Switch';
import { optimizerLabel } from '../run/resolved';
import { LOCAL } from './cloudPick';
import { IMGSZ_OPTIONS } from './draft';
import { AMP_SPEEDUP } from './estimate';
import type { RunNewState } from './state';

const BATCHES = ['8', '16', '32', '64'];
const OPTIMIZERS = ['auto', 'sgd', 'adamw', 'musgd'] as const;
const withValue = (list: string[], v: string) => (list.includes(v) ? list : [...list, v].sort((a, b) => Number(a) - Number(b)));

function AlertLine(p: { id: string; text: string }) {
  return (
    <p class="sw-err" id={p.id} role="alert">
      <CircleAlert size={14} strokeWidth={1.75} aria-hidden="true" />
      <span>{p.text}</span>
    </p>
  );
}

export default function TrainingSection(props: { s: RunNewState }) {
  const s = props.s;
  const cp = s.cloudPick;
  const err = () => s.errors.get();

  const ampHint = computed(() => {
    if (s.onCloud.get()) return 'Checked on the instance when it boots.';
    const x = AMP_SPEEDUP[s.arch.get()];
    return x ? `f16 on tensor cores: about ${x.toFixed(1)}× faster, 40% less memory.` : 'f16 on tensor cores: faster, about 40% less memory.';
  });
  const lrHint = computed(() =>
    s.optimizer.get() === 'auto'
      ? `Not used with Auto, which picks ${isFolo2Arch(s.arch.get()) && s.weights.get() === 'none' ? '0.012' : '0.01'}. Choose an optimizer to set it.`
      : 'Warmup 3 epochs, then linear to 1%.',
  );

  function useAuto() {
    s.device.set('auto');
    document.getElementById('device')?.focus();
  }

  const offers = () => cp.offerList.get();
  const chosen = () => cp.offer.get();
  const most = () => {
    const c = chosen();
    const h = cp.hours.get();
    return c && validHours(h) ? maxCost(c.price_per_hour, h) : null;
  };

  return (
    <Panel title="3 · Training" id="sec-train">
      <div class="fields">
        <Field label="Epochs" for="epochs" error={err().epochs}>
          <Input id="epochs" type="number" min="1" max="10000" step="1" bind:value={s.epochs} invalid={!!err().epochs} suffix="epochs" />
        </Field>
        <Field label="Batch size" for="batch" hint="Images per batch. Lower it if GPU memory runs out.">
          <span class="with-was">
            <Segmented id="batch" label="Batch size" bind:value={s.batch} options={withValue(BATCHES, s.batch.get()).map((v) => ({ value: v, label: v }))} />
            {s.was('batch') ? <span class="was">was {s.oomRun.get()?.config.batch}</span> : null}
          </span>
        </Field>
        <Field
          label="Image size"
          for="imgsz"
          hint={
            !s.imgszChosen.get() && s.datasetImgsz.get() !== null && s.datasetImgsz.get()! < 640
              ? `Longer side in pixels. ${s.dataset.get()?.name}'s images are all ${s.datasetImgsz.get()} px.`
              : 'Longer side in pixels, letterboxed.'
          }
        >
          <span class="with-was">
            <Segmented id="imgsz" label="Image size" bind:value={s.imgsz} onchange={() => s.imgszChosen.set(true)} options={withValue(IMGSZ_OPTIONS, s.imgsz.get()).map((v) => ({ value: v, label: v }))} />
            {s.was('imgsz') ? <span class="was">was {s.oomRun.get()?.config.imgsz}</span> : null}
          </span>
        </Field>

        {s.cloudOn.get() ? (
          <>
            <div class="field runon" class:invalid={!!err().runon}>
              <div class="dev-top"><label for="runon">Run on</label></div>
              <Select
                id="runon"
                bind:value={cp.target}
                onchange={(v) => cp.choose(v)}
                invalid={!!err().runon}
                describedby={err().runon ? 'runon-error' : 'runon-hint'}
                options={[
                  { value: LOCAL, label: 'This machine' },
                  ...(cp.connections.data ?? []).map((c) => ({
                    value: c.id,
                    label: c.status === 'error' ? `${c.name} · ${c.error ?? 'check failed'}` : c.account ? `${c.name} · ${c.account}` : c.name,
                    short: c.name,
                    disabled: c.status === 'error',
                    title: c.error ?? undefined,
                  })),
                ]}
              />
              {err().runon ? (
                <div class="dev-line">
                  <AlertLine id="runon-error" text={err().runon!} />
                  {s.onCloud.get() && isFolo2Arch(s.arch.get()) ? <Button size="sm" onclick={() => cp.choose(LOCAL)}>Use This machine</Button> : null}
                </div>
              ) : cp.lost.get() ? (
                <p class="dev-hint" id="runon-hint">{cp.lost.get()}</p>
              ) : cp.connection.get() ? (
                <p class="dev-hint num" id="runon-hint">
                  <Meta>
                    {cp.connection.get()!.name !== cp.provider ? <span>{cp.provider}</span> : null}
                    {cp.connection.get()!.account ? <span>{cp.connection.get()!.account}</span> : null}
                    {cp.connection.get()!.balance_usd !== null ? <span>Balance {usd(cp.connection.get()!.balance_usd)}</span> : null}
                  </Meta>
                </p>
              ) : cp.connections.data && !cp.connections.data.length ? (
                <p class="dev-hint" id="runon-hint">
                  Connect a cloud in <a class="hint-link" href={href('/settings?section=cloud')}>Settings</a> to train on a rented GPU.
                </p>
              ) : (
                <p class="dev-hint" id="runon-hint">
                  {isFolo2Arch(s.arch.get()) ? 'This server’s own GPU or CPU. Cloud runs currently support FOLO v1 only.' : 'This server’s own GPU or CPU.'}
                </p>
              )}
            </div>
            {s.onCloud.get() ? (
              <>
                <div class="field offer" class:invalid={!!err().offer}>
                  <div class="dev-top"><label for="offer">GPU</label></div>
                  {cp.offers.error && !offers() ? (
                    <div class="dev-line">
                      <AlertLine id="offer-error" text={sentence(cp.offers.error instanceof Error ? cp.offers.error.message : String(cp.offers.error), true)} />
                      <Button size="sm" icon={RotateCcw} onclick={() => cp.retryOffers()}>Retry</Button>
                    </div>
                  ) : (
                    <>
                      <Select
                        id="offer"
                        value={cp.offerId.get() ?? ''}
                        onchange={(v) => (cp.offerId.set(v), cp.offerChosen.set(true))}
                        disabled={!offers()}
                        invalid={!!err().offer}
                        describedby={err().offer ? 'offer-error' : 'offer-hint'}
                        options={
                          offers()
                            ? menuOrder(offers()!).map((o) => ({
                                value: o.id,
                                label: [offerLine(o, prefs.units), pricePerHour(o.price_per_hour), availabilityNote(o.availability)].filter(Boolean).join(' · '),
                                short: offerLine({ ...o, detail: null }, prefs.units),
                                disabled: o.availability === 'none',
                              }))
                            : [{ value: cp.offerId.get() ?? '', label: 'Loading offers…' }]
                        }
                      />
                      {err().offer ? (
                        <AlertLine id="offer-error" text={err().offer!} />
                      ) : chosen() ? (
                        <p class="dev-hint num" id="offer-hint">
                          <Meta>
                            <span class="price">{chosen()!.price_per_hour === null ? 'Not billed' : pricePerHour(chosen()!.price_per_hour)}</span>
                            {chosen()!.detail ? <span>{chosen()!.detail}</span> : null}
                            {chosen()!.region ? <span>{chosen()!.region}</span> : null}
                            {availabilityNote(chosen()!.availability) ? <span>{availabilityNote(chosen()!.availability)}</span> : null}
                          </Meta>
                        </p>
                      ) : (
                        <p class="dev-hint" id="offer-hint">{offers() ? 'Nothing is available on this connection now.' : 'Asking the provider what it can run on.'}</p>
                      )}
                    </>
                  )}
                </div>
                <Field
                  label="Stop after"
                  for="hours"
                  error={err().hours}
                  hint={
                    cp.provisions
                      ? `The run is stopped and the instance terminated after this long at the latest.${most() !== null ? ` It cannot cost more than ${usd(most()!)}.` : ''}`
                      : 'The run is stopped after this long at the latest.'
                  }
                >
                  <Input
                    id="hours"
                    type="number"
                    min="0.25"
                    max="720"
                    step="0.25"
                    bind:value={{ get: () => cp.hours.get(), set: (v) => cp.editHours(v) }}
                    oninput={() => cp.hoursEdited.set(true)}
                    invalid={!!err().hours}
                    suffix="hours"
                  />
                </Field>
                {cp.provisions && s.spotResumeOn.get() ? (
                  <Field
                    label="Spot auto-resume"
                    for="preempt"
                    error={err().preempt}
                    hint={
                      cp.preemptRetries.get() === 0
                        ? 'Disabled: a preempted spot instance ends the run instead of re-provisioning.'
                        : 'Automatic recovery attempts from synced checkpoints on spot preemption (0 disables).'
                    }
                  >
                    <Input id="preempt" type="number" min="0" max="20" step="1" bind:value={cp.preemptRetries} invalid={!!err().preempt} suffix="retries" />
                  </Field>
                ) : null}
              </>
            ) : null}
          </>
        ) : null}

        {s.onCloud.get() ? (
          <div class="field dev">
            <div class="dev-top"><span class="dev-label">Device</span></div>
            <p class="dev-fact">{cp.provisions ? 'The instance’s GPU' : 'The server’s GPU'}</p>
            <p class="dev-hint">The worker picks it when it trains.</p>
          </div>
        ) : (
          <div class="field dev" class:invalid={!!s.deviceMsg.get()}>
            <div class="dev-top">
              <label for="device">Device</label>
              {s.was('device') ? <span class="was">was {s.oomRun.get()?.config.device}</span> : null}
            </div>
            <Select
              id="device"
              bind:value={s.device}
              invalid={!!s.deviceMsg.get()}
              describedby={s.deviceMsg.get() ? 'device-error' : 'device-hint'}
              options={[
                { value: 'auto', label: `Auto${s.gpu.get() ? ` · ${deviceName(s.gpu.get()!.name)}` : ''}` },
                ...(s.system.data?.gpus ?? []).map((g) => ({ value: `gpu:${g.ordinal}`, label: `gpu:${g.ordinal} · ${deviceName(g.name)}` })),
                ...(s.device.get().startsWith('gpu:') && s.system.data && !s.system.data.gpus.some((g) => `gpu:${g.ordinal}` === s.device.get())
                  ? [{ value: s.device.get(), label: `${s.device.get()} · not found` }]
                  : []),
                { value: 'cpu', label: `CPU${s.system.data ? ` · ${s.system.data.cpu.threads} threads` : ''}` },
              ]}
            />
            {s.deviceMsg.get() && s.deviceErr.get() ? (
              <div class="dev-err">
                <div class="dev-line">
                  <p id="device-error" role="alert">{s.deviceMsg.get()}</p>
                  <Button size="sm" onclick={useAuto}>Use Auto</Button>
                </div>
                {s.deviceErr.get()!.detail ? (
                  <details class="dev-detail">
                    <summary><ChevronRight size={12} aria-hidden="true" />Technical details</summary>
                    <p>{s.deviceErr.get()!.detail}</p>
                  </details>
                ) : null}
              </div>
            ) : (
              <p class="dev-hint" id="device-hint">Auto prefers the GPU over the CPU.</p>
            )}
          </div>
        )}

        {s.caps.get() || s.onCloud.get() ? (
          <div class="field sw-field amp" class:off={!!s.ampBlock.get()}>
            <Switch
              id="amp"
              label="Mixed precision"
              checked={s.ampOn.get()}
              onchange={(v) => (s.amp.set(v), s.ampRefused.set(null))}
              disabled={!!s.ampBlock.get()}
              describedby={s.ampErr.get() && s.ampOn.get() ? 'amp-error' : s.ampBlock.get() ? 'amp-why' : 'amp-hint'}
            />
            {s.ampErr.get() && s.ampOn.get() ? (
              <>
                <AlertLine id="amp-error" text="Mixed precision is unavailable: the server cannot use it now. Turn it off to train in full precision." />
                <div class="sw-why"><DriverReport report={s.ampErr.get()!.message} /></div>
              </>
            ) : s.ampErr.get() && !s.ampBlock.get() ? (
              <p class="sw-hint" id="amp-hint">The server refused mixed precision; this run trains in full precision.</p>
            ) : s.ampBlock.get() ? (
              <div class="sw-why">
                <Remedy compact id="amp-why" cause={s.ampBlock.get()!.why} shell={s.ampBlock.get()!.shell} command={s.ampBlock.get()!.command} report={s.ampErr.get()?.message ?? s.ampBlock.get()!.raw} />
              </div>
            ) : (
              <p class="sw-hint" id="amp-hint">{ampHint.get()}</p>
            )}
          </div>
        ) : null}
      </div>

      <details class="advanced" open={s.advancedOpen.get()} ontoggle={(e) => s.advancedOpen.set((e.currentTarget as HTMLDetailsElement).open)}>
        <summary><ChevronRight size={14} /> Advanced <span class="faint">optimizer, learning rate, seed, head</span></summary>
        <div class="fields">
          <Field label="Optimizer" for="opt">
            <Select id="opt" bind:value={s.optimizer} options={OPTIMIZERS.map((value) => ({ value, label: optimizerLabel(value) }))} />
          </Field>
          <Field label="Initial learning rate" for="lr0" error={err().lr0} hint={lrHint.get()}>
            <Input id="lr0" type="number" step="0.001" min="0" bind:value={s.lr0} invalid={!!err().lr0} />
          </Field>
          <Field label="Seed" for="seed" hint="Same seed, same run." error={err().seed}>
            <Input id="seed" inputmode="numeric" bind:value={s.seed} onkeydown={seedArrows(s.seed)} invalid={!!err().seed} />
          </Field>
          <div class="field sw-field">
            <Switch id="head" label="End-to-end (no NMS)" checked={s.e2e.get()} onchange={(v) => s.e2e.set(v)} describedby="head-hint" />
            <p class="sw-hint" id="head-hint">No NMS step at inference; about 0.015 lower mAP50-95 than NMS on the same model.</p>
          </div>
        </div>
      </details>
    </Panel>
  );
}

css`
  .fields { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); grid-auto-rows: auto minmax(var(--control-md), auto) auto; gap: 0 var(--space-5); }
  .fields > :global(div.field) { grid-row: span 3; display: grid; grid-template-rows: subgrid; row-gap: 6px; align-items: start; padding-bottom: var(--space-4); }
  .fields > :global(div.field > :first-child) { align-self: end; }
  .fields > :global(div.field > p), .fields > :global(div.field > .dev-err) { align-self: start; }
  .dev-top { display: flex; justify-content: space-between; align-items: baseline; gap: var(--space-2); }
  .dev-top label, .dev-label, .fields > .sw-field :global(.switch .label) { color: var(--text-secondary); font-weight: var(--weight-medium); }
  .dev-fact { display: flex; align-items: center; min-height: var(--control-md); color: var(--text-primary); }
  .dev-hint .price { color: var(--text-secondary); }
  .hint-link { color: var(--text-primary); text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  .hint-link:hover { text-decoration-color: var(--text-secondary); }
  .dev-hint, .dev-detail p, .sw-hint { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .dev-detail p { margin-top: var(--space-1); overflow-wrap: anywhere; }
  .sw-hint { text-wrap: pretty; }
  .dev-err { display: grid; gap: var(--space-1); }
  .dev-line { display: flex; align-items: flex-start; justify-content: space-between; gap: var(--space-3); }
  .dev-line p { padding-top: var(--space-1); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--danger-text); }
  .dev-line :global(.btn) { flex-shrink: 0; }
  .dev-detail summary, .advanced summary { align-items: center; cursor: pointer; list-style: none; border-radius: var(--radius-sm); }
  .dev-detail summary { display: inline-flex; gap: var(--space-1); font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .dev-detail summary::-webkit-details-marker, .advanced summary::-webkit-details-marker { display: none; }
  .dev-detail summary:hover, .advanced summary:hover { color: var(--text-primary); }
  .dev-detail summary :global(svg), .advanced summary :global(svg) { transition: transform var(--dur-fast) var(--ease-standard); }
  .dev-detail[open] summary :global(svg), .advanced[open] summary :global(svg) { transform: rotate(90deg); }
  .fields > .sw-field.amp { grid-column: 1 / -1; grid-row: auto; grid-template-rows: none; }
  .fields > .sw-field > .sw-why { align-self: start; min-width: 0; }
  .sw-err { display: flex; gap: var(--space-1); align-items: flex-start; max-inline-size: var(--measure); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--danger-text); text-wrap: pretty; overflow-wrap: anywhere; }
  .sw-err :global(svg) { flex: none; margin-top: 1px; }
  .with-was { display: flex; align-items: center; gap: var(--space-3); min-width: 0; }
  .with-was .was { white-space: nowrap; }
  .was { font-size: var(--type-sm-size); color: var(--text-secondary); font-variant-numeric: tabular-nums; }
  .advanced { margin-top: var(--space-4); border-top: 1px solid var(--line-subtle); padding-top: var(--space-3); }
  .advanced summary { display: flex; gap: var(--space-2); height: var(--control-md); color: var(--text-secondary); font-weight: var(--weight-medium); }
  .advanced summary .faint { font-weight: var(--weight-regular); }
  .advanced[open] .fields { margin-top: var(--space-3); }
  @media (pointer: coarse) {
    .dev-detail summary, .sw-field :global(.switch) { min-height: 44px; }
    .advanced summary { height: 44px; }
  }
  @media (max-width: 767px) {
    .fields { grid-template-columns: minmax(0, 1fr); }
    .fields > .sw-field { grid-row: auto; grid-template-rows: none; }
  }
`;
