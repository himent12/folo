// New run, sections 3 & 4: training settings (epochs, batch/imgsz, cloud/local compute, AMP, advanced) and augmentation controls + preview.
import ChevronRight from '$icons/chevron-right';
import CircleAlert from '$icons/circle-alert';
import RotateCcw from '$icons/rotate-ccw';
import Shuffle from '$icons/shuffle';
import { computed, css, deep, For, Index, signal } from 'fw';
import { rng } from '$lib/api/mock/rng';
import type { Augment, DatasetImage as Img } from '$lib/api/types';
import { isFolo2Arch } from '$lib/arch';
import { MAX_SWARM_SIZE, availabilityNote, maxCost, menuOrder, offerLine, stopAfterHint, validHours } from '$lib/cloud';
import DatasetImage from '$lib/detect/DatasetImage';
import { deviceName, num, pricePerHour, sentence, usd } from '$lib/format';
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
import Slider from '$lib/ui/Slider';
import Switch from '$lib/ui/Switch';
import { optimizerLabel } from '../run/resolved';
import { DEFAULT_AUGMENT, IMGSZ_OPTIONS } from './draft';
import { AMP_SPEEDUP } from './estimate';
import { LOCAL, type RunNewState } from './state';

const BATCHES = ['8', '16', '32', '64'], OPTIMIZERS = ['auto', 'sgd', 'adamw', 'musgd'] as const;
const withValue = (list: string[], v: string) => (list.includes(v) ? list : [...list, v].sort((a, b) => Number(a) - Number(b)));
const AlertLine = (p: { id: string; text: string }) => <p class="sw-err" id={p.id} role="alert"><CircleAlert size={14} strokeWidth={1.75} aria-hidden="true" /><span>{p.text}</span></p>;

/** New run, section 3: epochs, batch/image size, cloud/local compute target, device, mixed precision, and advanced settings. */
export default function TrainingSection(props: { s: RunNewState }) {
  const s = props.s, cp = s.cloudPick, err = () => s.errors.get();
  const ampHint = computed(() => {
    if (s.onCloud.get()) return 'Checked on the instance when it boots.';
    const x = AMP_SPEEDUP[s.arch.get()];
    return x ? `f16 on tensor cores: about ${x.toFixed(1)}× faster, 40% less memory.` : 'f16 on tensor cores: faster, about 40% less memory.';
  });
  const lrHint = computed(() => (s.optimizer.get() === 'auto' ? `Not used with Auto, which picks ${isFolo2Arch(s.arch.get()) && s.weights.get() === 'none' ? '0.012' : '0.01'}. Choose an optimizer to set it.` : 'Warmup 3 epochs, then linear to 1%.'));
  const useAuto = () => { s.device.set('auto'); document.getElementById('device')?.focus(); };
  const offers = () => cp.offerList.get(), chosen = () => cp.offer.get();
  const estimateAtStop = () => { const c = chosen(), h = cp.hours.get(); return c && validHours(h) ? maxCost(c.price_per_hour, h) : null; };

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
        <Field label="Image size" for="imgsz" hint={!s.imgszChosen.get() && s.datasetImgsz.get() !== null && s.datasetImgsz.get()! < 640 ? `Longer side in pixels. ${s.dataset.get()?.name}'s images are all ${s.datasetImgsz.get()} px.` : 'Longer side in pixels, letterboxed.'}>
          <span class="with-was">
            <Segmented id="imgsz" label="Image size" bind:value={s.imgsz} onchange={() => s.imgszChosen.set(true)} options={withValue(IMGSZ_OPTIONS, s.imgsz.get()).map((v) => ({ value: v, label: v }))} />
            {s.was('imgsz') ? <span class="was">was {s.oomRun.get()?.config.imgsz}</span> : null}
          </span>
        </Field>

        {s.cloudOn.get() ? (
          <>
            <div class="field runon" class:invalid={!!err().runon}>
              <div class="dev-top"><label for="runon">Run on</label></div>
              <Select id="runon" bind:value={cp.target} onchange={(v) => cp.choose(v)} invalid={!!err().runon} describedby={err().runon ? 'runon-error' : 'runon-hint'}
                options={[{ value: LOCAL, label: 'This machine' }, ...(cp.connections.data ?? []).map((c) => ({ value: c.id, label: c.status === 'error' ? `${c.name} · ${c.error ?? 'check failed'}` : c.account ? `${c.name} · ${c.account}` : c.name, short: c.name, disabled: c.status === 'error', title: c.error ?? undefined }))]} />
              {err().runon ? (
                <div class="dev-line">
                  <AlertLine id="runon-error" text={err().runon!} />
                  {s.onCloud.get() && isFolo2Arch(s.arch.get()) ? <Button size="sm" onclick={() => cp.choose(LOCAL)}>Use This machine</Button> : null}
                </div>
              ) : cp.lost.get() ? <p class="dev-hint" id="runon-hint">{cp.lost.get()}</p>
                : cp.connection.get() ? (
                  <p class="dev-hint num" id="runon-hint"><Meta>{cp.connection.get()!.name !== cp.provider ? <span>{cp.provider}</span> : null}{cp.connection.get()!.account ? <span>{cp.connection.get()!.account}</span> : null}{cp.connection.get()!.balance_usd !== null ? <span>Balance {usd(cp.connection.get()!.balance_usd)}</span> : null}</Meta></p>
                ) : cp.connections.data && !cp.connections.data.length ? (
                  <p class="dev-hint" id="runon-hint">Connect a cloud in <a class="hint-link" href={href('/settings?section=cloud')}>Settings</a> to train on a rented GPU.</p>
                ) : <p class="dev-hint" id="runon-hint">{isFolo2Arch(s.arch.get()) ? 'This server’s own GPU or CPU. Cloud runs currently support FOLO v1 only.' : 'This server’s own GPU or CPU.'}</p>}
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
                      <Select id="offer" value={cp.offerId.get() ?? ''} onchange={(v) => (cp.offerId.set(v), cp.offerChosen.set(true))} disabled={!offers()} invalid={!!err().offer} describedby={err().offer ? 'offer-error' : 'offer-hint'}
                        options={offers() ? menuOrder(offers()!).map((o) => ({ value: o.id, label: [offerLine(o, prefs.units), pricePerHour(o.price_per_hour), availabilityNote(o.availability)].filter(Boolean).join(' · '), short: offerLine({ ...o, detail: null }, prefs.units), disabled: o.availability === 'none' })) : [{ value: cp.offerId.get() ?? '', label: 'Loading offers…' }]} />
                      {err().offer ? <AlertLine id="offer-error" text={err().offer!} />
                        : chosen() ? (
                          <p class="dev-hint num" id="offer-hint"><Meta><span class="price">{cp.connection.get()?.provider === 'colab' ? 'Colab compute units' : chosen()!.price_per_hour === null ? 'Not billed' : pricePerHour(chosen()!.price_per_hour)}</span>{chosen()!.detail ? <span>{chosen()!.detail}</span> : null}{chosen()!.region ? <span>{chosen()!.region}</span> : null}{availabilityNote(chosen()!.availability) ? <span>{availabilityNote(chosen()!.availability)}</span> : null}</Meta></p>
                        ) : <p class="dev-hint" id="offer-hint">{offers() ? 'Nothing is available on this connection now.' : 'Asking the provider what it can run on.'}</p>}
                    </>
                  )}
                </div>
                {cp.canSwarm ? (
                  <Field label="GPU swarm" for="swarm" error={err().swarm}
                    hint={cp.width > 1
                      ? `Split each epoch across ${cp.width} paid runtimes. Each GPU gets a batch of ${s.batchN.get()} and uses compute units. Colab must allow ${cp.width} simultaneous runtimes.`
                      : 'Choose more than one GPU to train a single model across paid Colab runtimes. A positive compute-unit balance is required.'}>
                    <Input id="swarm" type="number" min="1" max={String(MAX_SWARM_SIZE)} step="1" bind:value={cp.swarmSize} invalid={!!err().swarm} suffix={cp.width === 1 ? 'GPU' : 'GPUs'} />
                  </Field>
                ) : null}
                <Field label="Stop after" for="hours" error={err().hours} hint={cp.width > 1 ? `One wall-clock limit for all ${cp.width} runtimes, including setup.` : stopAfterHint(cp.provisions, estimateAtStop())}>
                  <Input id="hours" type="number" min="0.25" max="720" step="0.25" bind:value={{ get: () => cp.hours.get(), set: (v) => cp.editHours(v) }} oninput={() => cp.hoursEdited.set(true)} invalid={!!err().hours} suffix="hours" />
                </Field>
                {cp.provisions && s.spotResumeOn.get() ? (
                  <Field label={cp.width > 1 ? "Swarm retries" : "Spot auto-resume"} for="preempt" error={err().preempt} hint={cp.width > 1 ? 'If Colab removes a GPU, restart the group from the latest synced checkpoint. Set 0 to disable.' : cp.preemptRetries.get() === 0 ? 'Disabled: a preempted spot instance ends the run instead of re-provisioning.' : 'Automatic recovery attempts from synced checkpoints on spot preemption (0 disables).'}>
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
            <div class="dev-top"><label for="device">Device</label>{s.was('device') ? <span class="was">was {s.oomRun.get()?.config.device}</span> : null}</div>
            <Select id="device" bind:value={s.device} invalid={!!s.deviceMsg.get()} describedby={s.deviceMsg.get() ? 'device-error' : 'device-hint'}
              options={[
                { value: 'auto', label: `Auto${s.gpu.get() ? ` · ${deviceName(s.gpu.get()!.name)}` : ''}` },
                ...(s.system.data?.gpus ?? []).map((g) => ({ value: `gpu:${g.ordinal}`, label: `gpu:${g.ordinal} · ${deviceName(g.name)}` })),
                ...(s.device.get().startsWith('gpu:') && s.system.data && !s.system.data.gpus.some((g) => `gpu:${g.ordinal}` === s.device.get()) ? [{ value: s.device.get(), label: `${s.device.get()} · not found` }] : []),
                { value: 'cpu', label: `CPU${s.system.data ? ` · ${s.system.data.cpu.threads} threads` : ''}` },
              ]} />
            {s.deviceMsg.get() && s.deviceErr.get() ? (
              <div class="dev-err">
                <div class="dev-line"><p id="device-error" role="alert">{s.deviceMsg.get()}</p><Button size="sm" onclick={useAuto}>Use Auto</Button></div>
                {s.deviceErr.get()!.detail ? <details class="dev-detail"><summary><ChevronRight size={12} aria-hidden="true" />Technical details</summary><p>{s.deviceErr.get()!.detail}</p></details> : null}
              </div>
            ) : <p class="dev-hint" id="device-hint">Auto prefers the GPU over the CPU.</p>}
          </div>
        )}

        {s.caps.get() || s.onCloud.get() ? (
          <div class="field sw-field amp" class:off={!!s.ampBlock.get()}>
            <Switch id="amp" label="Mixed precision" checked={s.ampOn.get()} onchange={(v) => (s.amp.set(v), s.ampRefused.set(null))} disabled={!!s.ampBlock.get()} describedby={s.ampErr.get() && s.ampOn.get() ? 'amp-error' : s.ampBlock.get() ? 'amp-why' : 'amp-hint'} />
            {s.ampErr.get() && s.ampOn.get() ? (
              <><AlertLine id="amp-error" text="Mixed precision is unavailable: the server cannot use it now. Turn it off to train in full precision." /><div class="sw-why"><DriverReport report={s.ampErr.get()!.message} /></div></>
            ) : s.ampErr.get() && !s.ampBlock.get() ? <p class="sw-hint" id="amp-hint">The server refused mixed precision; this run trains in full precision.</p>
              : s.ampBlock.get() ? <div class="sw-why"><Remedy compact id="amp-why" cause={s.ampBlock.get()!.why} shell={s.ampBlock.get()!.shell} command={s.ampBlock.get()!.command} report={s.ampErr.get()?.message ?? s.ampBlock.get()!.raw} /></div>
                : <p class="sw-hint" id="amp-hint">{ampHint.get()}</p>}
          </div>
        ) : null}
      </div>

      <details class="advanced" open={s.advancedOpen.get()} ontoggle={(e) => s.advancedOpen.set((e.currentTarget as HTMLDetailsElement).open)}>
        <summary><ChevronRight size={14} /> Advanced <span class="faint">optimizer, learning rate, seed, head</span></summary>
        <div class="fields">
          <Field label="Optimizer" for="opt"><Select id="opt" bind:value={s.optimizer} options={OPTIMIZERS.map((value) => ({ value, label: optimizerLabel(value) }))} /></Field>
          <Field label="Initial learning rate" for="lr0" error={err().lr0} hint={lrHint.get()}><Input id="lr0" type="number" step="0.001" min="0" bind:value={s.lr0} invalid={!!err().lr0} /></Field>
          <Field label="Seed" for="seed" hint="Same seed, same run." error={err().seed}><Input id="seed" inputmode="numeric" bind:value={s.seed} onkeydown={seedArrows(s.seed)} invalid={!!err().seed} /></Field>
          <div class="field sw-field">
            <Switch id="head" label="End-to-end (no NMS)" checked={s.e2e.get()} onchange={(v) => s.e2e.set(v)} describedby="head-hint" />
            <p class="sw-hint" id="head-hint">No NMS step at inference; about 0.015 lower mAP50-95 than NMS on the same model.</p>
          </div>
        </div>
      </details>
    </Panel>
  );
}

// ---------- section 4: augmentation controls & seeded preview ----------

type AugKey = 'mosaic' | 'mixup' | 'hsv' | 'fliplr' | 'scale' | 'translate';
type ScalarAugKey = Exclude<AugKey, 'hsv'>;
const trim = (v: number) => String(+v.toFixed(3)), pctFmt = (v: number) => `±${v.toFixed(2)}`;
const SLIDERS: readonly { k: ScalarAugKey; label: string; max: number; step: number; hint: string; format?: (v: number) => string }[] = [
  { k: 'mosaic', label: 'Mosaic', max: 1, step: 0.05, hint: 'Stitch 4 images into one: more objects per sample.' },
  { k: 'mixup', label: 'Mixup', max: 1, step: 0.05, hint: 'Blend two images and keep both sets of boxes.' },
  { k: 'fliplr', label: 'Horizontal flip', max: 1, step: 0.05, hint: 'Chance to mirror left-right.' },
  { k: 'scale', label: 'Scale', max: 0.9, step: 0.05, format: pctFmt, hint: 'Random zoom in and out.' },
  { k: 'translate', label: 'Translate', max: 0.5, step: 0.01, format: pctFmt, hint: 'Random shift, as a fraction of the size.' },
];

function AugPreview(p: { datasetId: string; images: Img[]; classes: string[]; augment: Augment; focus: AugKey | null; seed: number }) {
  const draws = computed(() => {
    const images = p.images;
    if (!images.length) return [];
    const a = p.augment, focus = p.focus, on = (k: AugKey) => focus === null || focus === k;
    return [0, 1, 2, 3].map((i) => {
      const r = rng(p.seed * 7919 + i * 104729), pickImg = () => images[Math.floor(r() * images.length)] as Img, base = images[i % images.length] as Img;
      const mosaic = on('mosaic') && (focus === 'mosaic' ? a.mosaic > 0 : r() < a.mosaic);
      const factor = (k: AugKey, vals: readonly number[], mul: number) => (on(k) ? (focus === k ? vals[i]! : r() * 2 - 1) * mul : 0);
      return {
        mosaic, tiles: mosaic ? [base, pickImg(), pickImg(), pickImg()] : [base],
        flip: on('fliplr') && (focus === 'fliplr' ? a.fliplr > 0 && i % 2 === 1 : r() < a.fliplr),
        scale: 1 + factor('scale', [-1, -0.5, 0.5, 1], a.scale * 0.6), tx: factor('translate', [-1, 1, -1, 1], a.translate),
        ty: factor('translate', [-1, -1, 1, 1], a.translate), hue: factor('hsv', [-1, -0.5, 0.5, 1], a.hsv[0] * 360),
        sat: 1 + factor('hsv', [1, -0.6, 0.6, -1], a.hsv[1]), val: 1 + factor('hsv', [0.6, -0.6, -1, 1], a.hsv[2] * 0.7),
        mix: on('mixup') && (focus === 'mixup' ? a.mixup > 0 : r() < a.mixup) ? pickImg() : null,
      };
    });
  });
  const tile = (img: () => Img) => <DatasetImage datasetId={p.datasetId} imageId={img().id} width={img().width} height={img().height} thumb={320} boxes={img().boxes} classes={p.classes} compact fit="cover" />;

  return (
    <div class="grid" aria-label="Augmentation preview: four random training samples" role="img">
      <Index each={draws.get()} fallback={<Index each={[0, 1, 2, 3]}>{() => <div class="frame empty"><div class="view"></div><span class="tag">{'\u00a0'}</span></div>}</Index>}>
        {(d) => {
          const parts = () => [d().mosaic && 'mosaic', d().flip && 'flip', Math.abs(d().scale - 1) > 0.02 && `×${d().scale.toFixed(2)}`, d().mix && 'mixup'].filter(Boolean) as string[];
          return (
            <div class="frame">
              <div class="view">
                <div class="canvas" style:transform={`translate(${d().tx * 100}%, ${d().ty * 100}%) scale(${d().scale}) scaleX(${d().flip ? -1 : 1})`} style:filter={`hue-rotate(${d().hue}deg) saturate(${d().sat}) brightness(${d().val})`}>
                  {d().mosaic ? <div class="mosaic"><Index each={d().tiles}>{(t) => <div class="cell">{tile(t)}</div>}</Index></div> : tile(() => d().tiles[0] as Img)}
                  {d().mix ? <div class="mix" style:opacity={0.5}>{tile(() => d().mix as Img)}</div> : null}
                </div>
              </div>
              <span class="tag" aria-hidden="true"><Index each={parts()} fallback="original">{(part, i) => <>{i > 0 ? <span class="sep">·</span> : null}{part()}</>}</Index></span>
            </div>
          );
        }}
      </Index>
    </div>
  );
}

/** New run, section 4: augmentation controls folded behind a summary line beside a seeded 4-sample preview. */
export function AugmentSection(props: { s: RunNewState }) {
  const s = props.s, focus = signal<AugKey | null>(null), shuffle = signal(1), augShown = computed(() => s.augOpen.get() || s.errors.get().close !== null);
  const at = <K extends ScalarAugKey | 'close_mosaic'>(k: K) => ({ get: () => s.augment.get()[k], set: (v: Augment[K]) => { s.augment.get()[k] = v; } });
  const saturation = { get: () => s.augment.get().hsv[1], set: (v: number) => { s.augment.get().hsv[1] = v; } };
  const augLine = computed(() => {
    const a = s.augment.get(), d = DEFAULT_AUGMENT;
    return [
      { k: 'mosaic', v: trim(a.mosaic), changed: a.mosaic !== d.mosaic }, { k: 'mixup', v: trim(a.mixup), changed: a.mixup !== d.mixup },
      { k: 'flip', v: trim(a.fliplr), changed: a.fliplr !== d.fliplr }, { k: 'scale', v: `±${trim(a.scale)}`, changed: a.scale !== d.scale },
      { k: 'translate', v: `±${trim(a.translate)}`, changed: a.translate !== d.translate }, { k: 'colour', v: trim(a.hsv[1]), changed: a.hsv[1] !== d.hsv[1] },
      { k: 'close mosaic', v: String(a.close_mosaic), changed: a.close_mosaic !== d.close_mosaic },
    ];
  });
  const augChanged = computed(() => augLine.get().filter((it) => it.changed));
  const Ctl = (p: { k: AugKey; children: JSX.Element }) => (
    <div class="aug-row" class:focused={focus.get() === p.k} onpointerenter={() => focus.set(p.k)} onpointerleave={() => focus.set(null)} onfocusin={() => focus.set(p.k)} onfocusout={() => focus.set(null)}>{p.children}</div>
  );

  return (
    <Panel title="4 · Augmentation" id="sec-aug" actions={() => (
      <span class="aug-actions" class:shut={!augShown.get()}>
        <Button size="sm" variant="ghost" icon={Shuffle} onclick={() => shuffle.set((n) => n + 1)}>New samples</Button>
        <Button size="sm" variant="ghost" icon={RotateCcw} onclick={() => (s.augment.set(deep(structuredClone(DEFAULT_AUGMENT))), s.closeEdited.set(false))}>Defaults</Button>
      </span>
    )}>
      <button type="button" class="aug-toggle" aria-expanded={augShown.get()} aria-controls="aug-body" onclick={() => s.augOpen.set(!augShown.get())}>
        <ChevronRight size={14} aria-hidden="true" />
        <span class="aug-line num wide-only">
          <For each={augLine.get()} key={(it) => it.k}>{(it, i) => <>{i() > 0 ? <span class="sep" aria-hidden="true">·</span> : null}<span class:changed={it().changed}>{it().k} {it().v}</span></>}</For>
        </span>
        <span class="aug-line num phone-only">
          {augChanged.get().length ? (
            <><span>{augChanged.get().length} changed</span><For each={augChanged.get()} key={(it) => it.k}>{(it) => <><span class="sep" aria-hidden="true">·</span><span class="changed">{it().k} {it().v}</span></>}</For></>
          ) : <span>All {augLine.get().length} settings at their defaults</span>}
        </span>
        <span class="aug-verb">{augShown.get() ? 'Hide' : 'Edit'}</span>
      </button>
      <div class="aug" id="aug-body" class:shut={!augShown.get()}>
        <div class="aug-controls">
          {SLIDERS.map((sl) => <Ctl k={sl.k}><Slider label={sl.label} bind:value={at(sl.k)} min={0} max={sl.max} step={sl.step} format={sl.format} hint={sl.hint} /></Ctl>)}
          <Ctl k="hsv"><Slider label="Colour jitter (saturation)" bind:value={saturation} min={0} max={1} step={0.05} hint={`Hue ±${s.augment.get().hsv[0]}, value ±${s.augment.get().hsv[2]}: robustness to lighting.`} /></Ctl>
          <div class="aug-row">
            <Field label="Close mosaic" for="close" error={s.errors.get().close} hint={s.closeEff.get() !== null && s.closeEff.get()! < s.augment.get().close_mosaic && s.augment.get().mosaic > 0 ? `At most half the run: mosaic closes for the last ${num(s.closeEff.get()!)} ${s.closeEff.get() === 1 ? 'epoch' : 'epochs'}.` : 'Train the last N epochs without mosaic to settle the boxes.'}>
              <Input id="close" type="number" min="0" step="1" max={s.epochs.get()} bind:value={at('close_mosaic')} oninput={() => s.closeEdited.set(true)} suffix="epochs" invalid={!!s.errors.get().close} />
            </Field>
          </div>
        </div>
        <div class="aug-preview">
          <p class="overline">{focus.get() ? `Preview · ${focus.get() === 'fliplr' ? 'flip' : focus.get()} only` : 'Preview · all augmentations'}</p>
          {s.dataset.get() ? <AugPreview datasetId={s.dataset.get()!.id} images={s.sampleImages.data ?? []} classes={s.dataset.get()!.classes} augment={s.augment.get()} focus={focus.get()} seed={shuffle.get()} /> : null}
          <p class="aug-hint">Hover or focus a setting to see it alone. Boxes move with the pixels, as in training.</p>
        </div>
      </div>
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
  .aug { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: var(--space-5); }
  .aug-controls { display: grid; gap: 2px; }
  .aug-row { padding: var(--space-2) var(--space-3); margin: 0 calc(-1 * var(--space-3)); border-radius: var(--radius-md); transition: background-color var(--dur-fast) var(--ease-standard); }
  .aug-row.focused { background: var(--bg-hover); }
  .aug-preview { display: grid; gap: var(--space-2); align-content: start; align-self: start; position: sticky; top: calc(var(--size-topbar) + var(--space-4)); }
  .aug-hint { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .aug-hint, .aug-controls :global(.hint), .aug-controls :global(.msg) { max-width: 360px; text-wrap: pretty; }
  .aug-toggle { display: flex; align-items: center; gap: var(--space-2); min-height: var(--control-lg); margin-top: calc(-1 * var(--space-1)); padding: 0 var(--space-2); margin-inline: calc(-1 * var(--space-2)); width: calc(100% + 2 * var(--space-2)); border-radius: var(--radius-md); color: var(--text-secondary); font-size: var(--type-sm-size); text-align: left; }
  .aug-toggle:hover { background: var(--bg-hover); color: var(--text-primary); }
  .aug-toggle > :global(svg) { flex-shrink: 0; transition: transform var(--dur-fast) var(--ease-standard); }
  .aug-toggle[aria-expanded='true'] { margin-bottom: var(--space-3); }
  .aug-toggle[aria-expanded='true'] > :global(svg) { transform: rotate(90deg); }
  .aug-line { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .aug-line .sep { margin-inline: var(--space-1-5); color: var(--text-tertiary); }
  .aug-line.phone-only, .aug.shut, .aug-actions.shut { display: none; }
  .aug-line .changed { color: var(--text-primary); font-weight: var(--weight-medium); }
  .aug-verb { flex-shrink: 0; color: var(--text-tertiary); }
  .aug-actions { display: contents; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: var(--space-2); }
  .frame { display: flex; flex-direction: column; overflow: hidden; border-radius: var(--radius-md); border: 1px solid var(--line-subtle); background: var(--bg-raised); }
  .view { position: relative; aspect-ratio: 1; overflow: hidden; background: repeating-linear-gradient(45deg, var(--bg-inset) 0 6px, transparent 6px 12px), var(--bg-raised); }
  .canvas, .mosaic, .mix { position: absolute; inset: 0; }
  .canvas { transition: transform var(--dur-chart) var(--ease-standard), filter var(--dur-chart) var(--ease-standard); }
  .mosaic { display: grid; grid-template-columns: 1fr 1fr; grid-template-rows: 1fr 1fr; }
  .cell { position: relative; overflow: hidden; }
  .tag { flex: 1; padding: var(--space-1) var(--space-2); border-top: 1px solid var(--line-subtle); color: var(--text-secondary); font-size: var(--type-sm-size); line-height: var(--type-sm-line); font-variant-numeric: tabular-nums; }
  .tag .sep { margin: 0 var(--space-1); color: var(--text-tertiary); }
  @media (pointer: coarse) { .dev-detail summary, .sw-field :global(.switch) { min-height: 44px; } .advanced summary { height: 44px; } }
  @media (max-width: 1279px) { .aug { grid-template-columns: minmax(0, 5fr) minmax(0, 6fr); gap: var(--space-4); } }
  @media (max-width: 767px) {
    .fields { grid-template-columns: minmax(0, 1fr); }
    .fields > .sw-field { grid-row: auto; grid-template-rows: none; }
    .aug-line.wide-only { display: none; }
    .aug-line.phone-only { display: block; padding-block: var(--space-2); white-space: normal; }
    .aug-line.phone-only > span { white-space: nowrap; }
    .aug { grid-template-columns: minmax(0, 1fr); }
    .aug-preview { position: static; order: -1; }
  }
`;
