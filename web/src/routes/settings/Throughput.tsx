// Settings › Throughput: measured training/inference speed table (phone list below 768 px) and on-demand probe.
import Gauge from '$icons/gauge';
import { computed, css, defaults, effect, For, MediaQuery, onCleanup, signal } from 'fw';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import type { InferThroughput, TrainThroughput } from '$lib/api/types';
import { media } from '$lib/design/tokens';
import { deviceName, num } from '$lib/format';
import { referenceSource } from '$lib/reference';
import { latencyMs, latencyRange, measuredHere, measuredRows, updatedWords } from '$lib/throughput';
import Button from '$lib/ui/Button';
import Ident from '$lib/ui/Ident';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import { toast } from '$lib/ui/toast';
import { isHubConnecting, watchHubReset } from '../routeUi';

type Row = TrainThroughput | InferThroughput;
type View = 'training' | 'inference';
const setting = (r: Row) => [`${r.imgsz} px`, ...('amp' in r ? [`batch ${r.batch}`, r.amp ? 'amp' : 'f32'] : [r.precision, ...(r.tensor_cores ? ['tensor cores'] : [])]), ...(r.device === 'cpu' ? ['CPU'] : [])].join(' · ');
const precision = (r: Row) => ('amp' in r ? (r.amp ? 'amp' : 'f32') : `${r.precision}${r.tensor_cores ? ' · tensor cores' : ''}`);
const deviceLabel = (d: string) => (d === 'cpu' ? 'CPU' : d.replace(/^gpu:(\d+)$/, 'GPU $1'));
const rowKey = (r: Row) => `${r.device}/${r.measured_on}/${r.arch}/${r.imgsz}/${'amp' in r ? `${r.batch}/${r.amp}` : `${r.precision}/${r.tensor_cores}`}`;
const samples = (r: Row) => `${num(r.samples)} ${r.samples === 1 ? 'sample' : 'samples'}${'probes' in r && r.probes > 0 ? (r.probes === r.samples ? (r.samples === 1 ? ' (a probe)' : ' (probes)') : `, ${num(r.probes)} from probes`) : ''}`;
const range = (r: Row) => ('amp' in r ? (r.mosaic && r.mosaic.samples > 1 ? `${num(r.mosaic.low)}–${num(r.mosaic.high)}` : null) : r.samples > 1 ? latencyRange(r.latency_ms_low, r.latency_ms_high) : null);
const figure = (r: Row) => ('amp' in r ? num(r.imgs_per_s) : latencyMs(r.latency_ms));

/** Settings › Throughput panel. */
export default function Throughput(props: { benchmark?: boolean }) {
  const p = defaults(props, { benchmark: false });
  const table = new Resource((s) => hub.api.throughput(s)), rows = computed(() => (table.data ? measuredRows(table.data) : null));
  const empty = computed(() => !!rows.get() && !rows.get()!.training.length && !rows.get()!.inference.length);
  const readFailed = computed(() => table.error !== undefined || table.stale !== undefined);
  const reading = computed(() => table.loading || table.refreshing), showReload = signal(false);
  // A retry without cached rows clears Resource.error while loading. Keep the focused control mounted.
  effect(() => {
    if (readFailed.get()) showReload.set(true);
    else if (!reading.get() && showReload.peek()) {
      if (document.activeElement?.closest('#throughput .tp-reload')) {
        const heading = document.getElementById('throughput-title');
        if (heading) { heading.tabIndex = -1; heading.focus({ preventScroll: true }); }
      }
      showReload.set(false);
    }
  });
  const now = signal(Date.now()), phone = new MediaQuery(media.phone, false);
  effect(() => { const t = setInterval(() => now.set(Date.now()), 30_000); return () => clearInterval(t); });

  const elsewhere = (r: Row) => (table.data && !measuredHere(table.data, r) ? deviceName(r.measured_on) : null);
  const measuring = signal(false), elapsed = signal(0), failure = signal<{ message: string; hint?: string | null } | null>(null);
  let alive = true, measureSeq = 0, started = 0;
  onCleanup(() => { alive = false; measureSeq++; });
  watchHubReset(() => { measureSeq++; measuring.set(false); failure.set(null); showReload.set(false); });
  effect(() => { if (!measuring.get()) return; const t = setInterval(() => elapsed.set(Math.floor((Date.now() - started) / 1000)), 250); return () => clearInterval(t); });

  async function measure() {
    if (measuring.peek() || isHubConnecting()) return;
    const seq = ++measureSeq, epoch = hub.epoch, stale = () => !alive || seq !== measureSeq || isHubConnecting() || hub.epoch !== epoch;
    measuring.set(true); failure.set(null); started = Date.now(); elapsed.set(0);
    try {
      const r = await hub.api.benchmark({});
      if (stale()) return;
      await table.refresh();
      if (stale()) return;
      const result = `${r.training.arch} at ${r.training.imgsz} px: ${num(r.train_imgs_per_s)} img/s training, ${latencyMs(r.latency_ms)} a prediction.`;
      // Recovery can supersede this refresh and settle its promise before the replacement read finishes.
      if (table.committedSeq === table.requestSeq) toast.success('Measured', result);
      else if (!reading.get() && readFailed.get()) toast.info('Probe complete. Refresh failed.', result);
      else toast.info('Probe complete', result);
    } catch (e) {
      if (!stale()) failure.set(e instanceof ApiError ? { message: e.message, hint: e.hint } : { message: e instanceof Error ? e.message : String(e) });
    } finally { if (alive && seq === measureSeq) measuring.set(false); }
  }

  const view = signal<View>('training');
  let picked = false;
  effect(() => { const r = rows.get(); if (!picked && r && !r.training.length && r.inference.length) view.set('inference'); });
  const list = computed<Row[]>(() => (view.get() === 'training' ? (rows.get()?.training ?? []) : (rows.get()?.inference ?? [])));
  const source = (r: Row) => { const other = elsewhere(r); return other ? `Measured on ${other} · ${samples(r)} · not used here` : `Measured · ${samples(r)}`; };
  const measureButton = () => <>{p.benchmark ? <Button size="sm" icon={Gauge} loading={measuring.get()} disabled={isHubConnecting()} onclick={measure}>{measuring.get() ? 'Measuring' : 'Measure now'}</Button> : null}</>;
  const ariaLabel = () => (view.get() === 'training' ? 'Training' : 'Predictions, end to end');

  return (
    <Panel title="Throughput" id="throughput" divided pad="none" actions={
      <>
        {rows.get() && !empty.get() ? <Segmented size="sm" label="Measurements shown" bind:value={view} onchange={() => (picked = true)} options={[{ value: 'training', label: 'Training', meta: String(rows.get()!.training.length) }, { value: 'inference', label: 'Inference', meta: String(rows.get()!.inference.length) }]} /> : null}
        {phone.current ? null : measureButton()}
      </>
    }>
      <div class="tp">
        <p class="tp-note">
          Speed measured on {table.data ? <>this server ({deviceName(table.data.device_name)})</> : 'this server'} by its runs, predictions{p.benchmark ? ' and probes' : ''}; predictions are timed end to end. Estimates use it; where nothing is measured, they come from {referenceSource(false)}, scaled to each setting.
        </p>
        {phone.current && p.benchmark ? <div class="tp-measure">{measureButton()}</div> : null}
        {measuring.get() ? <p class="tp-status" role="status">Training, then predicting on {table.data ? deviceName(table.data.device_name) : 'this server'}: <span class="tp-clock num">{elapsed.get()} s <span class="faint">of up to 10 s</span></span></p>
          : failure.get() ? <p class="tp-status err" role="alert">{failure.get()!.message}{failure.get()!.hint ? <> <span class="faint">{failure.get()!.hint}</span></> : null}</p> : null}
        {showReload.get() ? (
          <div class="tp-status tp-reload" role="status">
            <span>{reading.get() ? 'Reloading measurements…' : table.data && !empty.get() ? 'Could not refresh measurements. Showing previous results.' : 'Could not read the measurements.'}</span>
            <Button size="sm" aria-busy={reading.get() || undefined} aria-disabled={reading.get() || undefined}
              disabled={measuring.get() || isHubConnecting()} onclick={() => { if (!reading.get()) void table.refresh(); }}>Reload measurements</Button>
          </div>
        ) : null}
      </div>
      {readFailed.get() && !list.get().length ? null
        : empty.get() ? <p class="tp-empty">Nothing measured here yet: runs and predictions add their speed as they go{p.benchmark ? ', or measure now' : ''}.</p>
          : rows.get() && !list.get().length ? <p class="tp-empty">{view.get() === 'training' ? 'No training measured here yet.' : 'No predictions measured here yet.'}</p>
            : rows.get() ? (
              phone.current ? (
                <ul class="tp-list" aria-label={ariaLabel()}>
                  <For each={list.get()} key={rowKey}>
                    {(r) => (
                      <li class="tp-row">
                        <div class="tp-what">
                          <p><Ident value={r().arch} /> <span class="tp-set num">{setting(r())}</span></p>{' '}
                          <p class="tp-meta num">{`${samples(r())} · ${updatedWords(r(), now.get())}`}{elsewhere(r()) ? <> · measured on another GPU ({elsewhere(r())}), so not used for this one</> : null}</p>
                        </div>{' '}
                        <div class="tp-val num"><p>{'amp' in r() ? `${figure(r())} img/s` : figure(r())}</p>{' '}{range(r()) ? <p class="tp-meta">{range(r())}</p> : null}</div>
                      </li>
                    )}
                  </For>
                </ul>
              ) : (
                <div class="tp-scroll">
                  <table class="table" aria-label={ariaLabel()}>
                    <thead><tr><th scope="col">Device</th><th scope="col">Architecture</th><th scope="col" class="r">Image size</th><th scope="col" class="r">Batch</th><th scope="col">Precision</th><th scope="col" class="r">{view.get() === 'training' ? 'img/s' : 'Latency'}</th><th scope="col" class="r">Range</th><th scope="col">Source</th><th scope="col" class="r">Updated</th></tr></thead>
                    <tbody>
                      <For each={list.get()} key={rowKey}>
                        {(r) => (
                          <tr class="tp-row" class:other={!!elsewhere(r())}>
                            <td class="muted tp-dev">{deviceLabel(r().device)}</td><td class="lead"><Ident value={r().arch} /></td>
                            <td class="r num muted">{r().imgsz} px</td><td class="r num muted">{r().batch}</td><td class="muted">{precision(r())}</td>
                            <td class="r num tp-fig">{figure(r())}</td><td class="r num muted">{range(r()) ?? '—'}</td>
                            <td class="muted tp-src" title={elsewhere(r()) ? `Measured on another GPU (${elsewhere(r())}), so not used for this one` : undefined}>{source(r())}</td>
                            <td class="r num muted">{updatedWords(r(), now.get())}</td>
                          </tr>
                        )}
                      </For>
                    </tbody>
                  </table>
                </div>
              )
            ) : null}
    </Panel>
  );
}

css`
  .tp { display: grid; gap: var(--space-3); padding: var(--space-3) var(--space-4); }
  .tp-note, .tp-meta, .tp-status, .tp-empty { font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .tp-note, .tp-meta, .tp-empty, .tp-status .faint, .tp-row.other td { color: var(--text-tertiary); }
  .tp-status, .tp-set { color: var(--text-secondary); }
  .tp-status.err { color: var(--danger-text); }
  .tp-reload { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); color: var(--warning-text); }
  .tp-clock, .tp-val, .tp-scroll .table td, .tp-scroll .table th { white-space: nowrap; }
  .tp-empty { padding: 0 var(--space-4) var(--space-4); }
  .tp-scroll { overflow-x: auto; }
  .tp-scroll .table { min-width: 640px; }
  .tp-scroll .tp-dev { font-weight: var(--weight-regular); }
  @media (max-width: 1023px) { .tp-scroll .table :is(th, td):not(:first-child):not(:last-child) { padding: 0 var(--space-2); } }
  .tp-scroll .table td.tp-src { min-width: 120px; padding-top: var(--space-1); padding-bottom: var(--space-1); white-space: normal; }
  .tp-fig { color: var(--text-primary); font-weight: var(--weight-medium); }
  .tp-list { padding: 0 var(--space-4) var(--space-2); }
  .tp-list .tp-row { display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: center; gap: var(--space-4); padding: var(--space-2) 0; border-top: 1px solid var(--line-subtle); }
  .tp-what { min-width: 0; }
  .tp-val { text-align: right; }
  .tp-measure :global(.btn) { width: 100%; }
`;
