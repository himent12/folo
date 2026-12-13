// World Datasets tab: dataset table, Generate dataset dialog, delete action, and inline Episode Inspector & Frame Scrubber.
import ChevronLeft from '$icons/chevron-left';
import ChevronRight from '$icons/chevron-right';
import Database from '$icons/database';
import Eye from '$icons/eye';
import Plus from '$icons/plus';
import Trash2 from '$icons/trash-2';
import { bindable, computed, createUniqueId, css, effect, For, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import type { WorldDataset, WorldEnvInfo, WorldEpisodeDetail, WorldEpisodeSummary } from '$lib/api/types';
import { ago, date, num } from '$lib/format';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import Dialog from '$lib/ui/Dialog';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field';
import Ident from '$lib/ui/Ident';
import Input from '$lib/ui/Input';
import Panel from '$lib/ui/Panel';
import Select from '$lib/ui/Select';
import Slider from '$lib/ui/Slider';
import TableState from '$lib/ui/TableState';
import { toast } from '$lib/ui/toast';
import { onInput } from '../routeUi';
import { autoSelectFirst, errMsg, formatAction, formatActionSpace, parseWholeInt, rowSelectKey } from './worldCanvas';

interface DatasetsTabProps {
  createOpen?: boolean; datasets: WorldDataset[]; envs: WorldEnvInfo[];
  loading: boolean; error: unknown; onRefresh: () => void;
}

const PAGE_SIZE = 40, MAX_SYNTHETIC_WORLD_BYTES = 128 * 1024 * 1024;

export default function DatasetsTab(props: DatasetsTabProps) {
  const selectedId = signal<string | null>(null), episodes = signal<WorldEpisodeSummary[]>([]), epLoadedDatasetId = signal<string | null>(null);
  const epOffset = signal(0), epTotal = signal(0), epId = signal(''), epDetail = signal<WorldEpisodeDetail | null>(null);
  const frameIdx = signal(0), frameUrl = signal<string | null>(null), epLoading = signal(false), epError = signal<{ stage: 'page' | 'detail'; cause: unknown } | null>(null);
  const pageRetry = signal(0), detailRetry = signal(0), frameRetry = signal(0), frameFailed = signal(false);
  const scrubberId = createUniqueId();
  function retryFrame() {
    document.getElementById(scrubberId)?.focus({ preventScroll: true });
    frameRetry.set((n) => n + 1);
  }
  const synthOpen = bindable(props, 'createOpen', false), synthName = signal('arena-synth'), synthEnv = signal('arena');
  const synthEpisodes = signal('64'), synthSteps = signal('64'), synthRes = signal('64'), synthSeed = signal('0');
  const synthBusy = signal(false), synthErr = signal<string | null>(null);

  const budget = computed(() => {
    const eps = parseWholeInt(synthEpisodes.get()), steps = parseWholeInt(synthSteps.get()), side = parseWholeInt(synthRes.get());
    if (!eps || !steps || !side || eps < 0 || steps < 0 || side < 0) return null;
    return { bytes: eps * (steps + 1) * side * side * 3, frames: eps * (steps + 1) };
  });

  let prevDsId: string | null = null, pageSeq = 0, detailSeq = 0, frameSeq = 0;
  const selectedDataset = computed(() => props.datasets.find((d) => d.id === selectedId.get()) ?? null);
  autoSelectFirst(() => props.datasets, selectedId);

  const clearEpSelection = () => { epLoadedDatasetId.set(null); epId.set(''); epDetail.set(null); frameIdx.set(0); frameUrl.set(null); };

  effect(() => {
    const id = selectedId.get();
    void pageRetry.get();
    let offset = epOffset.get();
    if (id !== prevDsId) {
      prevDsId = id;
      if (offset !== 0) { untrack(() => epOffset.set(0)); offset = 0; }
      untrack(() => { episodes.set([]); epTotal.set(0); epError.set(null); clearEpSelection(); });
    }
    if (!id) { pageSeq++; epLoading.set(false); return; }
    const seq = ++pageSeq, api = hub.api;
    let cancelled = false;
    untrack(() => { episodes.set([]); epLoading.set(true); epError.set(null); clearEpSelection(); });
    void api.worldDatasetEpisodes(id, { offset, limit: PAGE_SIZE }).then(
      (page) => {
        if (cancelled || seq !== pageSeq) return;
        // A regenerated dataset may be shorter than the page previously selected.
        if (offset && !page.episodes.length) { epOffset.set(0); return; }
        episodes.set(page.episodes); epTotal.set(page.total); epLoadedDatasetId.set(id);
        epId.set(page.episodes[0]?.id ?? ''); frameIdx.set(0); epLoading.set(false);
      },
      (e) => { if (!cancelled && seq === pageSeq) { epError.set({ stage: 'page', cause: e }); epLoading.set(false); } },
    );
    return () => { cancelled = true; };
  });

  effect(() => {
    void detailRetry.get();
    const dsId = selectedId.get(), id = epId.get();
    if (!dsId || !id || epLoadedDatasetId.get() !== dsId || !episodes.get().some((e) => e.id === id)) {
      detailSeq++; epDetail.set(null); frameUrl.set(null); return;
    }
    const seq = ++detailSeq, api = hub.api;
    let cancelled = false;
    untrack(() => { epError.set(null); epDetail.set(null); frameUrl.set(null); });
    void api.worldEpisode(dsId, id).then(
      (detail) => { if (!cancelled && seq === detailSeq) { epError.set(null); epDetail.set(detail); frameIdx.set(0); } },
      (e) => { if (!cancelled && seq === detailSeq) epError.set({ stage: 'detail', cause: e }); },
    );
    return () => { cancelled = true; };
  });

  effect(() => {
    void frameRetry.get();
    const detail = epDetail.get(), raw = detail?.frame_urls[frameIdx.get()];
    frameFailed.set(!!detail && !raw);
    if (!raw) { frameSeq++; frameUrl.set(null); return; }
    frameUrl.set(null);
    const seq = ++frameSeq, api = hub.api;
    let cancelled = false;
    void api.worldFrameUrl(raw).then(
      (u) => { if (!cancelled && seq === frameSeq) { frameUrl.set(u); frameFailed.set(!u); } },
      () => { if (!cancelled && seq === frameSeq) frameFailed.set(true); },
    );
    return () => { cancelled = true; };
  });

  const envOptions = computed(() =>
    (props.envs.length ? props.envs : [{ id: 'arena', name: 'Arena' }, { id: 'breakout', name: 'Breakout' }, { id: 'drive', name: 'Drive' }]).map((e) => ({ value: e.id, label: e.name })));
  const episodeOptions = computed(() => episodes.get().map((e) => ({ value: e.id, label: `${e.id} · ${e.split} · ${e.frames} frames` })));
  // Frame zero is the reset observation. Transition i produces frame i + 1.
  const currentAction = computed(() => {
    const i = frameIdx.get() - 1, action = epDetail.get()?.actions[i];
    if (i < 0) return 'Initial frame';
    return action === undefined ? '—' : formatAction(selectedDataset.get()?.action_space, action).replaceAll('_', ' ');
  });
  const currentReward = computed(() => epDetail.get()?.rewards?.[frameIdx.get() - 1] ?? null);
  const episodeReturn = computed(() => {
    const ep = epDetail.get(), rewards = ep?.rewards;
    const total = ep && rewards && rewards.length === ep.frames - 1 ? rewards.reduce((n, r) => n + r, 0)
      : episodes.get().find((item) => item.id === ep?.id)?.total_reward;
    return total != null && Number.isFinite(total) ? `Return ${total >= 0 ? '+' : ''}${num(total, 2)}` : null;
  });
  const currentDone = computed(() => epDetail.get()?.dones?.[frameIdx.get() - 1] ?? null);

  async function submitSynthetic(e: SubmitEvent) {
    e.preventDefault();
    const name = synthName.peek().trim();
    const eps = parseWholeInt(synthEpisodes.peek()), steps = parseWholeInt(synthSteps.peek());
    const resolution = parseWholeInt(synthRes.peek()), seedVal = parseWholeInt(synthSeed.peek());
    const err = !name ? 'Enter a dataset name.'
      : [...name].length > 64 ? 'Dataset name must be at most 64 characters.'
      : eps === null || eps < 1 || eps > 10_000 ? 'Episodes must be an integer between 1 and 10,000.'
      : steps === null || steps < 2 || steps > 4096 ? 'Steps per episode must be an integer between 2 and 4,096.'
      : resolution === null || resolution < 32 || resolution > 512 || resolution % 8 !== 0 ? 'Resolution must be a multiple of 8 between 32 and 512 px.'
      : seedVal === null || seedVal < 0 ? 'Seed must be a non-negative integer.'
      : !Number.isFinite(budget.peek()!.bytes) || budget.peek()!.bytes > MAX_SYNTHETIC_WORLD_BYTES ? 'Dataset exceeds the 128 MiB uncompressed frame budget. Reduce episodes, steps, or resolution.'
      : null;
    if (err) return void synthErr.set(err);
    synthBusy.set(true); synthErr.set(null);
    try {
      const created = await hub.api.createSyntheticWorldDataset({ name, env: synthEnv.peek(), episodes: eps!, steps: steps!, resolution: resolution!, seed: seedVal! });
      synthOpen.set(false); selectedId.set(created.id); props.onRefresh();
      toast.success(`Generated world dataset ${created.name}.`);
    } catch (e) { synthErr.set(errMsg(e)); } finally { synthBusy.set(false); }
  }

  // page-level: Delete runs from a table row, never while the Generate dialog is open.
  async function removeDataset(ds: WorldDataset) {
    try {
      await hub.api.deleteWorldDataset(ds.id);
      if (selectedId.peek() === ds.id) selectedId.set(null);
      props.onRefresh(); toast.info(`Deleted world dataset ${ds.name}.`);
    } catch (err) { toast.error(err, 'Could not delete dataset'); }
  }

  return (
    <div class="world-ds" data-world-tab="datasets">
      <Panel title="Episode datasets" pad="none" actions={() => (
        <Button variant="primary" size="sm" icon={Plus} onclick={() => { synthErr.set(null); synthOpen.set(true); }}>Generate dataset</Button>
      )}>
        <div class="catalog">
          <table class="table" aria-label="World datasets">
            {props.datasets.length > 0 ? (
              <thead>
                <tr>
                  <th>Name</th><th class="hide-sm" style:width="104px">Environment</th><th class="r hide-sm" style:width="96px">Resolution</th>
                  <th class="hide-md" style:width="136px">Train / val / test</th><th class="r" style:width="84px">Episodes</th>
                  <th class="r hide-md" style:width="104px">Frames</th><th class="hide-lg" style:width="144px">Action space</th>
                  <th class="r hide-lg" style:width="96px">Created</th><th class="r" style:width="88px">Actions</th>
                </tr>
              </thead>
            ) : null}
            <tbody>
              {props.error && !props.datasets.length ? (
                <TableState cols={9}><ErrorState error={props.error} title="Could not load world datasets" retry={props.onRefresh} /></TableState>
              ) : props.loading && !props.datasets.length ? (
                <TableState cols={9}><p role="status">Loading datasets…</p></TableState>
              ) : props.datasets.length === 0 ? (
                <TableState cols={9}>
                  <EmptyState icon={Database} title="No world datasets yet" description="Generate episodes in Arena, Breakout or Drive to train a world model."
                    actions={() => <Button icon={Plus} onclick={() => { synthErr.set(null); synthOpen.set(true); }}>Generate dataset</Button>} />
                </TableState>
              ) : (
                <For each={props.datasets} key={(d) => d.id}>
                  {(d) => (
                    <tr class="link" class:on={selectedId.get() === d().id} tabindex={0} aria-selected={selectedId.get() === d().id}
                      onclick={() => selectedId.set(d().id)} onkeydown={(e) => rowSelectKey(e, () => selectedId.set(d().id))}>
                      <td>
                        <span class="name">{d().name}</span>
                        <span class="sub compact-facts">{[d().env, `${d().resolution}×${d().resolution}`].filter(Boolean).join(' · ')}</span>
                      </td>
                      <td class="hide-sm">{d().env ? <Badge>{d().env}</Badge> : <span class="faint">—</span>}</td>
                      <td class="r num hide-sm">{`${d().resolution}×${d().resolution}`}</td>
                      <td class="hide-md num muted">{`${d().splits.train} / ${d().splits.val}${d().splits.test ? ` / ${d().splits.test}` : ''}`}</td>
                      <td class="r num">{num(d().episodes)}</td>
                      <td class="r num muted hide-md">{num(d().frames)}</td>
                      <td class="hide-lg muted">{formatActionSpace(d().action_space)}</td>
                      <td class="r faint hide-lg" title={date(d().created)}>{ago(d().created)}</td>
                      <td class="r" onclick={(e) => e.stopPropagation()}>
                        <div class="row-acts">
                          <Button size="sm" variant="ghost" icon={Eye} aria-label={`Inspect ${d().name}`} onclick={() => selectedId.set(d().id)} />
                          <Button size="sm" variant="ghost" icon={Trash2} aria-label={`Delete ${d().name}`} onclick={() => void removeDataset(d())} />
                        </div>
                      </td>
                    </tr>
                  )}
                </For>
              )}
            </tbody>
          </table>
        </div>
      </Panel>

      {selectedDataset.get() ? (
        <Panel title="Episode inspector">
          <div class="ep-controls">
            <div class="dataset-name">{selectedDataset.get()!.name}</div>
            {episodeOptions.get().length || epTotal.get() > PAGE_SIZE ? (
              <div class="ep-head-acts">
                {epTotal.get() > PAGE_SIZE ? (
                  <div class="ep-pager" role="group" aria-label="Episode pages">
                    <Button size="sm" variant="ghost" icon={ChevronLeft} aria-label="Previous episode page"
                      disabled={epOffset.get() <= 0 || epLoading.get()} onclick={() => epOffset.set((o) => Math.max(0, o - PAGE_SIZE))} />
                    <span class="ep-page-num num">{`${epOffset.get() + 1}–${Math.min(epTotal.get(), epOffset.get() + (episodes.get().length || PAGE_SIZE))} / ${num(epTotal.get())}`}</span>
                    <Button size="sm" variant="ghost" icon={ChevronRight} aria-label="Next episode page"
                      disabled={epOffset.get() + PAGE_SIZE >= epTotal.get() || epLoading.get()} onclick={() => epOffset.set((o) => o + PAGE_SIZE)} />
                  </div>
                ) : null}
                {episodeOptions.get().length ? (
                  <div class="ep-pick">
                    <Select id="world-ep-select" size="sm" label="Select episode" value={epId.get()} options={episodeOptions.get()} onchange={(v) => epId.set(v)} />
                  </div>
                ) : null}
              </div>
            ) : null}
          </div>
          {epError.get() ? (
            <ErrorState compact error={epError.get()?.cause} title={epError.get()?.stage === 'page' ? 'Could not load episode page' : 'Could not load episode'}
              retry={() => (epError.peek()?.stage === 'page' ? pageRetry : detailRetry).set((n) => n + 1)} />
          ) : epDetail.get() ? (
            <div class="inspector" data-episode-inspector>
              <div class="scrubber-stage">
                {frameFailed.get() ? (
                  <div class="ep-frame recovery" role="status">
                    <span>Frame unavailable</span>
                    <Button size="sm" onclick={retryFrame}>Retry frame</Button>
                  </div>
                ) : frameUrl.get() ? (
                  <img class="ep-frame" src={frameUrl.get()!} alt={`Episode ${epDetail.get()!.id} frame ${frameIdx.get()}`}
                    onerror={(event) => { if (event.currentTarget.isConnected && event.currentTarget.getAttribute('src') === frameUrl.peek()) frameFailed.set(true); }} />
                ) : <div class="ep-frame blank" aria-busy="true" />}
              </div>
              <div class="scrubber-meta">
                <div class="episode-name">
                  <Ident value={epDetail.get()!.id} kind="id" /><Badge>{epDetail.get()!.split}</Badge>
                  <span class="muted-note">{`${num(epDetail.get()!.frames)} frames`}</span>
                  {episodeReturn.get() ? <span class="muted-note num">{episodeReturn.get()}</span> : null}
                </div>
                <div class="scrub-nav">
                  <Button size="sm" icon={ChevronLeft} aria-label="Previous frame" disabled={frameIdx.get() <= 0} onclick={() => frameIdx.set((i) => Math.max(0, i - 1))} />
                  <div class="scrub-slider">
                    <Slider id={scrubberId} label="Frame" min={0} max={Math.max(0, epDetail.get()!.frames - 1)} step={1}
                      format={(v) => `${Math.round(v)} / ${Math.max(0, epDetail.get()!.frames - 1)}`} value={frameIdx.get()} oninput={(v) => frameIdx.set(Math.round(v))} />
                  </div>
                  <Button size="sm" icon={ChevronRight} aria-label="Next frame" disabled={frameIdx.get() >= epDetail.get()!.frames - 1}
                    onclick={() => frameIdx.set((i) => Math.min(epDetail.get()!.frames - 1, i + 1))} />
                </div>
                <dl class="step-facts">
                  <div><dt>Action</dt><dd>{currentAction.get()}</dd></div>
                  <div><dt>Reward</dt><dd class="num">{currentReward.get() !== null ? num(currentReward.get(), 3) : '—'}</dd></div>
                  <div><dt>Done</dt><dd>{currentDone.get() === null ? '—' : currentDone.get() ? 'Yes' : 'No'}</dd></div>
                </dl>
              </div>
            </div>
          ) : <p class="muted-note">{epLoading.get() || epId.get() ? 'Loading episode…' : 'No episodes available.'}</p>}
        </Panel>
      ) : null}

      <Dialog bind:open={synthOpen} title="Generate synthetic dataset" description="Use the same seed and settings to reproduce these episodes." footer={() => (
        <>
          <Button variant="ghost" onclick={() => synthOpen.set(false)}>Cancel</Button>
          <Button variant="primary" type="submit" form="world-synth-form" loading={synthBusy.get()}>Generate</Button>
        </>
      )}>
        <form id="world-synth-form" class="dialog-form" onsubmit={(e) => void submitSynthetic(e)}>
          <Field label="Dataset name" for="synth-name"><Input id="synth-name" value={synthName.get()} oninput={onInput(synthName)} /></Field>
          <Field label="Environment" for="synth-env">
            <Select id="synth-env" label="Environment" value={synthEnv.get()} options={envOptions.get()} onchange={(v) => { synthEnv.set(v); synthName.set(`${v}-synth`); }} />
          </Field>
          <div class="two-col generation">
            <Field label="Episodes" for="synth-eps" hint="1–10,000"><Input id="synth-eps" type="number" min={1} max={10000} value={synthEpisodes.get()} oninput={onInput(synthEpisodes)} /></Field>
            <Field label="Steps per episode" for="synth-steps" hint="2–4,096"><Input id="synth-steps" type="number" min={2} max={4096} value={synthSteps.get()} oninput={onInput(synthSteps)} /></Field>
          </div>
          <div class="two-col">
            <Field label="Resolution (px)" for="synth-res" hint="32–512, multiple of 8"><Input id="synth-res" type="number" min={32} max={512} step={8} value={synthRes.get()} oninput={onInput(synthRes)} /></Field>
            <Field label="Seed" for="synth-seed" hint="≥ 0"><Input id="synth-seed" type="number" min={0} value={synthSeed.get()} oninput={onInput(synthSeed)} /></Field>
          </div>
          {budget.get() ? (
            <div class="budget num" class:over={budget.get()!.bytes > MAX_SYNTHETIC_WORLD_BYTES}>
              <span>{`${num(budget.get()!.frames)} frames`}</span>
              <span>{`${num(budget.get()!.bytes / (1024 * 1024), 2)} / 128 MiB`}</span>
            </div>
          ) : null}
          {synthErr.get() ? <p class="error" role="alert">{synthErr.get()}</p> : null}
        </form>
      </Dialog>
    </div>
  );
}

css`
  .world-ds { display: flex; flex-direction: column; gap: var(--space-4); }
  .catalog td:first-child { white-space: normal; overflow-wrap: anywhere; }
  .catalog .compact-facts { display: none; }
  .ep-controls, .episode-name, .budget { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-2); }
  .ep-controls { justify-content: space-between; margin-bottom: var(--space-4); }
  .dataset-name { font-size: var(--type-md-size); font-weight: var(--weight-semibold); overflow-wrap: anywhere; }
  .name { font-weight: var(--weight-medium); color: var(--text-primary); }
  .row-acts { display: inline-flex; align-items: center; gap: var(--space-1); }
  .ep-head-acts { display: flex; align-items: center; gap: var(--space-2); flex-wrap: wrap; max-width: 100%; }
  .ep-pager { display: inline-flex; align-items: center; gap: var(--space-1); }
  .ep-page-num { font-size: var(--type-sm-size); color: var(--text-secondary); padding: 0 var(--space-1); }
  .ep-pick { min-width: 240px; max-width: 100%; }
  .inspector { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 2fr); gap: var(--space-6); align-items: center; }
  .scrubber-stage { display: grid; place-items: center; padding: var(--space-3); border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-subtle); }
  .ep-frame { width: min(100%, 256px); aspect-ratio: 1; object-fit: contain; image-rendering: pixelated; border-radius: var(--radius-sm); border: 1px solid var(--line-default); background: var(--bg-app); }
  .recovery { display: flex; flex-direction: column; gap: var(--space-2); align-items: center; justify-content: center; color: var(--text-secondary); }
  .scrubber-meta { display: flex; flex-direction: column; gap: var(--space-5); min-width: 0; }
  .scrub-nav { display: flex; align-items: flex-end; gap: var(--space-2); }
  .scrub-slider { flex: 1; min-width: 0; }
  .step-facts { display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 1fr) minmax(0, 1fr); gap: var(--space-2); padding-top: var(--space-4); border-top: 1px solid var(--line-subtle); }
  .step-facts dd::first-letter { text-transform: uppercase; }
  .step-facts dt, .muted-note, .budget, .error { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .step-facts dd { margin: var(--space-1) 0 0; font-weight: var(--weight-medium); font-size: var(--type-md-size); overflow-wrap: anywhere; }
  .dialog-form { display: flex; flex-direction: column; gap: var(--space-4); }
  .two-col { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-3); align-items: start; }
  .generation { padding-top: var(--space-4); border-top: 1px solid var(--line-subtle); }
  .budget { padding: var(--space-3); background: var(--bg-inset); border-radius: var(--radius-md); justify-content: space-between; }
  .budget.over, .error { color: var(--danger-text); }
  @media (max-width: 767px) {
    .inspector { grid-template-columns: minmax(0, 1fr); gap: var(--space-3); }
    .catalog .compact-facts { display: block; }
    .catalog td:first-child { padding-block: var(--space-2); }
    .catalog :is(th, td) { padding-inline: var(--space-2); }
    .ep-frame { width: min(100%, 192px); }
    .ep-head-acts { display: contents; }
    .ep-pick { min-width: 0; width: 100%; }
    .ep-pager { margin-left: auto; }
    .scrubber-meta { gap: var(--space-3); }
    .step-facts { grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr) minmax(0, 1fr); }
  }
`;
