// One labeling job (`#/datasets/label/<id>`): image grid, agent rail + logs, box editor, upload/edit/dataset dialogs.
import ArrowLeft from '$icons/arrow-left';
import Database from '$icons/database';
import Film from '$icons/film';
import ImagePlus from '$icons/image-plus';
import Pencil from '$icons/pencil';
import RotateCw from '$icons/rotate-cw';
import Square from '$icons/square';
import Trash from '$icons/trash-2';
import WifiOff from '$icons/wifi-off';
import { computed, css, effect, field, For, MediaQuery, onCleanup, signal, untrack, type Signal } from 'fw';
import { lastKnown, Now } from '$lib/api/freshness';
import { ApiError, hub } from '$lib/api/index';
import { isActive, LiveLabelJob } from '$lib/api/liveLabel';
import { Resource } from '$lib/api/resource';
import type { Dataset, Split, UpdateLabelJob } from '$lib/api/types';
import { media } from '$lib/design/tokens';
import { ago, num } from '$lib/format';
import { AGENT_NAME, INSTRUCTIONS_MAX } from '$lib/label';
import { href, router } from '$lib/router';
import { ownCreateAction, setCrumbs } from '$lib/shell/crumbs';
import Page from '$lib/shell/Page';
import { pageCommands, type PageCommand } from '$lib/shell/pageCommands';
import Badge from '$lib/ui/Badge';
import Button, { type ButtonProps } from '$lib/ui/Button';
import Dialog from '$lib/ui/Dialog';
import ErrorState from '$lib/ui/ErrorState';
import { DialogStatus } from '$lib/ui/feedback';
import Gate from '$lib/ui/Gate';
import Menu, { type MenuItem } from '$lib/ui/Menu';
import Meta from '$lib/ui/Meta';
import Skeleton from '$lib/ui/Skeleton';
import StatusBadge from '$lib/ui/StatusBadge';
import { toast } from '$lib/ui/toast';
import { useQueryPatch } from './firstStep';
import { AgentPanel } from './label/AgentFields';
import { AgentChoice, Instructions } from './label/agentChoice';
import { AddImagesDialog, DatasetDialog, JobDialog, labelUnavailable, Unsupported } from './label/Dialogs';
import Editor from './label/Editor';
import ImagesArea, { inFilter, type Show } from './label/ImagesArea';
import { distinctClips, extraReasons, hasVideoProvenance, STANDARD_REASONS } from './label/Provenance';
import { Uploads } from './label/UploadStatus';
import { images as imagesText, jobStatus, toLabel } from './label/words';
import { datasetPresence, datasetsFor, type DatasetPresence } from './overview/newDatasets';
import Logs from './run/Logs';

const TILES = Array.from({ length: 12 }, (_, i) => i);

function JobConfirm(props: {
  open: Signal<boolean>; busy: boolean; status: DialogStatus; title: string; description: string;
  cancelLabel?: string; confirmLabel: string; icon: ButtonProps['icon']; onConfirm: () => void;
}) {
  return (
    <Dialog
      bind:open={props.open} onbeforeclose={() => !props.busy} size="sm" status={props.status} title={props.title} description={props.description}
      footer={() => (<><Button disabled={props.busy} onclick={() => !props.busy && props.open.set(false)}>{props.cancelLabel ?? 'Cancel'}</Button><Button variant="destructive" icon={props.icon} loading={props.busy} onclick={props.onConfirm}>{props.confirmLabel}</Button></>)}
    />
  );
}

export default function LabelJob() {
  const id = computed(() => router.route.params.id ?? '');
  const show = computed<Show>(() => {
    const s = router.route.query.get('show');
    if (s === 'unreviewed') return 'review';
    return s === 'pending' || s === 'review' || s === 'reviewed' || s === 'failed' ? s : 'all';
  });
  const imageParam = computed(() => router.route.query.get('image'));

  const system = new Resource((s) => hub.api.system(s));
  const noLabel = computed(() => labelUnavailable(system.data));
  const agents = new Resource((s) => (noLabel.get() ? Promise.resolve(undefined) : hub.api.labelAgents(s)));
  const live = new LiveLabelJob(() => (noLabel.get() ? null : id.get() || null));
  const choice = new AgentChoice(() => agents.data);
  const uploads = new Uploads(() => id.get(), live);
  const job = computed(() => live.job), j = () => job.get()!;
  const running = computed(() => isActive(job.get()));
  const unsupported = computed(() => labelUnavailable(system.data, live.error));

  ownCreateAction();
  effect(() => { setCrumbs({ label: 'Labeling', path: '/datasets/label' }, { label: job.get()?.name ?? id.get() }); });

  const { setQuery, isBacking } = useQueryPatch('label-job', () => id.peek(), (x) => `/datasets/label/${encodeURIComponent(x)}`, 'labeljob.from');
  const videoJob = computed(() => hasVideoProvenance(live.images));
  const clips = computed(() => distinctClips(live.images));
  const showVideoWorkflowLink = computed(() => videoJob.get() || router.route.query.get('from') === 'video');
  const customReasons = computed(() => extraReasons(live.images));
  const classId = computed(() => {
    const raw = router.route.query.get('class');
    if (!raw || !/^(0|[1-9]\d*)$/.test(raw)) return null;
    const index = Number(raw);
    return index < (job.get()?.classes.length ?? 0) ? index : null;
  });
  const clipFilter = computed(() => {
    if (!videoJob.get()) return null;
    const raw = router.route.query.get('clip')?.trim();
    return raw && clips.get().includes(raw) ? raw : null;
  });
  const reason = computed(() => {
    if (!videoJob.get()) return null;
    const raw = router.route.query.get('reason')?.trim();
    if (!raw) return null;
    const known = (STANDARD_REASONS as readonly string[]).includes(raw) || customReasons.get().includes(raw);
    return known ? raw : null;
  });
  const splitFilter = computed<Split | null>(() => {
    if (!videoJob.get()) return null;
    const raw = router.route.query.get('split');
    return raw === 'train' || raw === 'val' || raw === 'test' ? raw : null;
  });
  const matching = computed(() => {
    const cls = classId.get(), clp = clipFilter.get(), rsn = reason.get(), spl = splitFilter.get();
    if (cls === null && clp === null && rsn === null && spl === null) return live.images;
    return live.images.filter((i) =>
      (cls === null || i.boxes.some((b) => b.class === cls))
      && (clp === null || i.provenance?.clip?.trim() === clp)
      && (rsn === null || (i.provenance?.reasons?.some((r) => r.trim() === rsn) ?? false))
      && (spl === null || i.provenance?.split_hint === spl),
    );
  });
  // The editor must step through exactly the sequence shown in the tile grid.
  const shown = computed(() => {
    const status = show.get();
    return status === 'all' ? matching.get() : matching.get().filter((i) => inFilter(i, status));
  });
  const reviewed = computed(() => live.images.reduce((n, i) => n + (i.status === 'labeled' && i.reviewed ? 1 : 0), 0));

  effect(() => {
    const want = imageParam.get();
    if (!want || isBacking() || unsupported.get() || !job.get() || live.loading || live.error || live.images.some((i) => i.id === want)) return;
    if (router.location.name !== 'label-job' || router.location.params.id !== id.peek()) return;
    untrack(() => {
      // page-level: the editor never opened for this missing image.
      toast.info('Image not in this job', `${want} has been removed from it.`);
      setQuery({ image: null }, false, true);
    });
  });

  async function saveJob(jobId: string, change: UpdateLabelJob) {
    const epoch = hub.epoch;
    try { return await live.act(() => hub.api.updateLabelJob(jobId, change)); }
    catch (e) {
      if (e instanceof ApiError && e.code === 'label_job_changed' && sameJob(jobId, epoch)) {
        await live.act(() => hub.api.labelJob(jobId)).catch(() => undefined);
      }
      throw e;
    }
  }
  const instructions = new Instructions(() => live.job, (jobId, text, previous) =>
    saveJob(jobId, { instructions: text, expect: { instructions: previous } }));
  effect(() => {
    const server = job.get()?.instructions ?? '', source = `${hub.epoch}/${id.get()}`;
    untrack(() => instructions.sync(server, source));
  });
  effect(() => { if (instructions.text.length <= INSTRUCTIONS_MAX && instructions.error?.startsWith('At most')) instructions.error = null; });

  let mounted = true;
  onCleanup(() => { mounted = false; });
  const sameJob = (jobId: string, epoch: number) => mounted && job.peek()?.id === jobId && hub.epoch === epoch;

  const starting = signal(false), startError = signal<unknown>(undefined), againOpen = signal(false), againStatus = new DialogStatus();
  async function start(scope: 'unlabeled' | 'all' = 'unlabeled') {
    const req = choice.request(), cur = job.peek();
    if (!cur || !req || starting.peek()) return;
    const jobId = cur.id, epoch = hub.epoch, fromAgain = againOpen.peek();
    starting.set(true); startError.set(undefined);
    try {
      if (!(await instructions.save())) return;
      if (!sameJob(jobId, epoch) || hub.mode === 'connecting' || router.location.name !== 'label-job' || router.location.params.id !== jobId) return;
      await live.act(() => hub.api.startLabeling(jobId, { ...req, scope }));
      if (sameJob(jobId, epoch)) againOpen.set(false);
    } catch (e) {
      if (sameJob(jobId, epoch) && fromAgain && againOpen.peek()) againStatus.error(e, 'Could not start the agent');
      else if (sameJob(jobId, epoch)) startError.set(e);
      // page-level: navigated away or dialog closed before failure.
      else if (hub.epoch === epoch) toast.error(e, 'Could not start the agent');
    } finally { starting.set(false); }
  }

  const stopOpen = signal(false), stopBusy = signal(false), stopStatus = new DialogStatus();
  const editOpen = signal(false), deleteOpen = signal(false), deleteBusy = signal(false), deleteStatus = new DialogStatus();
  async function runConfirmed(
    dlgOpen: Signal<boolean>, busy: Signal<boolean>, status: DialogStatus, errTitle: string,
    fn: (cur: NonNullable<ReturnType<typeof job.peek>>, epoch: number, startPath: string) => Promise<void>,
  ) {
    const cur = job.peek();
    if (!cur || busy.peek()) return;
    const jobId = cur.id, epoch = hub.epoch, startPath = router.location.path;
    busy.set(true);
    try { await fn(cur, epoch, startPath); }
    catch (e) {
      if (sameJob(jobId, epoch) && dlgOpen.peek()) status.error(e, errTitle);
      // page-level: dialog already closed or navigated away before the request failed.
      else if (hub.epoch === epoch) toast.error(e, errTitle);
    } finally { busy.set(false); }
  }
  const stop = () => runConfirmed(stopOpen, stopBusy, stopStatus, 'Could not stop the agent', async (cur, epoch) => {
    await live.act(() => hub.api.stopLabeling(cur.id));
    if (sameJob(cur.id, epoch)) stopOpen.set(false);
  });
  const remove = () => runConfirmed(deleteOpen, deleteBusy, deleteStatus, 'Could not delete the job', async (cur, epoch, startPath) => {
    await hub.api.deleteLabelJob(cur.id);
    if (sameJob(cur.id, epoch)) deleteOpen.set(false);
    // page-level: deleteOpen closed above (or unmounted) before showing the toast.
    if (hub.epoch === epoch) toast.success(`Deleted ${cur.name}`, 'Images from folders and datasets made from it were not touched.');
    if (mounted && router.location.path === startPath && hub.epoch === epoch) router.go('/datasets/label', { replace: true });
  });

  const datasetOpen = signal(false);
  function created(ds: Dataset) {
    void datasets.refresh();
    // page-level: DatasetDialog closed before calling this; the toast offers the new dataset.
    toast.success('Dataset created', `${ds.name} · ${imagesText(ds.splits.train + ds.splits.val + ds.splits.test)}`, { label: 'Open dataset', run: () => router.go(`/datasets/${ds.id}`) });
  }
  const madeId = computed(() => job.get()?.dataset_id ?? null);
  const datasets = datasetsFor(() => (unsupported.get() || live.error ? [] : job.get() ? [madeId.get()] : undefined));
  const presence = datasetPresence(datasets, () => [madeId.get()]);
  const madeDataset = computed(() => (madeId.get() ? datasets.data?.find((d) => d.id === madeId.get()) : undefined));
  const made = computed<'none' | DatasetPresence>(() => (madeId.get() ? presence(madeId.get()) : 'none'));
  const removedWhere = computed(() => (system.data?.data_dir ? `Its files stay in ${system.data.data_dir}/datasets unless they were deleted with it.` : 'Its files stay on disk unless they were deleted with it.'));

  let fileInput: HTMLInputElement | undefined;
  const addOpen = signal(false), addTab = signal<'upload' | 'folder'>('upload');
  const openAdd = (tab: 'upload' | 'folder') => (addTab.set(tab), addOpen.set(true));
  const onfiles = (e: Event) => { const input = e.currentTarget as HTMLInputElement; void uploads.files([...(input.files ?? [])]); input.value = ''; };

  const phone = new MediaQuery(media.phone, false);
  const datasetWhy = computed(() => { const cur = job.get(); return !cur ? null : running.get() ? 'Wait for the agent to finish' : live.loading ? 'Loading images…' : cur.counts.labeled === 0 ? 'Label an image first' : null; });
  const datasetNext = computed(() => !!job.get() && !datasetWhy.get() && job.get()!.counts.images > 0 && toLabel(job.get()!) === 0);
  const editItems: MenuItem[] = [{ label: 'Edit job', icon: Pencil, onclick: () => editOpen.set(true) }, { label: 'Delete job', icon: Trash, danger: true, onclick: () => deleteOpen.set(true) }];
  const phoneItems = computed<MenuItem[]>(() => [
    ...(!datasetNext.get() && !datasetWhy.get() ? [{ label: 'Create dataset', icon: Database, onclick: () => datasetOpen.set(true) }] : []),
    ...(showVideoWorkflowLink.get() ? [{ label: 'Video workflow', icon: Film, onclick: () => router.go(`/datasets/label/video?job=${encodeURIComponent(j().id)}`) }] : []),
    { label: 'Add images', icon: ImagePlus, onclick: () => openAdd('upload') },
    ...editItems,
  ]);
  const st = computed(() => (job.get() ? jobStatus(job.get()!) : null));
  const now = new Now(() => live.lost !== null);

  pageCommands((): PageCommand[] => {
    const cur = job.get();
    if (!cur) return [];
    return [
      { id: 'label-add', label: 'Add images', icon: ImagePlus, run: () => openAdd('upload') },
      ...(cur.status === 'running' ? [{ id: 'label-stop', label: `Stop labeling ${cur.name}`, match: ['Stop agent'], icon: Square, run: () => stopOpen.set(true) }] : []),
      ...(!datasetWhy.get() ? [{ id: 'label-dataset', label: 'Create dataset', icon: Database, run: () => datasetOpen.set(true) }] : []),
    ];
  });

  return (
    <>
      <input ref={(e) => (fileInput = e)} type="file" accept="image/jpeg,image/png,image/bmp,image/webp" multiple hidden onchange={onfiles} />
      {unsupported.get() ? (
        <Page title="Labeling"><Unsupported /></Page>
      ) : live.error ? (
        <Page title="Labeling job" actions={() => <Button icon={ArrowLeft} href={href('/datasets/label')}>All labeling jobs</Button>}>
          {live.error instanceof ApiError && live.error.status === 404
            ? <ErrorState error={live.error} title="Labeling job not found" />
            : <ErrorState error={live.error} title="Could not load this labeling job" retry={() => live.retry()} />}
        </Page>
      ) : !job.get() || !st.get() ? (
        <div class="sk-page" aria-busy="true" aria-label="Loading labeling job">
          <div class="sk-head"><Skeleton w="64px" h="18px" /><Skeleton w="220px" h="24px" /><Skeleton w="300px" h="14px" /></div>
          <div class="work">
            <div class="sk-main">
              <Skeleton h="28px" r="var(--radius-md)" />
              <div class="sk-tiles"><For each={TILES}>{() => <Skeleton h="auto" r="var(--radius-md)" class="sk-tile" image />}</For></div>
            </div>
            <div class="sk-rail"><Skeleton h="520px" r="var(--radius-lg)" /></div>
          </div>
        </div>
      ) : (
        <>
          <Page
            title={j().name} inlineActions
            lead={() => (
              <>
                <StatusBadge plain state={st.get()!} lastKnown={live.lost !== null ? lastKnown(st.get()!.label, live.lost, now.current) : undefined} />
                {live.connection === 'reconnecting' ? <Badge tone="warning"><WifiOff size={12} /> Reconnecting</Badge> : null}
              </>
            )}
            sub={() => (
              <Meta>
                <span class="num">{imagesText(j().counts.images)}</span>
                <span class="num">{num(j().counts.labeled)} labeled</span>
                {j().counts.labeled ? <span class="num">{num(reviewed.get())} of {num(j().counts.labeled)} reviewed</span> : null}
                <span class="num">{j().classes.length} {j().classes.length === 1 ? 'class' : 'classes'}</span>
                {made.get() !== 'none' ? (
                  <span data-made>
                    made{' '}
                    {made.get() === 'registered' ? <a class="link" href={href(`/datasets/${madeId.get()}`)}>{madeDataset.get()?.name ?? 'a dataset'}</a>
                      : made.get() === 'removed' ? <span title={`The dataset made from this job is no longer registered in FOLO. ${removedWhere.get()}`}>a dataset, since removed from FOLO</span>
                      : 'a dataset'}
                  </span>
                ) : null}
                <span class="faint">created {ago(j().created)}</span>
                {datasetWhy.get() && !running.get() ? <span class="faint" data-gate-why>Create dataset: {datasetWhy.get()!.toLowerCase()}</span> : null}
              </Meta>
            )}
            subPhone={() => <span class="num">{j().counts.images ? `${num(j().counts.labeled)} of ${imagesText(j().counts.images)} labeled` : 'No images yet'}</span>}
            actions={() => phone.current ? (
              <>{datasetNext.get() ? <Button variant="primary" icon={Database} onclick={() => datasetOpen.set(true)}>Create dataset</Button> : null}<Menu label="More job actions" items={phoneItems.get()} /></>
            ) : (
              <>
                {showVideoWorkflowLink.get() ? <Button variant="secondary" icon={Film} href={href(`/datasets/label/video?job=${encodeURIComponent(j().id)}`)} data-video-workflow-link>Video workflow</Button> : null}
                <Gate reason={datasetWhy.get()}>{(why) => <Button variant={datasetNext.get() ? 'primary' : 'secondary'} icon={Database} disabled={!!why()} aria-describedby={why()} onclick={() => datasetOpen.set(true)}>Create dataset</Button>}</Gate>
                <Menu label="More job actions" items={editItems} />
              </>
            )}
          >
            <div class="work" class:review-first={datasetNext.get() || j().counts.images === 0}>
              <div class="main">
                <ImagesArea
                  jobId={j().id} classes={j().classes} images={matching.get()} show={show.get()} uploads={uploads}
                  filter={{
                    classId: classId.get(),
                    clip: clipFilter.get(),
                    clips: clips.get(),
                    reason: reason.get(),
                    split: splitFilter.get(),
                    hasProvenance: videoJob.get(),
                    customReasons: customReasons.get(),
                    total: live.images.length,
                    shown: shown.get(),
                  }}
                  onclass={(value) => setQuery({ class: value })}
                  onclip={(value) => setQuery({ clip: value })}
                  onreason={(value) => setQuery({ reason: value })}
                  onsplit={(value) => setQuery({ split: value })}
                  onclear={() => setQuery({ class: null, clip: null, reason: null, split: null, show: null })}
                  onshow={(s) => setQuery({ show: s === 'all' ? null : s })}
                  onopen={(imageId) => setQuery({ image: imageId }, !imageParam.peek())}
                  onbrowse={() => fileInput?.click()} onadd={openAdd}
                />
              </div>
              <aside class="rail" aria-label="Agent and log">
                <div class="agent">
                  <AgentPanel
                    job={j()} agents={agents.data} agentsError={agents.error} retryAgents={() => agents.refresh()} choice={choice}
                    bind:instructions={field(instructions, 'text')} instructionsError={instructions.error} instructionsSaved={instructions.saved}
                    otherInstructions={instructions.other} onresolveinstructions={(keep) => instructions.resolve(keep)}
                    starting={starting.get()} startError={startError.get()} lost={live.lost !== null}
                    onsaveinstructions={() => void instructions.save()} onstart={() => void start()}
                    onagain={() => againOpen.set(true)} onstop={() => stopOpen.set(true)} onedit={() => editOpen.set(true)}
                  />
                </div>
                <div class="logs"><Logs log={live.logsLog} version={live.version} live={running.get()} /></div>
              </aside>
            </div>
          </Page>

          <Editor live={live} job={j()} images={shown.get()} imageId={imageParam.get()} choice={choice} onnavigate={(to) => setQuery({ image: to })} />
          <AddImagesDialog bind:open={addOpen} bind:tab={addTab} uploads={uploads} onbrowse={() => fileInput?.click()} />
          <DatasetDialog bind:open={datasetOpen} job={j()} images={live.images} imagesLoading={live.loading} system={system.data} oncreated={created} />
          <JobDialog bind:open={editOpen} job={j()} hasBoxes={live.images.some((i) => i.boxes.length > 0)} onsave={(change) => saveJob(j().id, change)} />

          <JobConfirm open={stopOpen} busy={stopBusy.get()} status={stopStatus} title={`Stop labeling ${j().name}?`} description="The agent's calls in flight end, and the images they held keep the labels they had. What it has labeled so far stays." cancelLabel="Keep labeling" confirmLabel="Stop" icon={Square} onConfirm={stop} />
          <JobConfirm open={againOpen} busy={starting.get()} status={againStatus} title={`Label all ${imagesText(j().counts.images)} again?`} description={`${choice.agent ? AGENT_NAME[choice.agent.id] : 'The agent'} labels every image again. The labels they have now, hand-drawn ones too, are replaced.`} confirmLabel="Label all again" icon={RotateCw} onConfirm={() => start('all')} />
          <JobConfirm open={deleteOpen} busy={deleteBusy.get()} status={deleteStatus} title={`Delete ${j().name}?`} description="Removes the job, its uploaded images and its labels. Images added from a folder stay on disk, and datasets made from this job are not touched." confirmLabel="Delete job" icon={Trash} onConfirm={remove} />
        </>
      )}
    </>
  );
}

css`
  .work { display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 1fr); gap: var(--space-4); align-items: start; }
  .main { min-width: 0; }
  .rail { position: sticky; top: calc(var(--size-topbar) + var(--space-4)); display: flex; flex-direction: column; gap: var(--space-4); max-height: calc(100dvh - var(--size-topbar) - var(--space-8)); min-width: 0; overflow-y: auto; }
  .agent { flex: none; }
  .logs { flex: 1 0 auto; display: grid; --log-h: 200px; }
  .link { color: var(--text-primary); text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  .sk-page { max-width: calc(var(--size-content-max) + 2 * var(--space-6)); margin: 0 auto; padding: var(--space-6); display: grid; gap: var(--space-5); }
  .sk-head, .sk-main { display: grid; gap: var(--space-2); }
  .sk-main { gap: var(--space-3); }
  .sk-tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(172px, 1fr)); gap: var(--space-2); }
  .sk-tiles :global(.sk-tile) { aspect-ratio: 4 / 3; }
  @media (max-width: 1023px) { .work { grid-template-columns: minmax(0, 1fr); } .rail { display: contents; } .work:not(.review-first) .agent { order: -1; } .logs { order: 1; --log-h: 300px; } .sk-rail { order: -1; } .sk-rail :global(.sk) { height: 280px; } }
  @media (max-width: 767px) { .sk-page { padding: var(--space-4); } .sk-tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
`;
