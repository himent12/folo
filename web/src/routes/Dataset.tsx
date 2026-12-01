// One dataset (`#/datasets/<id>`): filtered image grid, inspector, statistics, and header actions.
import ArrowLeft from '$icons/arrow-left';
import Copy from '$icons/copy';
import ImageOff from '$icons/image-off';
import Play from '$icons/play';
import Scan from '$icons/scan';
import Trash from '$icons/trash-2';
import TriangleAlert from '$icons/triangle-alert';
import X from '$icons/x';
import { computed, css, effect, Index, Key, MediaQuery, signal, untrack } from 'fw';
import { ApiError, hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import type { Dataset, Split } from '$lib/api/types';
import { media } from '$lib/design/tokens';
import { ago, compact, count, num } from '$lib/format';
import { href, router } from '$lib/router';
import Page from '$lib/shell/Page';
import { ownCreateAction, setCrumbs } from '$lib/shell/crumbs';
import { entryState } from '$lib/shell/entryMemory';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Gate from '$lib/ui/Gate';
import Menu, { type MenuItem } from '$lib/ui/Menu';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import PathText from '$lib/ui/PathText';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Skeleton from '$lib/ui/Skeleton';
import Tabs from '$lib/ui/Tabs';
import type { Density } from '$lib/ui/TileGrid';
import ToggleButton from '$lib/ui/ToggleButton';
import { gridView } from '$lib/ui/gridView';
import { toast } from '$lib/ui/toast';
import ClassFilterStrip from './dataset/ClassFilterStrip';
import ClassPicker from './dataset/ClassPicker';
import DatasetInsights from './dataset/DatasetInsights';
import DisplayMenu from './dataset/DisplayMenu';
import ImageGrid from './dataset/ImageGrid';
import Inspector from './dataset/Inspector';
import RemoveDialog from './dataset/RemoveDialog';
import StatsTab from './dataset/StatsTab';
import { findingCount, findingLabel, healthChecks, imageCount, noTraining } from './dataset/health';
import { ImagePager } from './dataset/pager';
import { datasetProblem, missingError, readDataset } from './datasets/problem';

type Tab = 'images' | 'stats';
type SplitFilter = 'all' | Split;

const DENSITIES: { value: Density; label: string }[] = [
  { value: 's', label: 'S' },
  { value: 'm', label: 'M' },
  { value: 'l', label: 'L' },
];
const SKELETON_CELLS = Array.from({ length: 12 });

export default function Dataset() {
  const id = computed(() => router.route.params.id ?? '');
  const tab = computed<Tab>(() => (router.route.query.get('tab') === 'stats' ? 'stats' : 'images'));
  const split = computed<SplitFilter>(() => {
    const s = router.route.query.get('split');
    return s === 'train' || s === 'val' || s === 'test' ? s : 'all';
  });
  const clsParam = computed(() => router.route.query.get('class'));
  const imageParam = computed(() => router.route.query.get('image'));

  let again = false;
  const ds = new Resource((s) => {
    const api = hub.api;
    const key = id.get();
    const fresh = again;
    again = false;
    return readDataset(api, key, () => api.dataset(key, s), fresh);
  });
  const retry = () => {
    again = true;
    void ds.refresh();
  };
  const d = () => ds.data;
  const failure = computed(() => (ds.error && !d() ? ds.error : undefined));
  const gone = computed(() => failure.get() instanceof ApiError && (failure.get() as ApiError).code === 'path_not_found');
  const listed = new Resource(async (s) => (failure.get() ? ((await hub.api.datasets(s)).find((x) => x.id === id.get()) ?? null) : null));
  const target = () => d() ?? listed.data ?? undefined;

  const cls = computed(() => {
    const p = clsParam.get();
    const n = p === null || p.trim() === '' ? NaN : Number(p);
    const dd = d();
    return Number.isInteger(n) && n >= 0 && (!dd || n < dd.classes.length) ? n : undefined;
  });
  const only = computed(() => (cls.get() === undefined ? null : new Set([cls.get()!])));

  effect(() => {
    setCrumbs({ label: 'Datasets', path: '/datasets' }, { label: target()?.name ?? id.get() });
  });
  ownCreateAction();

  const from = entryState<string>('dataset.from');
  const view = (path: string, q: URLSearchParams | string) => `${path}?${q}`;

  function setQuery(patch: Record<string, string | null>, push = false) {
    if (router.location.name !== 'dataset' || router.location.params.id !== id.peek()) return;
    const before = router.route.query.toString();
    const q = new URLSearchParams(router.route.query);
    for (const [k, v] of Object.entries(patch)) {
      if (v === null) q.delete(k);
      else q.set(k, v);
    }
    const s = q.toString();
    if (s === before) return;
    const at = router.route.path;
    const path = `/datasets/${encodeURIComponent(id.peek())}${s ? `?${s}` : ''}`;
    if (push) {
      const was = router.entry;
      router.go(path);
      if (router.entry !== was) from.set(view(at, before));
    } else if (from.get() === view(at, s)) history.back();
    else router.go(path, { replace: true });
  }

  const toolbarEl = signal<HTMLDivElement | undefined>(undefined);
  const filtered = computed(() => cls.get() !== undefined || split.get() !== 'all');
  const setFilter = (patch: Record<string, string | null>) => setQuery({ ...patch, image: null }, !filtered.peek());
  const setClass = (c: number | undefined) => setFilter({ class: c === undefined ? null : String(c) });
  const setSplit = (s: SplitFilter) => setFilter({ split: s === 'all' ? null : s });
  function clearFilters(patch: Record<string, string | null>) {
    setFilter(patch);
    const trigger = toolbarEl.peek()?.querySelector<HTMLElement>('.picker .trigger');
    if (trigger?.isConnected) trigger.focus({ preventScroll: true });
  }

  const loaded = computed(() => !!d());
  const splitStart = computed(() => {
    const dd = d();
    const sp = split.get();
    return !dd || sp === 'all' || sp === 'train' ? 0 : sp === 'val' ? dd.splits.train : dd.splits.train + dd.splits.val;
  });
  const pager = computed(() => {
    if (!loaded.get() || hub.mode === 'connecting') return null;
    void hub.epoch;
    return new ImagePager(id.get(), split.get() === 'all' ? undefined : (split.get() as Split), cls.get(), splitStart.get());
  });
  effect(() => {
    const p = pager.get();
    return () => p?.dispose();
  });

  const density = () => gridView.density;
  const boxes = () => gridView.boxes;
  const setBoxes = (on: boolean) => (gridView.boxes = on);
  const setDensity = (v: Density) => (gridView.density = v);
  const phoneQuery = new MediaQuery(media.phone, false);
  const phone = () => phoneQuery.current;

  async function copyPath() {
    const dd = target();
    if (!dd) return;
    try {
      await navigator.clipboard.writeText(dd.path);
      toast.success('Path copied', dd.path);
    } catch {
      toast.error(new Error('The browser blocked clipboard access.'), 'Could not copy the path');
    }
  }

  const confirmDelete = signal(false);
  const total = computed(() => (d() ? imageCount(d()!) : 0));
  const check = new Resource((s) =>
    failure.get() || missingError(hub.api, id.get()) !== undefined ? Promise.resolve(null) : hub.api.datasetIssues(id.get(), { limit: 0 }, s),
  );
  const counts = computed(() => check.data?.counts);

  effect(() => {
    const refresh = () => {
      if (document.visibilityState !== 'visible' || hub.mode === 'connecting' || !d() || ds.loading || ds.refreshing) return;
      void ds.refresh().then(() => check.refresh());
    };
    window.addEventListener('focus', refresh);
    document.addEventListener('visibilitychange', refresh);
    return () => {
      window.removeEventListener('focus', refresh);
      document.removeEventListener('visibilitychange', refresh);
    };
  });

  const changed = signal(0);
  let seen: { d: Dataset; counts: unknown } | undefined;
  effect(() => {
    const now = d();
    const c = counts.get();
    const before = seen;
    seen = now ? { d: now, counts: c } : undefined;
    if (!before || !now || before.d.id !== now.id) return;
    if (before.d !== now || (before.counts !== undefined && before.counts !== c)) {
      untrack(() => pager.get()?.reload());
      changed.set((n) => n + 1);
    }
  });

  effect(() => {
    const e = ds.stale;
    if (datasetProblem(e) === undefined && !(e instanceof ApiError && e.status === 404)) return;
    untrack(() => {
      ds.data = undefined;
      ds.error = e;
    });
  });

  const findings = computed(() => {
    const dd = d();
    return dd?.stats ? findingCount(healthChecks(dd, dd.stats, counts.get())) : 0;
  });
  const untrainable = computed(() => (d() ? noTraining(d()!) : null));
  const splitOptions = computed(() => {
    const dd = d();
    if (!dd) return [];
    const opts: { value: SplitFilter; label: string; meta: string }[] = [{ value: 'all', label: 'All', meta: compact(total.get()) }];
    for (const s of ['train', 'val', 'test'] as const) {
      if (dd.splits[s] > 0 || split.get() === s) opts.push({ value: s, label: s[0]!.toUpperCase() + s.slice(1), meta: compact(dd.splits[s]) });
    }
    return opts;
  });

  const reveal = signal<{ i: number } | null>(null);
  let lastImage: string | null = null;
  effect(() => {
    const im = imageParam.get();
    if (im === null && lastImage !== null) {
      const i = untrack(() => pager.get()?.indexOf(lastImage!) ?? -1);
      if (i >= 0) reveal.set({ i });
    }
    lastImage = im;
  });

  const moreItems: MenuItem[] = [
    { label: 'Copy path', icon: Copy, onclick: copyPath },
    { label: 'Remove from FOLO', icon: Trash, danger: true, onclick: () => confirmDelete.set(true) },
  ];
  const dd = () => d()!;
  const pg = () => pager.get()!;
  const matched = () => (pager.get()?.total != null ? num(pager.get()!.total!) : '…');
  const isNotFound = computed(() => !gone.get() && failure.get() instanceof ApiError && (failure.get() as ApiError).status === 404);

  return (
    <>
      {failure.get() ? (
        <Page
          title={listed.data?.name ?? 'Dataset'}
          actions={() => (
            <>
              <Button icon={ArrowLeft} href={href('/datasets')}>All datasets</Button>
              {listed.data ? <Menu label="More dataset actions" items={moreItems} /> : null}
            </>
          )}
        >
          <ErrorState
            error={failure.get()}
            title={gone.get() ? 'Folder missing' : isNotFound.get() ? 'Dataset not found' : 'Could not load this dataset'}
            hint={gone.get() ? 'It was moved, renamed or deleted. Put it back and press Retry, or remove the dataset from FOLO: its files are never deleted.' : undefined}
            retry={isNotFound.get() ? undefined : retry}
            actions={
              !isNotFound.get() && listed.data ? (
                <Button size="sm" icon={Trash} onclick={() => confirmDelete.set(true)}>Remove from FOLO</Button>
              ) : undefined
            }
          />
        </Page>
      ) : !d() ? (
        <div class="sk-page" aria-busy="true" aria-label="Loading dataset">
          <div class="sk-head">
            <Skeleton w="48px" h="18px" />
            <Skeleton w="220px" h="24px" />
            <Skeleton w="360px" h="14px" />
          </div>
          <Skeleton h="37px" />
          <div class="sk-grid">
            <Index each={SKELETON_CELLS}>{() => <Skeleton h="auto" r="var(--radius-md)" class="sk-cell" />}</Index>
          </div>
        </div>
      ) : (
        <>
          <Page
            title={dd().name}
            badge={phone() ? undefined : () => <Badge>{dd()?.format}</Badge>}
            sub={() =>
              phone() ? (
                <span class="meta-sm num">
                  <Meta line>
                    <span class="faint">{dd().format}</span>
                    <span>{count(total.get(), 'image')}</span>
                    <span>{count(dd().classes.length, 'class')}</span>
                  </Meta>
                </span>
              ) : (
                <Meta>
                  <PathText class="ds-path" path={dd().path} />
                  <span class="num">{num(dd().splits.train)} train</span>
                  <span class="num">{num(dd().splits.val)} val</span>
                  <span class="num">{num(dd().splits.test)} test</span>
                  <span class="num">{count(dd().classes.length, 'class')}</span>
                  <span class="faint">added {ago(dd().created)}</span>
                </Meta>
              )
            }
            actions={() => (
              <>
                <Gate reason={untrainable.get()?.reason}>
                  {(why) => (
                    <Button
                      variant="primary" icon={Play}
                      aria-label={phone() ? 'Train on this dataset' : undefined}
                      disabled={!!why()} aria-describedby={why()}
                      href={href(`/runs/new?dataset=${encodeURIComponent(dd().id)}`)}
                    >
                      {phone() ? 'Train' : 'Train on this dataset'}
                    </Button>
                  )}
                </Gate>
                <Menu label="More dataset actions" items={moreItems} />
              </>
            )}
          >
            <div class="tabs">
              <Tabs
                label="Dataset views"
                idPrefix="ds-tab"
                tabs={[
                  { value: 'images', label: 'Images', meta: phone() ? compact(total.get()) : num(total.get()) },
                  { value: 'stats', label: 'Statistics', meta: findings.get() ? `· ${findingLabel(findings.get())}` : undefined },
                ]}
                value={tab.get()}
                onchange={(t) => setQuery({ tab: t === 'images' ? null : t, image: null })}
              />
            </div>

            <div id="ds-tab-panel" role="tabpanel" aria-labelledby={`ds-tab-${tab.get()}`} class="panel">
              {untrainable.get() ? (
                <p class="no-train">
                  <TriangleAlert size={14} strokeWidth={1.75} aria-hidden="true" />
                  <span>
                    No training images: {untrainable.get()!.where}. Training needs a train split, such as <span class="mono">images/train/</span> in a YOLO
                    folder or a COCO <span class="mono">instances_train.json</span>.
                  </span>
                </p>
              ) : null}
              {tab.get() === 'stats' ? (
                dd().stats ? (
                  <StatsTab
                    dataset={dd()} stats={dd().stats!} counts={counts.get()} version={changed.get()}
                    activeClass={cls.get()} activeSplit={split.get()}
                    onclass={(c) => setQuery({ tab: null, class: String(c), image: null }, !filtered.peek())}
                    onclearclass={() => setFilter({ class: null })}
                  />
                ) : (
                  <Panel>
                    <EmptyState icon={ImageOff} title="No statistics" description="The server did not return statistics for this dataset." />
                  </Panel>
                )
              ) : (
                <>
                  <div class="ds-toolbar" class:phone={phone()} ref={toolbarEl}>
                    {phone() ? (
                      <span class="split-pick">
                        <Select
                          label="Split" size="sm" value={split.get()} onchange={setSplit}
                          options={splitOptions.get().map((o) => ({ value: o.value, label: o.value === 'all' ? o.label : `${o.label} · ${o.meta}` }))}
                        />
                      </span>
                    ) : (
                      <Segmented label="Split" size="sm" options={splitOptions.get()} value={split.get()} onchange={setSplit} />
                    )}
                    <ClassPicker block={phone()} classes={dd().classes} counts={dd().stats?.class_counts} value={cls.get()} onchange={setClass} />
                    {phone() && filtered.get() ? <span class="break" aria-hidden="true"></span> : null}
                    <span class="count num" class:none={phone() && !filtered.get()} aria-live="polite">
                      {phone() ? (
                        filtered.get() ? (
                          <>{matched()} of {num(total.get())}<span class="sr-only"> images</span></>
                        ) : null
                      ) : filtered.get() ? (
                        <>{matched()} of {count(total.get(), 'image')}</>
                      ) : (
                        <>{count(total.get(), 'image')}</>
                      )}
                    </span>
                    {filtered.get() ? (
                      <button type="button" class="clear" aria-label="Clear filters" onclick={() => clearFilters({ split: null, class: null })}>
                        <X size={12} strokeWidth={2} aria-hidden="true" />
                        Clear
                      </button>
                    ) : null}
                    <span class="spacer"></span>
                    {phone() ? (
                      <DisplayMenu boxes={boxes()} density={density()} onboxes={setBoxes} ondensity={setDensity} />
                    ) : (
                      <>
                        <ToggleButton pressed={boxes()} label="Boxes" icon={Scan} onchange={setBoxes} />
                        <Segmented label="Thumbnail size" size="sm" options={DENSITIES} value={density()} onchange={setDensity} />
                      </>
                    )}
                  </div>

                  {dd().stats?.class_counts?.length ? (
                    <ClassFilterStrip classes={dd().classes} counts={dd().stats!.class_counts} value={cls.get()} onchange={setClass} />
                  ) : null}

                  {dd().stats ? (
                    <DatasetInsights
                      dataset={dd()} stats={dd().stats!} counts={counts.get()} activeClass={cls.get()} activeSplit={split.get()}
                      onSelectClass={setClass} onSelectSplit={setSplit}
                      onOpenStats={() => {
                        setQuery({ tab: 'stats', image: null });
                        queueMicrotask(() => document.getElementById('ds-tab-stats')?.focus({ preventScroll: true }));
                      }}
                    />
                  ) : null}

                  {pager.get()?.error && pager.get()!.total !== null ? (
                    <ErrorState error={pg().error} title="Some images could not be loaded" retry={() => pager.get()?.retry()} compact />
                  ) : null}
                  {pager.get()?.error && pager.get()!.total === null ? (
                    <Panel>
                      <ErrorState error={pg().error} title="Could not load images" retry={() => pager.get()?.retry()} />
                    </Panel>
                  ) : pager.get() && pager.get()!.total === 0 ? (
                    <Panel>
                      <EmptyState
                        icon={ImageOff}
                        title="No images match"
                        description={
                          cls.get() !== undefined
                            ? `No ${split.get() === 'all' ? '' : `${split.get()} `}image contains a ${dd().classes[cls.get()!]}.`
                            : `The ${split.get()} split is empty.`
                        }
                        actions={() => (
                          <>
                            <Button onclick={() => clearFilters({ split: null, class: null })}>Clear filters</Button>
                            {cls.get() !== undefined && split.get() !== 'all' ? (
                              <Button onclick={() => clearFilters({ class: null })}>All classes in {split.get()}</Button>
                            ) : null}
                          </>
                        )}
                      />
                    </Panel>
                  ) : pager.get() ? (
                    <Key when={pager.get()}>
                      <ImageGrid pager={pg()} classes={dd().classes} density={density()} boxes={boxes()} only={only.get()} reveal={reveal.get()} onopen={(_i, im) => setQuery({ image: im }, true)} />
                    </Key>
                  ) : null}
                </>
              )}
            </div>
          </Page>

          {pager.get() ? (
            <Inspector
              pager={pg()} classes={dd().classes} imageId={imageParam.get()} only={only.get()}
              onnavigate={(im) => setQuery({ image: im })}
              onclose={() => setQuery({ image: null })}
              onmissing={(im) => {
                if (router.location.name !== 'dataset' || router.location.params.id !== id.peek()) return;
                toast.info('Image not in this view', `${im} does not match the current filters, or is no longer in the folder.`);
                setQuery({ image: null });
              }}
            />
          ) : null}
        </>
      )}
      {target() ? <RemoveDialog bind:open={confirmDelete} dataset={target()!} /> : null}
    </>
  );
}

css`
  :global(.ds-path) { max-width: 360px; }
  .tabs { margin-bottom: calc(var(--space-1) * -1); }
  .panel { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--space-3); min-width: 0; }
  .ds-toolbar {
    position: sticky;
    top: var(--size-topbar);
    z-index: calc(var(--z-sticky) - 1);
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: var(--space-2) var(--space-3);
    margin: calc(var(--space-2) * -1) calc(var(--space-6) * -1) 0;
    padding: var(--space-2) var(--space-6);
    background: color-mix(in srgb, var(--bg-app) 92%, transparent);
    backdrop-filter: blur(8px);
  }
  .count { font-size: var(--type-sm-size); color: var(--text-tertiary); white-space: nowrap; }
  .clear {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    height: var(--control-sm);
    margin-left: calc(var(--space-2) * -1);
    padding: 0 var(--space-2);
    border-radius: var(--radius-sm);
    font-size: var(--type-sm-size);
    color: var(--text-secondary);
    font-weight: var(--weight-medium);
    white-space: nowrap;
  }
  .clear:hover { color: var(--text-primary); background: var(--bg-hover); }
  .spacer { flex: 1; }
  .ds-toolbar.phone { flex-wrap: wrap; gap: var(--space-2); }
  .ds-toolbar.phone .break { order: 1; flex-basis: 100%; height: 0; }
  .ds-toolbar.phone .count, .ds-toolbar.phone .clear { order: 2; }
  .ds-toolbar.phone .split-pick, .ds-toolbar.phone .count { flex-shrink: 0; }
  .ds-toolbar.phone :global(.picker) { flex: 1 1 0; }
  .ds-toolbar.phone .spacer { display: none; }
  .ds-toolbar.phone .count.none { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
  @media (pointer: coarse) {
    .clear { height: 44px; }
  }
  .no-train { display: flex; align-items: flex-start; gap: var(--space-2); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .no-train :global(svg) { flex-shrink: 0; margin-top: 2px; color: var(--warning-text); }
  .sk-page { max-width: calc(var(--size-content-max) + 2 * var(--space-6)); margin: 0 auto; padding: var(--space-6); display: grid; gap: var(--space-5); }
  .sk-head { display: grid; gap: var(--space-2); }
  .sk-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(172px, 1fr)); gap: var(--space-2); }
  .sk-grid :global(.sk-cell) { aspect-ratio: 4 / 3; }
  @media (max-width: 767px) {
    .ds-toolbar { margin-inline: calc(var(--space-4) * -1); padding-inline: var(--space-4); }
    .meta-sm { display: flex; align-items: center; min-width: 0; min-height: var(--control-md); }
    .sk-page { padding: var(--space-4); }
    .sk-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
`;
