// Trained checkpoint comparison (#/models/compare?ids=a,b). The first model is the baseline.
import ChevronLeft from '$icons/chevron-left';
import ChevronRight from '$icons/chevron-right';
import Copy from '$icons/copy';
import Download from '$icons/download';
import GitCompare from '$icons/git-compare-arrows';
import Plus from '$icons/plus';
import TriangleAlert from '$icons/triangle-alert';
import X from '$icons/x';
import { computed, css, For, Index, Key, MediaQuery, Show, signal, tick } from 'fw';
import { hub } from '$lib/api/index';
import { media } from '$lib/design/tokens';
import { href } from '$lib/router';
import { setCrumbs } from '$lib/shell/crumbs';
import Page from '$lib/shell/Page';
import { pageKeys } from '$lib/shell/pageCommands';
import { downloadText, safeFilename } from '$lib/tableExport';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Kbd from '$lib/ui/Kbd';
import { keyPrefs } from '$lib/ui/keyPrefs';
import Menu, { type MenuItem } from '$lib/ui/Menu';
import Panel from '$lib/ui/Panel';
import Select from '$lib/ui/Select';
import Skeleton from '$lib/ui/Skeleton';
import Spinner from '$lib/ui/Spinner';
import { toast } from '$lib/ui/toast';
import { report } from './modelCompare/report';
import { modelCompareState } from './modelCompare/state';
import Tables from './modelCompare/Tables';
import { copyWithToast, isEscapeBlocked, useAnnounce } from './routeUi';
import Callout from './run/Callout';

export default function ModelCompare() {
  setCrumbs({ label: 'Models', path: '/models' }, { label: 'Compare models' });
  return <Key when={hub.epoch}><ComparisonPage /></Key>;
}

function ComparisonPage() {
  const s = modelCompareState(), phone = new MediaQuery(media.phone, false);
  const { announce, liveNote, isAlive } = useAnnounce();
  const ready = () => s.ids.get().length >= 2;
  const candidates = computed(() => s.choices.get().filter((c) => !s.ids.get().includes(c.model.id)));
  const candidateGroups = computed(() => {
    const groups = new Map<string, ReturnType<typeof candidates.get>>();
    for (const c of candidates.get()) {
      if (!groups.has(c.group)) groups.set(c.group, []);
      groups.get(c.group)!.push(c);
    }
    return [...groups];
  });
  const peer = signal<string | null>(null);
  const paired = () => phone.current && s.ids.get().length > 2;
  const other = () => Math.max(1, s.ids.get().indexOf(peer.get() ?? ''));
  const slots = computed(() => paired() ? [0, other()] : s.ids.get().map((_, i) => i));
  const step = (d: number) => {
    const ids = s.ids.peek(), n = ids.length - 1;
    peer.set(ids[1 + (other() - 1 + d + n) % n]!);
  };
  function choose(next: string[], show: string | null, focus?: number | 'add' | 'baseline') {
    s.setIds(next);
    s.missing.set([]);
    peer.set(show);
    announce(`${next.length} models. Baseline is ${s.data.peek().names[0]}.`);
    if (focus != null) void tick().then(() => {
      if (!isAlive()) return;
      const target = document.getElementById(`compare-model-${focus}`);
      (target ?? document.getElementById(`compare-model-${next.length - 1}`))?.focus();
    });
  }
  function baseline(id: string) {
    const ids = s.ids.peek();
    if (id !== ids[0]) choose([id, ...ids.filter((v) => v !== id)], ids[0]!, 'baseline');
  }
  pageKeys((key) => {
    if (key.toLowerCase() !== 'b' || !ready() || isEscapeBlocked()) return false;
    const [base, ...rest] = s.ids.peek();
    choose([...rest, base!], base!);
    return true;
  });

  function exportReport(format: 'md' | 'csv', copy = false) {
    if (!s.canExport()) return;
    const data = s.data.peek(), text = report(data, format), label = format === 'md' ? 'Markdown' : 'CSV';
    const detail = `Comparison of ${data.models.length} models.`;
    if (copy) void copyWithToast(text, `${label} copied`, `Could not copy ${label}`, detail);
    else if (downloadText(text, safeFilename(`${data.names.join('-vs-')}-compare`, format), `text/${format === 'md' ? 'markdown' : 'csv'};charset=utf-8`))
      toast.success(`${label} downloaded`, detail);
  }
  const exports: MenuItem[] = [
    { label: 'Download CSV', icon: Download, onclick: () => exportReport('csv') },
    { label: 'Download Markdown', icon: Download, onclick: () => exportReport('md') },
    { label: 'Copy CSV', icon: Copy, onclick: () => exportReport('csv', true) },
    { label: 'Copy Markdown', icon: Copy, onclick: () => exportReport('md', true) },
  ];
  const actions = () => (
    <>
      {s.ids.get().length < 4 && candidates.get().length ? (
        <label class="add">
          <Plus size={14} aria-hidden="true" />Add model
          <select id="compare-model-add" aria-label="Add model" onchange={(e) => {
            const id = e.currentTarget.value, ids = s.ids.peek();
            if (id && ids.length < 4 && !ids.includes(id)) choose([...ids, id], id, 'add');
            e.currentTarget.value = '';
          }}>
            <option value="">Add model</option>
            <Index each={candidateGroups.get()}>{(group) => (
              <optgroup label={group()[0]}>
                <For each={group()[1]} key={(c) => c.model.id}>{(c) => <option value={c().model.id}>{c().label}</option>}</For>
              </optgroup>
            )}</Index>
          </select>
        </label>
      ) : null}
      <Menu icon={Download} text={phone.current ? undefined : 'Export'} label="Export model comparison" items={exports} disabled={!s.canExport()} />
    </>
  );
  const facts = () => (
    <>
      <span>{s.ids.get().length} of 4 selected</span>
      {keyPrefs.singleKeys ? <span class="keys"><Kbd keys="B" subtle /> Next baseline</span> : null}
    </>
  );
  const ModelPickers = () => (
    <div class="models" role="group" aria-label="Models to compare" style={{ '--n': s.ids.get().length }}>
      <Index each={s.selected.get()}>
        {(choice, i) => {
          const id = () => choice().model.id;
          const options = computed(() => s.choices.get().filter((c) => c.model.id === id() || !s.ids.get().includes(c.model.id))
            .map((c) => ({ value: c.model.id, label: c.label, short: c.short, group: c.group })));
          const value = {
            get: id,
            set: (v: string) => {
              const next = [...s.ids.peek()];
              if (!v || next.includes(v)) return;
              next[i] = v;
              choose(next, i ? v : peer.peek());
            },
          };
          return (
            <div class="slot">
              <div class="tools">
                <button type="button" class="base" id={i === 0 ? 'compare-model-baseline' : undefined} aria-pressed={i === 0} aria-label={`${i === 0 ? 'Baseline' : 'Set baseline'} for ${choice().short}`} onclick={() => baseline(id())}>
                  {i === 0 || phone.current ? 'Baseline' : 'Set baseline'}
                </button>
                {s.ids.get().length > 2 ? <Button variant="ghost" size="sm" icon={X} aria-label={`Remove ${choice().short}`} onclick={() => {
                  const next = s.ids.peek().filter((v) => v !== id());
                  choose(next, peer.peek(), Math.min(next.length - 1, i));
                }} /> : null}
              </div>
              <Select id={`compare-model-${i}`} label={i ? `Model ${i + 1}` : 'Baseline model'} bind:value={value} options={options.get()} />
            </div>
          );
        }}
      </Index>
    </div>
  );
  return (
    <Page title="Compare models" sub={ready() ? facts : undefined} subPhone={ready() ? () => <span>{s.ids.get().length} of 4 selected</span> : undefined} actions={ready() ? actions : undefined}>
      <Show when={ready()} fallback={s.models.error && !s.models.data ? (
        <ErrorState title="Could not load models" error={s.models.error} retry={() => s.models.refresh()} />
      ) : (s.models.data && s.models.data.length < 2) ? (
        <Panel pad="none"><EmptyState icon={GitCompare} title="Two models needed" description="Finish a training run or import weights to compare at least two models." actions={() => <Button href={href('/models')}>All models</Button>} /></Panel>
      ) : (
        <div role="status" aria-label="Loading models"><Skeleton w="100%" h="108px" /><Skeleton w="100%" h="320px" /></div>
      )}>
        <ModelPickers />
        {s.missing.get().length ? <div role="status" class="notice">
          <span>Updated the selection. Unavailable models: {s.missing.get().join(', ')}.</span>
          <Button size="sm" variant="ghost" onclick={() => s.missing.set([])}>Dismiss</Button>
        </div> : null}
        {s.models.stale || s.contextError() ? <div class="notice" role="status">
          <span>{s.models.stale ? 'Could not refresh the models. These scores may be out of date.' : 'Could not load all run and dataset information.'}</span>
          <Button size="sm" onclick={s.retryContext}>Retry</Button>
        </div> : null}
        {s.data.get().caution ? <Callout icon={TriangleAlert} tone="warning" title="Compare with caution" label="Evaluation context">{s.data.get().caution}</Callout> : null}
        {s.data.get().pending ? <div class="notice" role="status"><Spinner /> Loading per-class evaluations…</div> : null}
        <For each={s.columns.get().filter((c) => c.failure)} key={(c) => c.choice.model.id}>
          {(c) => <div class="notice" role="status">
            <span>{c().choice.short} · {c().failure}.</span>
            <Button size="sm" aria-label={`Retry evaluation for ${c().choice.short}`} onclick={() => s.retry(c().choice.model)}>Retry</Button>
          </div>}
        </For>
        {paired() ? (
          <div class="pager">
            <Button variant="ghost" icon={ChevronLeft} aria-label="Previous model" onclick={() => step(-1)} />
            <span aria-live="polite">{s.data.get().names[other()]} · {other()} of {s.ids.get().length - 1}</span>
            <Button variant="ghost" icon={ChevronRight} aria-label="Next model" onclick={() => step(1)} />
          </div>
        ) : null}
        <Tables data={s.data.get()} slots={slots.get()} bind:ap={s.ap} />
      </Show>
      <p class="sr-only" role="status">{liveNote.get()}</p>
    </Page>
  );
}

css`
  .keys, .add, .tools, .notice, .pager { display: flex; align-items: center; gap: var(--space-2); }
  .keys, .notice, .pager { color: var(--text-secondary); font-size: var(--type-sm-size); }
  .notice, .pager { overflow-wrap: anywhere; }
  .pager { justify-content: space-between; text-align: center; }
  .add { position: relative; padding: 0 var(--space-3); height: var(--size-row); border: 1px solid var(--line-default); background: var(--bg-raised); border-radius: var(--radius-md); box-shadow: var(--shadow-sm); font-weight: var(--weight-medium); white-space: nowrap; }
  .add select { position: absolute; inset: 0; width: 100%; opacity: 0; cursor: pointer; }
  .add:focus-within { outline: var(--size-focus-ring) solid var(--focus); outline-offset: 2px; }
  .add:hover { border-color: var(--line-strong); }
  .models { display: grid; grid-template-columns: repeat(var(--n), minmax(0, 1fr)); gap: var(--space-4); }
  .slot { display: grid; gap: var(--space-1); grid-template-columns: minmax(0, 1fr); }
  /* Let long checkpoint names size the native picker's hit area, even at 320 px. */
  .slot :global(.select) { display: grid; grid-template-columns: minmax(0, 1fr); }
  .slot :global(select) { grid-area: 1 / 1; height: 100%; min-height: var(--control-md); }
  .slot :global(.select .shown) { grid-area: 1 / 1; position: relative; inset: auto; align-self: center; padding: var(--space-1) 28px var(--space-1) var(--space-3); white-space: normal; line-height: var(--type-base-line); overflow-wrap: anywhere; }
  .tools { justify-content: space-between; min-height: var(--control-sm); }
  .base { min-height: var(--control-sm); display: flex; align-items: center; gap: var(--space-2); color: var(--text-secondary); font-size: var(--type-sm-size); font-weight: var(--weight-medium); }
  .base::before { content: ''; width: 8px; height: 8px; border-radius: 50%; box-shadow: 0 0 0 1px var(--line-strong); }
  .base[aria-pressed="true"] { color: var(--accent-text); }
  .base[aria-pressed="true"]::before { background: var(--accent-solid); box-shadow: none; }
  .base:hover { color: var(--text-primary); }
  @media (max-width: 1023px) {
    .models { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-2) var(--space-4); }
  }
  @media (max-width: 767px) {
    .models { grid-template-columns: minmax(0, 1fr); }
    .slot { display: flex; align-items: center; gap: var(--space-2); }
    .slot :global(.select) { flex: 1; order: -1; }
    .tools { gap: 0; }
    .base { min-width: 68px; white-space: nowrap; gap: var(--space-1-5); }
  }
  @media (pointer: coarse) {
    .add, .base, .slot :global(select) { min-height: 44px; }
    .add select { font-size: var(--type-lg-size); }
  }
`;
