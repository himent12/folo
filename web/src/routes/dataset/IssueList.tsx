/**
 * `folo dataset check` issue reader and paged list (`file:line`, message, fix, audit tags, severity/kind filters).
 */
import { bindable, computed, css, defaults, effect, Index, signal, untrack } from 'fw';
import type { Api } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import type { DatasetIssue, DatasetIssues, DatasetIssuesQuery, IssueCounts, IssueKind, IssueSeverity } from '$lib/api/types';
import { num } from '$lib/format';
import { quote } from '$lib/trainCli';
import CommandLine from '$lib/ui/CommandLine';
import ErrorState from '$lib/ui/ErrorState';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Skeleton from '$lib/ui/Skeleton';

/** Issue kinds grouped by severity (docs/CLI.md). */
export const KINDS: Record<IssueSeverity, IssueKind[]> = {
  error: ['broken_label', 'class_overflow', 'out_of_range_box', 'corrupt_image', 'missing_image'],
  warning: ['clipped_box', 'zero_size_box', 'duplicate_label', 'duplicate_image', 'other'],
  info: ['empty_image'],
};

/** Display labels for known issue kinds. */
export const KIND_LABEL: Record<IssueKind, string> = {
  broken_label: 'Broken label',
  class_overflow: 'Class out of range',
  out_of_range_box: 'Box out of range',
  corrupt_image: 'Corrupt image',
  missing_image: 'Missing image',
  clipped_box: 'Clipped box',
  zero_size_box: 'Zero-size box',
  duplicate_label: 'Duplicate label',
  duplicate_image: 'Duplicate image',
  other: 'Other',
  empty_image: 'Empty image',
};

const NOUN: Record<IssueSeverity, [string, string]> = { error: ['error', 'errors'], warning: ['warning', 'warnings'], info: ['note', 'notes'] };
const MEANS: Record<IssueSeverity, string> = {
  error: 'these files are left out of training until fixed',
  warning: 'training still uses these files',
  info: 'nothing to fix',
};

/** Formats any server issue kind (known or future) into a concise display label. */
export function kindLabel(kind: string): string {
  if (Object.prototype.hasOwnProperty.call(KIND_LABEL, kind)) return KIND_LABEL[kind as IssueKind];
  const cleaned = kind.replace(/[_-]+/g, ' ').trim();
  return cleaned ? cleaned[0]!.toUpperCase() + cleaned.slice(1) : 'Other';
}

/** Derives a duplicate/leakage audit sub-tag strictly from anchored `folo dataset check` message prefixes. */
export function issueAuditTag(issue: Pick<DatasetIssue, 'kind' | 'message'>): string | null {
  if (issue.kind !== 'duplicate_image') return null;
  if (/^perceptual split leakage\s*\(/i.test(issue.message)) return 'Perceptual leakage';
  if (/^split leakage\s*\(/i.test(issue.message)) return 'Split leakage';
  if (/^perceptual near-duplicate\b/i.test(issue.message)) return 'Near-duplicate';
  return null;
}

export interface LoadedIssues {
  total: number;
  list: DatasetIssue[];
  byKind?: Partial<Record<IssueKind, number>>;
  counts?: IssueCounts;
}

type Read = Pick<Api, 'datasetIssues'>;
const byPlace = (a: DatasetIssue, b: DatasetIssue) => (a.file === b.file ? (a.line ?? 0) - (b.line ?? 0) : a.file < b.file ? -1 : 1);
const pickByKind = (severity: IssueSeverity, c: IssueCounts) =>
  Object.fromEntries(KINDS[severity].filter((k) => c.by_kind[k]).map((k) => [k, c.by_kind[k]!]));

async function drainPages(api: Read, id: string, q: DatasetIssuesQuery, cap: number, list: DatasetIssue[], first: DatasetIssues, signal?: AbortSignal) {
  let r = first;
  for (let offset = 0; ; ) {
    list.push(...r.issues.slice(0, Math.max(0, cap - list.length)));
    offset += r.issues.length;
    if (!r.issues.length || offset >= r.total || list.length >= cap) return;
    r = await api.datasetIssues(id, { ...q, offset, limit: 1000 }, signal);
  }
}

/** Loads issues for `severity` (or one `kind`) up to `cap`, falling back to per-kind reads on older servers. */
export async function loadIssues(api: Read, id: string, severity: IssueSeverity, cap = 2000, signal?: AbortSignal, kind?: IssueKind): Promise<LoadedIssues> {
  const list: DatasetIssue[] = [];
  const q: DatasetIssuesQuery = kind ? { kind } : { severity };
  const first = await api.datasetIssues(id, { ...q, offset: 0, limit: 1000 }, signal);
  let out: LoadedIssues;
  if (kind || first.counts) {
    await drainPages(api, id, q, cap, list, first, signal);
    out = { total: first.total, list, counts: first.counts, byKind: first.counts ? pickByKind(severity, first.counts) : undefined };
  } else {
    let total = 0;
    const byKind: Partial<Record<IssueKind, number>> = {};
    for (const k of KINDS[severity]) {
      const kq = { kind: k };
      const r = await api.datasetIssues(id, { ...kq, offset: 0, limit: 1000 }, signal);
      total += r.total;
      if (r.total) byKind[k] = r.total;
      await drainPages(api, id, kq, cap, list, r, signal);
    }
    out = { total, list, byKind };
  }
  list.sort(byPlace);
  return out;
}

/** Loads a subset of kinds within `severity` and merges them in dataset order. */
export async function loadKinds(api: Read, id: string, severity: IssueSeverity, kinds: readonly IssueKind[], cap = 2000, signal?: AbortSignal): Promise<LoadedIssues> {
  const parts = await Promise.all(kinds.map((k) => loadIssues(api, id, severity, cap, signal, k)));
  const byKind: Partial<Record<IssueKind, number>> = {};
  kinds.forEach((k, i) => parts[i]!.total && (byKind[k] = parts[i]!.total));
  return {
    total: parts.reduce((a, p) => a + p.total, 0),
    list: parts.flatMap((p) => p.list).sort(byPlace).slice(0, cap),
    byKind,
    counts: parts[0]?.counts,
  };
}

/** Caption above the issue rows naming count, severity/kind, and training impact. */
export function issueCaption(severity: IssueSeverity, total: number, kind?: IssueKind, bare = false): string | null {
  if (total <= 0) return null;
  const noun = NOUN[severity][total === 1 ? 0 : 1];
  const what = kind ? `${KIND_LABEL[kind].toLowerCase()} ${noun}` : noun;
  return bare ? `${total.toLocaleString('en-US')} ${what}` : `${total.toLocaleString('en-US')} ${what}: ${MEANS[severity]}.`;
}

export interface IssueListProps {
  datasetId: string;
  path: string;
  severity?: IssueSeverity;
  severityFilter?: boolean;
  counts?: IssueCounts;
  kinds?: readonly IssueKind[];
  version?: number;
}

const PAGE = 50;
const CAP = 2000;

export default function IssueList(props: IssueListProps) {
  const p = defaults(props, { severityFilter: true });
  const severity = bindable(props, 'severity', 'error' as IssueSeverity);
  const sev = computed(() => severity.get());
  const kind = signal<'all' | IssueKind>('all');
  const shown = signal(PAGE);

  const res = new Resource((s) => {
    void p.version;
    return kind.get() === 'all' && p.kinds
      ? loadKinds(hub.api, p.datasetId, sev.get(), p.kinds, CAP, s)
      : loadIssues(hub.api, p.datasetId, sev.get(), CAP, s, kind.get() === 'all' ? undefined : (kind.get() as IssueKind));
  });
  const list = computed<DatasetIssue[]>(() => res.data?.list ?? []);
  const total = computed(() => res.data?.total ?? 0);
  const known = computed(() => res.data?.counts ?? p.counts);
  const lastByKind = signal<Partial<Record<IssueKind, number>>>({});

  effect.pre(() => {
    void sev.get();
    untrack(() => {
      kind.set('all');
      shown.set(PAGE);
      lastByKind.set({});
    });
  });
  effect(() => {
    const b = res.data?.byKind;
    if (b && (known.get() || kind.get() === 'all')) lastByKind.set(b);
  });

  const byKind = computed<Partial<Record<IssueKind, number>>>(() => (known.get() ? pickByKind(sev.get(), known.get()!) : lastByKind.get()));
  const kinds = computed(() => KINDS[sev.get()].filter((k) => byKind.get()[k] && (!p.kinds || p.kinds.includes(k))));
  const sevOptions = computed(() =>
    (['error', 'warning', 'info'] as const).map((v) => ({
      value: v,
      label: v === 'error' ? 'Errors' : v === 'warning' ? 'Warnings' : 'Notes',
      meta: known.get() ? num(known.get()![v]) : undefined,
    })),
  );
  const kindOptions = computed(() => [
    { value: 'all' as const, label: `All ${NOUN[sev.get()][0]} types` },
    ...kinds.get().map((k) => ({ value: k, label: `${KIND_LABEL[k]} · ${num(byKind.get()[k])}` })),
  ]);
  const where = (i: DatasetIssue) => (i.line !== null ? `${i.file}:${i.line}` : i.file);
  const cli = computed(() => `folo dataset check ${quote(p.path)} --fix-dry-run --json`);

  return (
    <div class="issues">
      {p.severityFilter || kinds.get().length > 1 || kind.get() !== 'all' ? (
        <div class="filters">
          {p.severityFilter ? <Segmented label="Severity" size="sm" value={sev.get()} options={sevOptions.get()} onchange={(v) => severity.set(v)} /> : null}
          {kinds.get().length > 1 || kind.get() !== 'all' ? (
            <span class="kind">
              <Select size="sm" label="Check type" bind:value={kind} onchange={() => shown.set(PAGE)} options={kindOptions.get()} />
            </span>
          ) : null}
        </div>
      ) : null}
      {res.error && !res.data ? (
        <ErrorState error={res.error} retry={() => res.refresh()} compact title="Could not load the issues" />
      ) : !res.data || res.loading ? (
        <div class="sk">
          <Skeleton h="16px" />
          <Skeleton h="16px" />
          <Skeleton h="16px" />
        </div>
      ) : total.get() === 0 ? (
        <p class="none">No {NOUN[sev.get()][1]} in the latest check.</p>
      ) : (
        <>
          {p.severityFilter || kind.get() !== 'all' ? (
            <p class="caption num">{issueCaption(sev.get(), total.get(), kind.get() === 'all' ? undefined : (kind.get() as IssueKind), !p.severityFilter)}</p>
          ) : null}
          <ul>
            <Index each={list.get().slice(0, shown.get())}>
              {(i) => {
                const auditTag = () => issueAuditTag(i());
                const showKindTag = () => kind.get() === 'all' && kinds.get().length > 1;
                return (
                  <li>
                    <span class="file mono" title={where(i())}>{where(i())}</span>
                    <span class="msg">
                      {showKindTag() ? <span class="tag" data-issue-kind={i().kind}>{kindLabel(i().kind)}</span> : null}
                      {auditTag() ? <span class="tag audit" data-issue-audit-tag>{auditTag()}</span> : null}
                      {i().message}
                      {i().fix ? <span class="fix">Fix: {i().fix}</span> : null}
                    </span>
                  </li>
                );
              }}
            </Index>
          </ul>
          {list.get().length > shown.get() ? (
            <button type="button" class="more" onclick={() => shown.set((s) => s + PAGE)}>
              Show {num(Math.min(PAGE, list.get().length - shown.get()))} more of {num(list.get().length - shown.get())}
            </button>
          ) : null}
          {total.get() > list.get().length ? (
            <p class="none">Showing the first {num(list.get().length)} of {num(total.get())}; the command below lists them all.</p>
          ) : null}
        </>
      )}
      <CommandLine command={cli.get()} label="The dataset check command" copied="It prints every issue with its fix as JSON, and changes nothing." />
    </div>
  );
}

css`
  .issues, .sk { display: grid; gap: var(--space-2); min-width: 0; }
  ul { display: grid; border: 1px solid var(--line-subtle); border-radius: var(--radius-md); overflow: hidden; }
  li {
    display: grid;
    grid-template-columns: minmax(0, 2fr) minmax(0, 3fr);
    gap: var(--space-3);
    align-items: baseline;
    min-height: 28px;
    padding: var(--space-1) var(--space-3);
    border-bottom: 1px solid var(--line-subtle);
    font-size: var(--type-sm-size);
  }
  li:last-child { border-bottom: 0; }
  .file { color: var(--text-primary); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .msg { color: var(--text-secondary); }
  .tag {
    display: inline-block;
    margin-right: 6px;
    padding: 0 6px;
    border-radius: var(--radius-xs);
    border: 1px solid var(--line-subtle);
    background: var(--bg-inset);
    color: var(--text-secondary);
    font-size: var(--type-sm-size);
    line-height: var(--type-sm-line);
    font-weight: var(--weight-medium);
    vertical-align: baseline;
  }
  .tag.audit {
    border-color: color-mix(in srgb, var(--warning-solid) 35%, transparent);
    background: color-mix(in srgb, var(--warning-solid) 14%, transparent);
    color: var(--warning-text);
  }
  .fix { display: block; color: var(--text-tertiary); }
  .filters { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); }
  .kind { min-width: 0; width: 200px; max-width: 100%; }
  .more { justify-self: start; height: 28px; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .more:hover { color: var(--text-primary); }
  .caption { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .none { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  @media (max-width: 767px) {
    li { grid-template-columns: minmax(0, 1fr); gap: 0; padding: var(--space-2) var(--space-3); }
  }
  @media (pointer: coarse) {
    .more { height: 44px; }
  }
`;
