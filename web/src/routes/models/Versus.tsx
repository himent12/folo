// Engine speed comparison (`folo-n` vs `YOLO26n`) with live server measurements and Markdown/CSV report export.
import Check from '$icons/check';
import ChevronDown from '$icons/chevron-down';
import Copy from '$icons/copy';
import Download from '$icons/download';
import { computed, css, For, onCleanup, signal, tick } from 'fw';
import type { ThroughputTable } from '$lib/api/types';
import { advantage, BENCH_SOURCE, comparable, unlike, unlikeCondition, versusYolo26n, type Versus as VersusRow } from '$lib/benchmarks';
import { deviceName, num } from '$lib/format';
import { exportTableCsv, type CsvCell } from '$lib/tableExport';
import { latencyMs, latencyRange, measuredLatency, measuredTraining } from '$lib/throughput';
import Button from '$lib/ui/Button';
import Panel from '$lib/ui/Panel';
import { toast } from '$lib/ui/toast';

export interface VersusReportRow {
  source: 'reference' | 'server';
  id?: string;
  metric: string;
  unit: string;
  folo: string;
  yolo: string;
  foloCsv: number;
  yoloCsv: number | string;
  comparison: string;
  note: string;
}

export interface VersusProps { table?: ThroughputTable | null; }

const fmtVersusVal = (v: VersusRow, x: number) => num(x, v.unit === 'ms' ? (x < 10 ? 2 : 1) : 0);
const versusLead = (v: VersusRow): string => {
  const a = advantage(v);
  if (v.unit === 'MiB') return `${Math.round(Math.abs(1 - v.folo / v.yolo) * 100)}% ${a >= 1 ? 'less' : 'more'} memory`;
  return a >= 1 ? `${a.toFixed(2)}× faster` : `${(1 / a).toFixed(2)}× slower`;
};
const latencyMetricLabel = (device: string) => (device === 'cpu' ? 'CPU end to end, batch 1' : 'GPU end to end, batch 1');
const escMd = (s: string) => s.replaceAll('|', '\\|').replace(/[\r\n]+/g, ' ');

/** Builds this server's live folo-n rows from `GET /api/system/throughput`. */
export function serverVersusRows(table?: ThroughputTable | null): VersusReportRow[] {
  const lat = measuredLatency(table ?? null, 'folo-n');
  const train = measuredTraining(table ?? null, 'folo-n');
  const rows: VersusReportRow[] = [];
  if (lat) {
    rows.push({
      source: 'server', id: 'lat', metric: latencyMetricLabel(lat.device), unit: 'ms',
      folo: latencyMs(lat.latency_ms), yolo: 'not run here', foloCsv: lat.latency_ms, yoloCsv: 'not run here', comparison: 'Measured here',
      note: `${latencyRange(lat.latency_ms_low, lat.latency_ms_high)} · ${num(lat.samples)} predictions${lat.precision === 'f32' ? '' : ` · ${lat.precision}`}`,
    });
  }
  if (train) {
    rows.push({
      source: 'server', id: 'train', metric: `Training, batch ${train.batch}`, unit: 'img/s',
      folo: `${num(train.imgs_per_s)} img/s`, yolo: 'not run here', foloCsv: train.imgs_per_s, yoloCsv: 'not run here', comparison: 'Measured here',
      note: `${train.mosaic ? `${num(train.mosaic.low)}–${num(train.mosaic.high)} img/s · ` : ''}${num(train.samples)} samples · whole trainer`,
    });
  }
  return rows;
}

/** Builds the flat list of `Versus` rows (reference + optional live server rows). */
export function buildVersusReport(table?: ThroughputTable | null): { rows: VersusReportRow[]; serverDevice: string | null } {
  const refRows: VersusReportRow[] = versusYolo26n.map((v) => {
    const diff = unlike[v.metric];
    return {
      source: 'reference', metric: v.metric, unit: v.unit, folo: fmtVersusVal(v, v.folo), yolo: fmtVersusVal(v, v.yolo),
      foloCsv: v.folo, yoloCsv: v.yolo, comparison: diff ? `— (${unlikeCondition(diff)})` : versusLead(v), note: v.note ?? '',
    };
  });
  const serverRows = serverVersusRows(table);
  return { rows: [...refRows, ...serverRows], serverDevice: table && serverRows.length ? deviceName(table.device_name) : null };
}

/** Renders a GitHub-Flavored Markdown table for pasting into PRs, issues, or notebooks. */
export function versusMarkdown(table?: ThroughputTable | null): string {
  const { rows, serverDevice } = buildVersusReport(table);
  const [refRows, serverRows] = [rows.filter((r) => r.source === 'reference'), rows.filter((r) => r.source === 'server')];
  const lines = [
    `# Engine speed (${BENCH_SOURCE})`, '',
    '| Measured | folo-n | YOLO26n | folo-n vs YOLO26n | Notes |',
    '| --- | ---: | ---: | --- | --- |',
    ...refRows.map((r) => `| ${escMd(`${r.metric} (${r.unit})`)} | ${escMd(r.folo)} | ${escMd(r.yolo)} | ${escMd(r.comparison)} | ${escMd(r.note)} |`),
  ];
  if (serverRows.length) {
    lines.push(
      '', `## Measured on this server (${escMd(serverDevice ?? 'local')})`, '',
      '| Measured | folo-n | YOLO26n | Status | Notes |',
      '| --- | ---: | ---: | --- | --- |',
      ...serverRows.map((r) => `| ${escMd(r.metric)} | ${escMd(r.folo)} | ${escMd(r.yolo)} | ${escMd(r.comparison)} | ${escMd(r.note)} |`),
    );
  }
  return `${lines.join('\n')}\n`;
}

/** Builds CSV headers and rows for `exportTableCsv`. */
export function versusCsv(table?: ThroughputTable | null): { filenameBase: string; headers: string[]; rows: CsvCell[][] } {
  const { rows, serverDevice } = buildVersusReport(table);
  return {
    filenameBase: 'folo-engine-speed-versus',
    headers: ['source', 'device', 'metric', 'unit', 'folo_n', 'yolo26n', 'comparison', 'note'],
    rows: rows.map((r) => [r.source, r.source === 'server' ? (serverDevice ?? '') : 'RTX 4080 SUPER / i7-14700KF', r.metric, r.unit, r.foloCsv, r.yoloCsv, r.comparison, r.note]),
  };
}

const caveats = versusYolo26n.filter((v) => v.caveat);
const mixed = versusYolo26n.filter((v) => !comparable(v)).length;
const HOW_FACTS: readonly { dt: string; dd: string; num?: boolean }[] = [
  { dt: 'Hardware', dd: 'RTX 4080 SUPER; an i7-14700KF for the CPU rows' },
  { dt: 'Input', dd: '640 × 640 px', num: true },
  { dt: 'Precision', dd: 'FOLO f32 throughout; YOLO26n f32 unless a row names TensorFloat-32 or fp16, its fastest' },
  { dt: 'End to end', dd: 'Decoded image in, boxes out, NMS included' },
  { dt: 'CPU threads', dd: 'Each engine at its best thread count' },
  { dt: 'Weights', dd: 'folo-n untrained; YOLO26n COCO-pretrained' },
  { dt: 'Load', dd: "FOLO's CPU forward ran under load from other jobs" },
  { dt: 'Reading', dd: 'Times and memory: lower is better. Images per second: higher is better.' },
];

export default function Versus(props: VersusProps) {
  const table = () => props.table ?? null;
  const hereRows = computed(() => serverVersusRows(table()));
  let how: HTMLDetailsElement | undefined;
  let alive = true;
  let copiedTimer: ReturnType<typeof setTimeout> | undefined;
  const copiedMd = signal(false);
  onCleanup(() => { alive = false; clearTimeout(copiedTimer); copiedTimer = undefined; });

  async function showHow() {
    if (!how) return;
    how.open = true;
    await tick();
    const s = how.querySelector('summary');
    s?.focus({ preventScroll: true });
    s?.scrollIntoView({ block: 'nearest', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
  }

  async function copyMarkdown() {
    try {
      await navigator.clipboard.writeText(versusMarkdown(table()));
      if (!alive) return;
      copiedMd.set(true);
      clearTimeout(copiedTimer);
      copiedTimer = setTimeout(() => { copiedTimer = undefined; if (alive) copiedMd.set(false); }, 1600);
      toast.success('Markdown copied', 'Engine speed comparison table copied to clipboard.', undefined, { key: 'versus-export' });
    } catch {
      if (alive) toast.error(new Error('Your browser blocked clipboard access.'), 'Could not copy Markdown', { key: 'versus-export' });
    }
  }

  function downloadCsv() {
    const csv = versusCsv(table());
    if (exportTableCsv(csv.filenameBase, csv.headers, csv.rows, 'versus-export')) {
      toast.success('CSV downloaded', `${csv.rows.length} benchmark rows saved.`, undefined, { key: 'versus-export' });
    }
  }

  return (
    <Panel
      title="Engine speed"
      pad="none"
      id="engine-speed"
      actions={
        <>
          <Button size="sm" variant="ghost" icon={copiedMd.get() ? Check : Copy} onclick={() => void copyMarkdown()}>
            {copiedMd.get() ? 'Copied' : 'Copy Markdown'}
          </Button>
          <Button size="sm" variant="ghost" icon={Download} onclick={downloadCsv}>Download CSV</Button>
        </>
      }
    >
      <p class="lede">
        folo-n vs YOLO26n on the same RTX 4080 SUPER, 640 px
        {hereRows.get().length ? <>: the reference figures, with this server's own folo-n figures last</> : null}. Both in f32 unless a row says otherwise.
      </p>{' '}
      {mixed ? (
        <p class="legend">
          <span class="dc" aria-hidden="true">—</span>&nbsp;No winner: conditions differ
          <span class="lg-n">{' · '}{mixed} of {versusYolo26n.length} rows</span>{' · '}
          <button type="button" class="see" onclick={showHow}>How this was measured</button>
        </p>
      ) : null}{' '}
      <table class="table vs">
        <thead>
          <tr>
            <th scope="col" role="columnheader" id="vs-h-m">Measured</th>
            <th scope="col" role="columnheader" class="r" id="vs-h-folo">folo-n</th>
            <th scope="col" role="columnheader" class="r" id="vs-h-yolo">YOLO26n</th>
            <th scope="col" role="columnheader" class="r lead-h" id="vs-h-lead">folo-n vs YOLO26n</th>
          </tr>
        </thead>
        <tbody>
          <For each={versusYolo26n} key={(v) => v.metric}>
            {(v, i) => {
              const ahead = () => advantage(v()) >= 1;
              const diff = () => unlike[v().metric];
              return (
                <tr class:behind={!diff() && !ahead()} class:unlike={!!diff()}>
                  <th scope="row" role="rowheader" id={`vs-r-${i()}`} headers="vs-h-m">
                    <span class="m">{v().metric}<span class="unit">, {v().unit}</span></span>{' '}
                    {v().note ? <span class="note">{v().note}</span> : null}
                  </th>
                  <td role="cell" class="r num v" headers={`vs-r-${i()} vs-h-folo`}>{fmtVersusVal(v(), v().folo)}</td>
                  <td role="cell" class="r num v yolo" headers={`vs-r-${i()} vs-h-yolo`}>{fmtVersusVal(v(), v().yolo)}</td>
                  <td role="cell" class="r lead" headers={`vs-r-${i()} vs-h-lead`}>
                    {diff() ? (
                      <>
                        <span class="dc" aria-label="No winner: different conditions">—</span>
                        <span class="why">{diff()!.differs}</span>
                        <span class="cond" data-fact><span aria-hidden="true">—&nbsp;</span>{unlikeCondition(diff()!)}</span>
                      </>
                    ) : versusLead(v())}
                  </td>
                </tr>
              );
            }}
          </For>
        </tbody>
        {table() && hereRows.get().length ? (
          <tbody class="here">
            <tr class="here-h">
              <th scope="colgroup" colspan={4} role="rowheader" id="vs-here">
                Measured on this server <span class="here-dev">{deviceName(table()!.device_name)}</span>
              </th>
            </tr>
            <For each={hereRows.get()} key={(h) => h.id ?? h.metric}>
              {(h) => (
                <tr>
                  <th scope="row" role="rowheader" id={`vs-here-${h().id}`} headers="vs-h-m vs-here">
                    <span class="m">{h().metric}</span>{' '}
                    <span class="note num">{h().note}</span>
                  </th>
                  <td role="cell" class="r num v" headers={`vs-here-${h().id} vs-h-folo`}>{h().folo}</td>
                  <td role="cell" class="r yolo nr" headers={`vs-here-${h().id} vs-h-yolo`}>{h().yolo}</td>
                  <td role="cell" class="r lead here-src" headers={`vs-here-${h().id} vs-h-lead`}>{h().comparison}</td>
                </tr>
              )}
            </For>
          </tbody>
        ) : null}
      </table>{' '}
      <details class="how" ref={(e) => (how = e)}>
        <summary><ChevronDown size={14} aria-hidden="true" />How this was measured</summary>{' '}
        <div class="how-body">
          <dl class="facts">
            <For each={HOW_FACTS} key={(f) => f.dt}>{(f) => <div><dt>{f().dt}</dt><dd class:num={!!f().num}>{f().dd}</dd></div>}</For>
          </dl>{' '}
          <div class="caveats">
            <p><span class="cv-m">Untrained weights:</span> almost no FOLO candidates pass the confidence threshold, so its end-to-end times include less NMS work than a trained model's (about 0.1–0.3 ms per image).</p>{' '}
            <p><span class="cv-m">Rows marked —:</span> the engines ran at different numeric precision (f32, TensorFloat-32, f16), did different work, or ran under different load. Those rows keep both measurements and name the difference, but no winner: the ratio would mix the engine with its conditions.</p>{' '}
            <For each={caveats} key={(v) => v.metric}>{(v) => <p><span class="cv-m">{v().metric}:</span> {v().caveat}</p>}</For>
          </div>{' '}
          <p class="src">Source: {BENCH_SOURCE.split(' · ')[0]}.</p>
        </div>
      </details>
    </Panel>
  );
}

css`
  .vs tbody :is(td, th) { vertical-align: top; padding-block: var(--space-2); }
  .vs tbody th { height: auto; max-width: 0; width: 50%; text-align: left; font-size: var(--type-base-size); line-height: var(--type-base-line); color: var(--text-primary); white-space: normal; border-bottom: 1px solid var(--line-subtle); }
  .vs tbody tr:last-child th { border-bottom: 0; }
  .m { display: block; font-weight: var(--weight-medium); }
  .lede { padding: 0 var(--space-4) var(--space-3); color: var(--text-secondary); }
  .legend { padding: 0 var(--space-4) var(--space-3); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .unit { font-weight: var(--weight-regular); color: var(--text-tertiary); }
  .see { color: var(--text-secondary); text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  .see:hover { color: var(--text-primary); text-decoration-color: currentColor; }
  @media (pointer: coarse) { .see { display: inline-block; padding-block: var(--space-3); margin-block: calc(var(--space-3) * -1); } }
  .note { display: block; font-weight: var(--weight-regular); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .r { text-align: right; }
  .v { white-space: nowrap; font-variant-numeric: tabular-nums; }
  .yolo, .dc { color: var(--text-secondary); }
  .lead { white-space: nowrap; font-weight: var(--weight-medium); }
  .behind .lead, .lead.here-src { font-weight: var(--weight-regular); color: var(--text-secondary); }
  .unlike .lead { font-weight: var(--weight-regular); }
  .why { margin-left: var(--space-2); font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .cond { display: none; }
  .vs tbody.here tr.here-h th { max-width: none; padding-top: var(--space-3); padding-bottom: var(--space-1); border-top: 1px solid var(--line-subtle); border-bottom: 0; }
  .vs tbody.here tr:last-child th { border-bottom: 0; }
  .here-dev { margin-left: var(--space-2); font-size: var(--type-sm-size); line-height: var(--type-sm-line); font-weight: var(--weight-regular); color: var(--text-tertiary); }
  .nr { color: var(--text-tertiary); white-space: nowrap; }
  .how { border-top: 1px solid var(--line-subtle); font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .how summary { display: flex; align-items: center; gap: var(--space-1); min-height: 40px; padding: 0 var(--space-4); list-style: none; cursor: pointer; color: var(--text-secondary); border-radius: 0 0 calc(var(--radius-lg) - 1px) calc(var(--radius-lg) - 1px); }
  .how summary::-webkit-details-marker { display: none; }
  .how summary:hover { color: var(--text-primary); background: var(--bg-hover); }
  .how summary:focus-visible { outline-offset: -2px; }
  .how summary :global(svg) { color: var(--text-tertiary); transform: rotate(-90deg); transition: transform var(--dur-fast) var(--ease-standard); }
  .how[open] summary :global(svg) { transform: none; }
  .how-body { display: grid; gap: var(--space-4); padding: var(--space-1) var(--space-4) var(--space-4) calc(var(--space-4) + 18px); color: var(--text-secondary); }
  .facts { display: grid; grid-template-columns: repeat(auto-fill, minmax(36ch, 1fr)); gap: var(--space-1) var(--space-6); }
  .facts > div { display: grid; grid-template-columns: 80px minmax(0, 1fr); gap: var(--space-3); max-inline-size: var(--measure); }
  .facts dt, .src { color: var(--text-tertiary); }
  .facts dd, .cv-m { color: var(--text-primary); }
  .caveats { display: grid; grid-template-columns: repeat(auto-fill, minmax(36ch, 1fr)); gap: var(--space-3) var(--space-6); align-items: start; }
  .caveats p { max-inline-size: var(--measure); }
  @media (pointer: coarse) { .how summary { min-height: 44px; } }
  @media (max-width: 767px) {
    .vs thead tr, .vs tbody tr { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) minmax(0, 1.5fr); gap: var(--space-1) var(--space-3); padding: var(--space-3) var(--space-4); border-bottom: 1px solid var(--line-subtle); }
    .vs tbody tr:last-child { border-bottom: 0; }
    .vs thead tr { padding: 0 var(--space-4); border-bottom: 1px solid var(--line-subtle); }
    .vs thead th { height: 32px; padding: 0; border: 0; text-align: left; }
    .vs thead th:first-child { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
    .vs tbody tr { padding-block: var(--space-2); }
    .vs tbody :is(td, th) { height: auto; padding: 0; border: 0; }
    .vs tbody th { grid-column: 1 / -1; max-width: none; width: auto; }
    .vs .r { text-align: left; }
    .vs .lead { white-space: normal; }
    .vs tbody tr.unlike .lead { grid-column: 1 / -1; }
    .unlike .lead :is(.dc, .why) { display: none; }
    .cond { display: block; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
    .lg-n { display: none; }
  }
`;
