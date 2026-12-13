// Detections table, JSON viewer (`JsonView`), and per-class visibility toggle list (`ClassList`).
import Check from '$icons/check';
import Copy from '$icons/copy';
import Download from '$icons/download';
import Eye from '$icons/eye';
import EyeOff from '$icons/eye-off';
import { bindable, computed, css, defaults, Dynamic, effect, For, onCleanup, signal, type Signal } from 'fw';
import type { Prediction } from '$lib/api/types';
import { classColor } from '$lib/design/tokens';
import Button from '$lib/ui/Button';
import Panel from '$lib/ui/Panel';
import Tabs from '$lib/ui/Tabs';
import { toast } from '$lib/ui/toast';
import { tooltip } from '$lib/ui/tooltip';
import { useTimedFlag } from '../routeUi';
import { formatConfThreshold } from './perClassConf';
import { confidenceSummary } from './playgroundState';
import { FETCH, px, score, type Det } from './predict';
import { Swatch } from './Rail';

type JsonToken = { t: 'key' | 'str' | 'num' | 'lit' | 'punct' | 'ws'; v: string };
interface JsonLine { indent: number; tokens: JsonToken[] }
const COLON = ':\u00a0';
const isFlatObj = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v) && Object.values(v).every((x) => x === null || typeof x !== 'object');
const scalar = (v: unknown, out: JsonToken[]) =>
  out.push(typeof v === 'string' ? { t: 'str', v: JSON.stringify(v) } : typeof v === 'number' ? { t: 'num', v: Number.isFinite(v) ? String(v) : 'null' } : { t: 'lit', v: String(v) });

function emitJson(v: unknown, indent: string, out: JsonToken[]) {
  if (v === null || typeof v !== 'object') return scalar(v, out);
  const isArr = Array.isArray(v), entries: [string | null, unknown][] = isArr ? v.map((x) => [null, x]) : Object.entries(v);
  const [open, close] = isArr ? ['[', ']'] : ['{', '}'];
  if (!entries.length) return out.push({ t: 'punct', v: open + close });
  if (!isArr && isFlatObj(v) && entries.length <= 10) {
    out.push({ t: 'punct', v: '{ ' });
    entries.forEach(([k, x], i) => { out.push({ t: 'key', v: JSON.stringify(k) }, { t: 'punct', v: ': ' }); scalar(x, out); if (i < entries.length - 1) out.push({ t: 'punct', v: ', ' }); });
    return out.push({ t: 'punct', v: ' }' });
  }
  const inner = indent + '  ';
  out.push({ t: 'punct', v: open }, { t: 'ws', v: '\n' });
  entries.forEach(([k, x], i) => {
    out.push({ t: 'ws', v: inner });
    if (k !== null) out.push({ t: 'key', v: JSON.stringify(k) }, { t: 'punct', v: ': ' });
    emitJson(x, inner, out);
    if (i < entries.length - 1) out.push({ t: 'punct', v: ',' });
    out.push({ t: 'ws', v: '\n' });
  });
  out.push({ t: 'ws', v: indent }, { t: 'punct', v: close });
}

export function jsonTokens(v: unknown): JsonToken[] { const out: JsonToken[] = []; emitJson(v, '', out); return out; }
export const jsonText = (v: unknown) => jsonTokens(v).map((t) => t.v).join('');
export function jsonLines(tokens: readonly JsonToken[]): JsonLine[] {
  const lines: JsonLine[] = [{ indent: 0, tokens: [] }];
  for (const tk of tokens) {
    if (tk.t === 'ws' && tk.v === '\n') lines.push({ indent: 0, tokens: [] });
    else if (tk.t === 'ws' && !lines.at(-1)!.tokens.length) lines.at(-1)!.indent += tk.v.length;
    else lines.at(-1)!.tokens.push(tk);
  }
  return lines;
}

function syncEdges(node: HTMLElement) {
  const setFlag = (key: 'moreX' | 'moreXStart' | 'moreY', on: boolean) => { if (on) node.dataset[key] = ''; else delete node.dataset[key]; };
  setFlag('moreXStart', node.scrollLeft > 1);
  setFlag('moreX', node.scrollWidth - node.clientWidth - node.scrollLeft > 1);
  setFlag('moreY', node.scrollHeight - node.clientHeight - node.scrollTop > 1);
}

export function JsonView(props: { value: unknown; label?: string; filename?: string }) {
  const p = defaults(props, { label: 'JSON', filename: 'prediction.json' });
  const lines = computed(() => jsonLines(jsonTokens(p.value)));
  const { flag: copied, trigger: markCopied } = useTimedFlag(1600);
  const preEl = signal<HTMLPreElement | undefined>(undefined), codeEl = signal<HTMLElement | undefined>(undefined);
  let alive = true;
  onCleanup(() => { alive = false; });

  effect(() => {
    const node = preEl.get();
    if (!node) return;
    const update = () => syncEdges(node);
    update();
    node.addEventListener('scroll', update, { passive: true });
    const ro = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(update);
    ro?.observe(node);
    return () => { node.removeEventListener('scroll', update); ro?.disconnect(); };
  });

  effect(() => {
    const code = codeEl.get(), list = lines.get();
    if (!code) return;
    const frag = document.createDocumentFragment();
    for (const ln of list) {
      const row = document.createElement('span');
      row.className = 'ln'; row.style.setProperty('--ind', `${ln.indent}ch`);
      if (ln.indent) row.append(' '.repeat(ln.indent));
      for (const tk of ln.tokens) {
        if (tk.t === 'ws') row.append(tk.v);
        else { const span = document.createElement('span'); span.className = tk.t; span.textContent = tk.v === ': ' ? COLON : tk.v; row.append(span); }
      }
      frag.append(row);
    }
    code.replaceChildren(frag);
    const node = preEl.peek();
    if (node) syncEdges(node);
  });

  async function copy() {
    try { await navigator.clipboard.writeText(jsonText(p.value)); if (alive) markCopied(); }
    catch { if (alive) toast.info('Copy failed', 'Your browser blocked clipboard access.'); }
  }
  function download() {
    let url: string | undefined, a: HTMLAnchorElement | undefined;
    try {
      url = URL.createObjectURL(new Blob([jsonText(p.value)], { type: 'application/json' }));
      a = Object.assign(document.createElement('a'), { href: url, download: p.filename }); a.style.display = 'none';
      document.body.appendChild(a); a.click();
      const revoke = url; setTimeout(() => URL.revokeObjectURL(revoke), 1000);
    } catch { if (url) URL.revokeObjectURL(url); toast.info('Download failed', 'Your browser blocked the file download.'); }
    finally { a?.remove(); }
  }

  return (
    <div class="json">
      <div class="copy">
        <span class="tip" use:tooltip={'Download JSON'}><Button size="sm" icon={Download} aria-label="Download JSON" onclick={download} /></span>
        <Button size="sm" icon={copied.get() ? Check : Copy} onclick={copy}>{copied.get() ? 'Copied' : 'Copy'}</Button>
      </div>
      <pre ref={(e) => preEl.set(e)} tabindex={0} aria-label={p.label} data-scrolls><code ref={(e) => codeEl.set(e)}></code></pre>
    </div>
  );
}

function Bare(props: { pad?: string; children?: JSX.Element }) { return <>{props.children}</>; }

export function ClassList(props: {
  result: { boxes: Prediction['boxes']; ms: number } | null; counts: [number, number][]; pred: Prediction | null;
  hidden: Set<number>; classes: string[]; maxCount: number; perClassConf?: Readonly<Record<number, number>>; toggleClass: (c: number) => void;
}) {
  return (
    <>
      {!props.result ? (
        <p class="hint">Per-class counts; each row shows or hides its class.</p>
      ) : props.counts.length === 0 ? (
        <p class="hint">{props.pred?.boxes.length ? 'Nothing above the confidence threshold.' : 'The model found nothing in this image.'}</p>
      ) : (
        <ul class="counts" aria-label="Detected classes">
          <For each={props.counts} key={(e) => e[0]}>
            {(e) => {
              const c = () => e()[0], n = () => e()[1], off = () => props.hidden.has(c());
              const name = () => props.classes[c()] ?? `class ${c()}`, customConf = () => props.perClassConf?.[c()];
              return (
                <li>
                  <button type="button" class:off={off()} aria-pressed={!off()} onclick={() => props.toggleClass(c())} aria-label={`Show ${name()}, ${n()} found`}>
                    <span class="vis" aria-hidden="true">{off() ? <EyeOff size={14} strokeWidth={1.75} /> : <Eye size={14} strokeWidth={1.75} />}</span>
                    <Swatch color={classColor(c())} />
                    <span class="c-name truncate">{name()}</span>
                    {customConf() !== undefined ? <span class="c-conf num" title={`Custom confidence threshold ${formatConfThreshold(customConf()!)}`} data-class-conf-override={c()}>≥{formatConfThreshold(customConf()!)}</span> : null}
                    <span class="c-bar" aria-hidden="true"><span style:transform={`scaleX(${n() / props.maxCount})`} style:background={classColor(c())}></span></span>
                    <span class="c-n num">{n()}</span>
                  </button>
                </li>
              );
            }}
          </For>
        </ul>
      )}
    </>
  );
}

export default function ResultsPanel(props: {
  result: { boxes: Det[]; ms: number } | null; tab?: 'detections' | 'classes' | 'json'; rail?: boolean;
  classCount?: number; classList?: () => JSX.Element; showAllButton?: () => JSX.Element; onShowAll?: () => void;
  rows: { b: Det; i: number }[]; predicting: boolean; unsyncedPreview?: 'ready' | 'loading' | 'error' | null;
  notice: 'file' | 'error' | null; json: unknown; pred: Prediction | null; conf?: number; maxDet?: number;
  hasPerClassOverrides?: boolean; onResetPerClass?: () => void; hidden: Set<number>; tbody?: HTMLTableSectionElement | undefined;
  tabRow: number | null; activeIdx: number | null; selectedIdx: number | null; hover?: Det | null; picked?: Det | null;
  onHover?: (b: Det | null) => void; onPick?: (b: Det | null) => void; onrowkey: (e: KeyboardEvent, k: number) => void;
}) {
  const tab = bindable(props, 'tab', 'detections'), conf = bindable(props, 'conf', 0);
  const tbody = bindable(props, 'tbody') as Signal<HTMLTableSectionElement | undefined>;
  const hover = bindable(props, 'hover'), picked = bindable(props, 'picked');
  const setHover = (b: Det | null) => { hover.set(b); props.onHover?.(b); };
  const setPicked = (b: Det | null) => { picked.set(b); props.onPick?.(b); };
  const view = () => (!props.rail && tab.get() === 'classes' ? 'detections' : tab.get());
  effect(() => { if (!props.rail && tab.get() === 'classes') tab.set('detections'); });

  const sel = () => (props.selectedIdx === null ? null : (props.rows.find((r) => r.i === props.selectedIdx)?.b ?? null));
  const summary = computed(() => (props.result ? confidenceSummary(props.rows) : null));
  const copied = signal(false), copyStatus = signal('');
  let copyReset: ReturnType<typeof setTimeout> | undefined, copySeq = 0, alive = true;
  onCleanup(() => { alive = false; clearTimeout(copyReset); });
  effect(() => { void props.json; copySeq++; clearTimeout(copyReset); copied.set(false); copyStatus.set(''); });

  async function copyDetectionsJson() {
    const payload = props.json;
    if (!payload) return;
    const seq = ++copySeq, p = payload as { mode?: unknown; boxes?: unknown }, isCompare = p.mode === 'compare';
    const count = Array.isArray(p.boxes) ? p.boxes.length : (props.result?.boxes.length ?? 0);
    copyStatus.set('');
    try {
      await navigator.clipboard.writeText(jsonText(payload));
      if (!alive || seq !== copySeq) return;
      copied.set(true); copyStatus.set(isCompare ? 'Copied Model A/B comparison as JSON' : `Copied ${count} ${count === 1 ? 'detection' : 'detections'} as JSON`);
      clearTimeout(copyReset); copyReset = setTimeout(() => { if (alive && seq === copySeq) { copied.set(false); copyStatus.set(''); } }, 1600);
    } catch {
      if (!alive || seq !== copySeq) return;
      copyStatus.set('Could not copy detections JSON'); toast.info('Copy failed', 'Your browser blocked clipboard access.');
    }
  }

  const hiddenAtConf = computed(() => props.result?.boxes.length ?? 0);
  const hasVisibleCandidates = computed(() => !props.hidden.size || !!props.pred?.boxes.some((b) => !props.hidden.has(b.class)));
  const canLower = computed(() => conf.get() > 0.05 && hasVisibleCandidates.get() && (props.maxDet === undefined || hiddenAtConf.get() < props.maxDet));
  const canShowAll = computed(() => !!props.onShowAll && (hiddenAtConf.get() > 0 || (props.hidden.size > 0 && !hasVisibleCandidates.get())));
  const canResetPerClass = computed(() => !!props.hasPerClassOverrides && !!props.onResetPerClass && hiddenAtConf.get() === 0);
  const emptyMessage = computed(() => {
    const n = hiddenAtConf.get();
    if (n > 0) return `${n === 1 ? '1 detection is' : `${n} detections are`} hidden by the class filter.`;
    if (props.hidden.size > 0 && !hasVisibleCandidates.get()) return `No detections at conf ≥ ${conf.get().toFixed(2)} — every detected class is hidden.`;
    const suffix = props.hidden.size ? ' in the visible classes' : '';
    return props.hasPerClassOverrides ? `No detections above the active per-class thresholds (global ≥ ${conf.get().toFixed(2)})${suffix}.` : `No detections at conf ≥ ${conf.get().toFixed(2)}${suffix}.`;
  });

  const placeholderText = () =>
    props.predicting ? 'Running inference…'
      : props.unsyncedPreview === 'ready' ? 'Preview frame not yet detected — click Detect frame.'
        : props.unsyncedPreview === 'loading' ? 'Preview frame not yet detected.'
          : props.unsyncedPreview === 'error' ? 'Video unavailable — could not decode this clip.'
            : props.notice === 'error' ? 'No detections: the last prediction failed.'
              : 'Detections appear here once you run the model on an image.';

  return (
    <div class="results" class:rail={!!props.rail}>
      <Dynamic component={props.rail ? Bare : Panel} pad="none">
        <div class="tabs-row">
          <Tabs label="Result views" idPrefix="pg" bind:value={tab} tabs={[
            { value: 'detections', label: 'Detections', meta: props.result ? String(props.rows.length) : undefined },
            ...(props.rail ? [{ value: 'classes' as const, label: 'Classes', meta: props.result ? String(props.classCount ?? 0) : undefined }] : []),
            { value: 'json', label: 'JSON' },
          ]} />
          {props.json ? (
            <span class="copy-json" use:tooltip={copied.get() ? 'Copied detections JSON' : 'Copy detections JSON'}>
              {props.rail
                ? <Button size="sm" variant="ghost" icon={copied.get() ? Check : Copy} aria-label={copied.get() ? 'Copied detections JSON' : 'Copy detections JSON'} onclick={copyDetectionsJson} />
                : <Button size="sm" variant="ghost" icon={copied.get() ? Check : Copy} onclick={copyDetectionsJson}>{copied.get() ? 'Copied' : 'Copy JSON'}</Button>}
            </span>
          ) : null}
        </div>
        <span class="sr-only" role="status" aria-live="polite">{copyStatus.get()}</span>
        <div id="pg-panel" role="tabpanel" aria-labelledby={`pg-${view()}`}>
          {view() === 'json' && props.json ? (
            <div class="json-wrap"><JsonView value={props.json} label="Prediction as JSON" /></div>
          ) : !props.result ? (
            <p class="placeholder">{placeholderText()}</p>
          ) : view() === 'json' ? (
            <p class="placeholder">{props.predicting ? 'Running inference…' : 'JSON output appears here once the current frame is detected.'}</p>
          ) : view() === 'classes' ? (
            <div class="classes-tab">{props.showAllButton ? <div class="show-all">{props.showAllButton}</div> : null}{props.classList?.()}</div>
          ) : !props.pred?.boxes.length ? (
            <p class="placeholder">The model found nothing in this image, even at conf ≥ {FETCH.conf}.</p>
          ) : props.rows.length === 0 ? (
            <p class="placeholder">
              {emptyMessage.get()}{' '}
              {canShowAll.get() ? <button type="button" class="inline" onclick={props.onShowAll}>Show all classes</button> : null}
              {canShowAll.get() && (canResetPerClass.get() || canLower.get()) ? ' · ' : null}
              {canResetPerClass.get() ? <button type="button" class="inline" onclick={props.onResetPerClass}>Reset per-class thresholds</button> : null}
              {canResetPerClass.get() && canLower.get() ? ' · ' : null}
              {canLower.get() ? <button type="button" class="inline" onclick={() => conf.set(Math.max(0.01, +(conf.get() / 2).toFixed(2)))}>Lower the threshold</button> : null}
            </p>
          ) : (
            <>
              {summary.get() ? (
                <div class="conf-summary num" role="group" aria-label={`Confidence distribution for ${summary.get()!.count} ${summary.get()!.count === 1 ? 'detection' : 'detections'}: median ${score(summary.get()!.median)}, range ${score(summary.get()!.min)} to ${score(summary.get()!.max)}, ${summary.get()!.high} high, ${summary.get()!.mid} medium, ${summary.get()!.low} low`}>
                  <div class="conf-meta">
                    <span class="conf-count"><b>{summary.get()!.count}</b> {summary.get()!.count === 1 ? 'detection' : 'detections'}</span>
                    <span class="conf-range">med <b>{score(summary.get()!.median)}</b><span class="sep" aria-hidden="true">·</span>{score(summary.get()!.min)}–{score(summary.get()!.max)}</span>
                  </div>
                  <div class="conf-bar" title={`High (≥0.75): ${summary.get()!.high} · Mid (0.50–0.74): ${summary.get()!.mid} · Low (<0.50): ${summary.get()!.low}`} aria-hidden="true">
                    {summary.get()!.high > 0 ? <span class="seg-high" style={{ flexGrow: summary.get()!.high }}></span> : null}
                    {summary.get()!.mid > 0 ? <span class="seg-mid" style={{ flexGrow: summary.get()!.mid }}></span> : null}
                    {summary.get()!.low > 0 ? <span class="seg-low" style={{ flexGrow: summary.get()!.low }}></span> : null}
                  </div>
                  <div class="conf-buckets">
                    <span class="bucket"><span class="dot high" aria-hidden="true"></span>≥0.75 <b>{summary.get()!.high}</b></span>
                    <span class="bucket"><span class="dot mid" aria-hidden="true"></span>0.50–0.74 <b>{summary.get()!.mid}</b></span>
                    <span class="bucket"><span class="dot low" aria-hidden="true"></span>&lt;0.50 <b>{summary.get()!.low}</b></span>
                  </div>
                </div>
              ) : null}
              <div class="scroll">
                <table class="table dense">
                  <thead>
                    <tr>
                      {props.rail ? null : <th scope="col" class="r idx">#</th>}
                      <th scope="col">Class</th>
                      {props.rail ? <th scope="col" class="r">Size (px)</th> : null}
                      <th scope="col" class:r={!!props.rail}>{props.rail ? 'Confidence' : 'Score'}</th>
                      {props.rail ? null : (
                        <>
                          <th scope="col" class="r hide-sm coord" title="Box left edge, in image pixels">x1</th>
                          <th scope="col" class="r hide-sm coord" title="Box top edge, in image pixels">y1</th>
                          <th scope="col" class="r hide-sm coord" title="Box right edge, in image pixels">x2</th>
                          <th scope="col" class="r hide-sm coord" title="Box bottom edge, in image pixels">y2</th>
                          <th scope="col" class="r">Size (px)</th>
                        </>
                      )}
                    </tr>
                  </thead>
                  <tbody ref={tbody}>
                    <For each={props.rows} key={(r) => r.i}>
                      {(r, k) => {
                        const b = () => r().b, i = () => r().i;
                        return (
                          <tr
                            data-det={i()} tabindex={i() === props.tabRow ? 0 : -1} class:hot={props.activeIdx === i()} class:on={props.selectedIdx === i()}
                            aria-selected={props.selectedIdx === i() ? 'true' : undefined}
                            aria-label={`${b().track_id !== undefined ? `track #${b().track_id}, ` : ''}${b().name}, score ${score(b().score)}, ${px(b().x2 - b().x1)} by ${px(b().y2 - b().y1)} pixels`}
                            onpointerenter={(e) => { if (e.pointerType !== 'touch') setHover(b()); }} onpointerleave={() => setHover(null)}
                            onfocus={() => setPicked(b())} onclick={() => setPicked(b())} onkeydown={(e) => props.onrowkey(e, k())}
                          >
                            {props.rail ? null : <td class="r idx faint">{i() + 1}</td>}
                            <td class="lead"><span class="cls"><Swatch color={classColor(b().class)} />{b().track_id !== undefined ? <span class="track-id mono">#{b().track_id}</span> : null}<span class="truncate">{b().name}</span></span></td>
                            {props.rail ? <td class="r muted">{px(b().x2 - b().x1)}×{px(b().y2 - b().y1)}</td> : null}
                            <td class:r={!!props.rail}><span class="score"><span class="s-track" aria-hidden="true"><span style:transform={`scaleX(${b().score})`}></span></span><span class="num">{score(b().score)}</span></span></td>
                            {props.rail ? null : (
                              <>
                                <td class="r muted hide-sm coord">{px(b().x1)}</td><td class="r muted hide-sm coord">{px(b().y1)}</td>
                                <td class="r muted hide-sm coord">{px(b().x2)}</td><td class="r muted hide-sm coord">{px(b().y2)}</td>
                                <td class="r muted">{px(b().x2 - b().x1)}×{px(b().y2 - b().y1)}</td>
                              </>
                            )}
                          </tr>
                        );
                      }}
                    </For>
                  </tbody>
                </table>
                {props.rail ? (
                  <p class="sel-line num" aria-live="polite">
                    {sel() ? <><span class="faint">Box</span> x1 {px(sel()!.x1)} · y1 {px(sel()!.y1)} · x2 {px(sel()!.x2)} · y2 {px(sel()!.y2)}</> : <span class="faint">Select a box for its coordinates</span>}
                  </p>
                ) : null}
              </div>
            </>
          )}
        </div>
      </Dynamic>
    </div>
  );
}

css`
  .tabs-row { display: flex; align-items: center; gap: var(--space-2); padding: 0 var(--space-3) 0 var(--space-4); border-bottom: 1px solid var(--line-subtle); }
  .tabs-row :global(.tabs) { flex: 1; border-bottom: 0; }
  .tabs-row :global(.tabs button::after) { bottom: 0; }
  .copy-json { display: inline-flex; flex-shrink: 0; }
  .conf-summary { display: grid; gap: 6px; padding: var(--space-2) var(--space-4); border-bottom: 1px solid var(--line-subtle); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .conf-meta { display: flex; align-items: baseline; justify-content: space-between; gap: var(--space-2); flex-wrap: wrap; }
  .conf-summary b { color: var(--text-primary); font-weight: var(--weight-medium); }
  .conf-range, .bucket { display: inline-flex; align-items: center; gap: var(--space-1); }
  .conf-range .sep { color: var(--text-tertiary); }
  .conf-bar { display: flex; gap: 2px; height: 4px; border-radius: var(--radius-full); overflow: hidden; background: var(--bg-active); }
  .seg-high, .dot.high { background: var(--success-solid); }
  .seg-mid, .dot.mid { background: var(--warning-solid); }
  .seg-low, .dot.low { background: var(--danger-solid); }
  .conf-buckets { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-3); color: var(--text-tertiary); }
  .dot { width: 6px; height: 6px; border-radius: var(--radius-full); flex-shrink: 0; }
  .placeholder { padding: var(--space-4); color: var(--text-tertiary); }
  .inline { color: var(--text-primary); font-weight: var(--weight-medium); }
  .inline:hover { text-decoration: underline; text-underline-offset: 3px; }
  .json-wrap { padding: var(--space-3); }
  .scroll { overflow: auto; max-height: 420px; }
  .scroll thead th { position: sticky; top: 0; background: var(--bg-panel); z-index: 1; }
  .idx { width: 40px; }
  .table .coord + .coord { padding-left: var(--space-2); }
  .table .coord { font-variant-numeric: tabular-nums; }
  tbody tr { transition: background-color var(--dur-fast) var(--ease-standard); cursor: pointer; }
  @media (hover: hover) { tbody tr:hover:not(.on), tbody tr.hot:not(.on) { background: var(--bg-hover); } }
  .cls { display: flex; align-items: center; gap: var(--space-2); max-width: 180px; }
  .track-id { flex-shrink: 0; font-size: var(--type-sm-size); font-variant-numeric: tabular-nums; color: var(--text-secondary); }
  .score { display: inline-flex; align-items: center; gap: var(--space-2); }
  .s-track, .c-bar { position: relative; height: 4px; border-radius: var(--radius-full); background: var(--bg-active); overflow: hidden; }
  .s-track { width: 72px; }
  .c-bar { width: 64px; }
  .s-track span, .c-bar span { position: absolute; inset: 0; transform-origin: left; border-radius: inherit; }
  .s-track span { background: var(--text-tertiary); transition: background-color var(--dur-fast) var(--ease-standard); }
  tbody tr:hover .s-track span, tbody tr.hot .s-track span, tbody tr.on .s-track span { background: var(--text-primary); }
  .rail .scroll { max-height: none; overflow: visible; }
  .rail .scroll thead th { position: static; }
  .rail .s-track { width: 48px; }
  .rail .cls { max-width: 112px; }
  .sel-line { padding: var(--space-2) var(--space-4) 0; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .classes-tab { display: grid; gap: var(--space-2); padding: var(--space-3) var(--space-4) 0; }
  .show-all { display: flex; justify-content: flex-end; }
  .show-all:empty { display: none; }
  :global([data-theme='light']) .c-bar span { box-shadow: inset 0 0 0 1px #0a0e1433; }
  .hint { color: var(--text-tertiary); font-size: var(--type-sm-size); }
  .counts { display: grid; margin: 0 calc(-1 * var(--space-2)); }
  .counts button { display: flex; align-items: center; gap: var(--space-2); width: 100%; height: 28px; padding: 0 var(--space-2); border-radius: var(--radius-sm); transition: background-color var(--dur-fast) var(--ease-standard), opacity var(--dur-fast) var(--ease-standard); }
  .counts button:hover { background: var(--bg-hover); }
  .counts button.off { opacity: 0.4; }
  .vis { display: flex; flex: none; color: var(--text-secondary); }
  .off .vis { color: var(--text-tertiary); }
  .counts button.off .c-name { text-decoration: line-through; }
  .counts button:focus-visible { outline-offset: -2px; }
  .c-name { flex: 1; min-width: 0; text-align: left; }
  .c-conf { flex: none; padding: 0 var(--space-1); border-radius: var(--radius-sm); background: var(--accent-muted); color: var(--accent-text); font-size: var(--type-sm-size); font-variant-numeric: tabular-nums; }
  .c-n { min-width: 24px; text-align: right; font-size: var(--type-sm-size); }
  @media (pointer: coarse) { .table.dense td, .counts button { height: 44px; } }
  @media (max-width: 1023px) { .results { order: 3; } }
  .json { position: relative; min-width: 0; border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-subtle); overflow: hidden; }
  .copy { position: absolute; top: var(--space-2); right: var(--space-2); z-index: 1; display: flex; align-items: center; gap: var(--space-1); }
  .tip { display: inline-flex; }
  .json pre { --fade-l: 0px; --fade-r: 0px; --fade-b: 0px; --fade-l-end: #000; --fade-r-end: #000; margin: 0; max-height: 420px; overflow: auto; padding: var(--space-3) var(--space-4); padding-right: 132px; /* grid-ok: room for the Download and Copy buttons */ font-family: var(--font-mono); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); tab-size: 2; white-space: pre; }
  .json :global(.ln) { display: block; }
  .json pre:global([data-more-x-start]) { --fade-l: 24px; --fade-l-end: transparent; }
  .json pre:global([data-more-x]) { --fade-r: 32px; --fade-r-end: transparent; }
  .json pre:global([data-more-y]) { --fade-b: 32px; mask-image: linear-gradient(#000 calc(100% - var(--fade-b)), transparent); }
  .json pre:global([data-more-x]), .json pre:global([data-more-x-start]) { mask-image: linear-gradient(90deg, var(--fade-l-end), #000 var(--fade-l), #000 calc(100% - var(--fade-r)), var(--fade-r-end)); }
  .json pre:global([data-more-y][data-more-x]), .json pre:global([data-more-y][data-more-x-start]) { mask-image: linear-gradient(#000 calc(100% - var(--fade-b)), transparent), linear-gradient(90deg, var(--fade-l-end), #000 var(--fade-l), #000 calc(100% - var(--fade-r)), var(--fade-r-end)); mask-composite: intersect; }
  @media (max-width: 1023px) { .json pre { white-space: pre-wrap; overflow-wrap: anywhere; } .json :global(.ln) { padding-left: calc(var(--ind) + 4ch); text-indent: calc(-1 * (var(--ind) + 4ch)); } }
  .json pre:focus-visible { outline-offset: -2px; }
  .json :global(.key) { color: var(--text-primary); } .json :global(.str) { color: var(--chart-text-2); }
  .json :global(.num) { color: var(--chart-text-4); } .json :global(.lit) { color: var(--chart-text-3); } .json :global(.punct) { color: var(--text-tertiary); }
`;
