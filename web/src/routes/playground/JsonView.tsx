/**
 * Compact syntax-tinted JSON formatter/tokenizer and viewer with Copy and Download actions.
 * Highlights are mounted via a DocumentFragment in one effect to avoid per-token reactive overhead.
 */
import Check from '$icons/check';
import Copy from '$icons/copy';
import Download from '$icons/download';
import { computed, css, defaults, effect, onCleanup, signal } from 'fw';
import Button from '$lib/ui/Button';
import { toast } from '$lib/ui/toast';
import { tooltip } from '$lib/ui/tooltip';

export type JsonToken = { t: 'key' | 'str' | 'num' | 'lit' | 'punct' | 'ws'; v: string };
export interface JsonLine { indent: number; tokens: JsonToken[] }

const COLON = ':\u00a0';
const isFlatObj = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v) && Object.values(v).every((x) => x === null || typeof x !== 'object');

function scalar(v: unknown, out: JsonToken[]) {
  if (typeof v === 'string') out.push({ t: 'str', v: JSON.stringify(v) });
  else if (typeof v === 'number') out.push({ t: 'num', v: Number.isFinite(v) ? String(v) : 'null' });
  else out.push({ t: 'lit', v: String(v) });
}

function emit(v: unknown, indent: string, out: JsonToken[]) {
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
    emit(x, inner, out);
    if (i < entries.length - 1) out.push({ t: 'punct', v: ',' });
    out.push({ t: 'ws', v: '\n' });
  });
  out.push({ t: 'ws', v: indent }, { t: 'punct', v: close });
}

export function jsonTokens(v: unknown): JsonToken[] { const out: JsonToken[] = []; emit(v, '', out); return out; }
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

export default function JsonView(props: { value: unknown; label?: string; filename?: string }) {
  const p = defaults(props, { label: 'JSON', filename: 'prediction.json' });
  const lines = computed(() => jsonLines(jsonTokens(p.value)));
  const copied = signal(false), preEl = signal<HTMLPreElement | undefined>(undefined), codeEl = signal<HTMLElement | undefined>(undefined);
  let reset: ReturnType<typeof setTimeout> | undefined, alive = true;
  onCleanup(() => { alive = false; clearTimeout(reset); });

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
    try {
      await navigator.clipboard.writeText(jsonText(p.value));
      if (!alive) return;
      copied.set(true); clearTimeout(reset); reset = setTimeout(() => copied.set(false), 1600);
    } catch { if (alive) toast.info('Copy failed', 'Your browser blocked clipboard access.'); }
  }

  function download() {
    let url: string | undefined, a: HTMLAnchorElement | undefined;
    try {
      url = URL.createObjectURL(new Blob([jsonText(p.value)], { type: 'application/json' }));
      a = document.createElement('a'); a.href = url; a.download = p.filename; a.style.display = 'none';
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

css`
  .json { position: relative; min-width: 0; border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-subtle); overflow: hidden; }
  .copy { position: absolute; top: var(--space-2); right: var(--space-2); z-index: 1; display: flex; align-items: center; gap: var(--space-1); }
  .tip { display: inline-flex; }
  pre {
    --fade-l: 0px; --fade-r: 0px; --fade-b: 0px; --fade-l-end: #000; --fade-r-end: #000;
    margin: 0; max-height: 420px; overflow: auto; padding: var(--space-3) var(--space-4);
    padding-right: 132px; /* grid-ok: room for the Download and Copy buttons */
    font-family: var(--font-mono); font-size: var(--type-sm-size); line-height: var(--type-sm-line);
    color: var(--text-secondary); tab-size: 2; white-space: pre;
  }
  .json :global(.ln) { display: block; }
  pre:global([data-more-x-start]) { --fade-l: 24px; --fade-l-end: transparent; }
  pre:global([data-more-x]) { --fade-r: 32px; --fade-r-end: transparent; }
  pre:global([data-more-y]) { --fade-b: 32px; mask-image: linear-gradient(#000 calc(100% - var(--fade-b)), transparent); }
  pre:global([data-more-x]), pre:global([data-more-x-start]) {
    mask-image: linear-gradient(90deg, var(--fade-l-end), #000 var(--fade-l), #000 calc(100% - var(--fade-r)), var(--fade-r-end));
  }
  pre:global([data-more-y][data-more-x]), pre:global([data-more-y][data-more-x-start]) {
    mask-image: linear-gradient(#000 calc(100% - var(--fade-b)), transparent), linear-gradient(90deg, var(--fade-l-end), #000 var(--fade-l), #000 calc(100% - var(--fade-r)), var(--fade-r-end));
    mask-composite: intersect;
  }
  @media (max-width: 1023px) {
    pre { white-space: pre-wrap; overflow-wrap: anywhere; }
    .json :global(.ln) { padding-left: calc(var(--ind) + 4ch); text-indent: calc(-1 * (var(--ind) + 4ch)); }
  }
  pre:focus-visible { outline-offset: -2px; }
  .json :global(.key) { color: var(--text-primary); }
  .json :global(.str) { color: var(--chart-text-2); }
  .json :global(.num) { color: var(--chart-text-4); }
  .json :global(.lit) { color: var(--chart-text-3); }
  .json :global(.punct) { color: var(--text-tertiary); }
`;
