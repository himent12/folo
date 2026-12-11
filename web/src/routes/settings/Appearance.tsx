/** Settings › Appearance: theme mode, per-mode theme selects (with overflow readout), and custom JSON theme import/removal. */
import CircleAlert from '$icons/circle-alert';
import CircleCheck from '$icons/circle-check';
import Monitor from '$icons/monitor';
import Moon from '$icons/moon';
import Sun from '$icons/sun';
import Upload from '$icons/upload';
import { computed, css, effect, For, onCleanup, signal } from 'fw';
import { readThemeFile, type ImportResult, type Mode, type ParsedFile, type Theme } from '$lib/design/themes';
import { themes as builtins } from '$lib/design/tokens';
import { prefs, type ThemePref } from '$lib/prefs';
import Button from '$lib/ui/Button';
import Ident from '$lib/ui/Ident';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import type { IconType } from '$lib/ui/types';
import { Row } from './ConnectionPanel';

const MODES: { value: ThemePref; label: string; icon: IconType }[] = [
  { value: 'dark', label: 'Dark', icon: Moon }, { value: 'light', label: 'Light', icon: Sun }, { value: 'system', label: 'System', icon: Monitor },
];
const SLOT: Record<Mode, { name: string; desc: string }> = {
  dark: { name: 'Dark theme', desc: 'Used when the theme is Dark, or System while your system is dark.' },
  light: { name: 'Light theme', desc: 'Used when the theme is Light, or System while your system is light.' },
};

let canvas: CanvasRenderingContext2D | null | undefined;
function textWidth(text: string, font: string): number {
  if (canvas === undefined) canvas = document.createElement('canvas').getContext('2d');
  if (!canvas) return 0;
  canvas.font = font;
  return canvas.measureText(text).width;
}

/** Single-line summary of one theme import result. */
export const resultText = (r: ImportResult): string =>
  r.ok ? `${r.replaced ? 'Replaced' : 'Installed'} ${r.name} (${r.file})` : `${r.file}: ${r.error.replace(/^\(file\): /, '')}`;

const themeFacts = (t: Theme): string[] => [t.mode === 'dark' ? 'Dark' : 'Light', ...(t.base !== t.mode ? [`based on ${builtins[t.base].name}`] : [])];

/** Reads and validates picked theme files sequentially so memory holds at most one file at a time. */
export async function* readPicked(files: readonly File[]): AsyncGenerator<ParsedFile> { for (const f of files) yield await readThemeFile(f); }

let importing: Promise<unknown> = Promise.resolve();

/** Serializes theme import picks in selection order and installs validated themes. */
export function importPicked(files: readonly File[]): Promise<ImportResult[]> {
  const run = importing.then(async () => { const parsed: ParsedFile[] = []; for await (const r of readPicked(files)) parsed.push(r); return prefs.installThemes(parsed); });
  importing = run.catch(() => undefined);
  return run;
}

export default function Appearance() {
  const mode = signal<ThemePref>(prefs.theme), results = signal<ImportResult[]>([]);
  effect(() => mode.set(prefs.theme));
  let input: HTMLInputElement | undefined, importBtn: HTMLElement | undefined, themesList: HTMLUListElement | undefined, alive = true;
  onCleanup(() => (alive = false));

  async function imported() {
    const files = [...(input?.files ?? [])];
    if (input) input.value = '';
    if (!files.length) return;
    try { const next = await importPicked(files); if (alive) results.set(next); }
    catch (e) { if (alive) results.set(files.map((f) => ({ file: f.name, ok: false, error: `(file): couldn't import (${e instanceof Error ? e.message : String(e)})` }))); }
  }

  function removeCustom(id: string, index: number) {
    prefs.removeTheme(id);
    queueMicrotask(() => {
      if (!alive) return;
      const buttons = themesList?.isConnected ? [...themesList.querySelectorAll<HTMLButtonElement>('button')] : [];
      const next = buttons[Math.min(index, buttons.length - 1)] ?? importBtn?.querySelector<HTMLButtonElement>('button');
      if (next?.isConnected) next.focus({ preventScroll: true });
    });
  }

  const slot = (m: Mode) => {
    const id = `appearance-${m}`, value = signal(prefs.slotTheme(m).id), room = signal<{ px: number; font: string } | null>(null);
    effect(() => value.set(prefs.slotTheme(m).id));
    const options = computed(() => prefs.themesFor(m).map((t) => ({ value: t.id, label: t.name, title: t.description || undefined, group: t.custom ? 'Custom' : undefined })));
    const palette = computed(() => prefs.slotTheme(m).color);
    const pick = (v: string) => { if (v !== prefs.slotTheme(m).id) prefs.useTheme(v); };
    const measured = (node: HTMLElement) => {
      const measure = () => {
        const s = node.querySelector('select');
        if (!s) return;
        const cs = getComputedStyle(s), pad = (parseFloat(cs.paddingLeft) || 0) + (parseFloat(cs.paddingRight) || 0);
        room.set({ px: s.clientWidth - pad, font: `${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}` });
      };
      const ro = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(measure);
      ro?.observe(node); if (!ro) measure();
      const fonts = typeof document !== 'undefined' ? document.fonts : undefined;
      fonts?.addEventListener?.('loadingdone', measure);
      return { destroy: () => { ro?.disconnect(); fonts?.removeEventListener?.('loadingdone', measure); } };
    };
    const whole = computed(() => { const r = room.get(), name = options.get().find((o) => o.value === value.get())?.label; return r && name && textWidth(name, r.font) > r.px + 1 ? name : null; });
    return (
      <Row name={SLOT[m].name} for={id} desc={whole.get() ? <>{SLOT[m].desc} <span class="whole">Chosen: {whole.get()}</span></> : SLOT[m].desc} descId={`${id}-desc`}
        control={
          <span class="pick" use:measured>
            <span class="palette" aria-hidden="true" style:background-color={palette.get().bg.app}>
              <span style:background-color={palette.get().accent.solid}></span>
              <span style:background-color={palette.get().chart.series[0]}></span>
              <span style:background-color={palette.get().chart.series[1]}></span>
              <span style:background-color={palette.get().text.primary}></span>
            </span>
            <Select id={id} bind:value={value} options={options.get()} describedby={`${id}-desc`} onchange={pick} />
          </span>
        } />
    );
  };

  const custom = computed(() => prefs.installedThemes);

  return (
    <Panel title="Appearance" meta="saved in this browser" id="appearance" divided pad="none">
      <Row name="Theme" desc={prefs.theme === 'system' ? <>Follows your operating system, currently {prefs.resolvedTheme}.</> : 'Dark or light. The top bar and the command palette switch it too.'}
        control={<Segmented label="Theme" bind:value={mode} onchange={(v) => (prefs.theme = v)} options={MODES} />} />
      {slot('dark')}
      {slot('light')}
      <Row
        name="Custom themes"
        desc={<>Theme files (.json) you import, kept in this browser.</>}
        control={<span ref={(e) => (importBtn = e)}><input ref={(e) => (input = e)} type="file" accept=".json,application/json" multiple hidden onchange={() => void imported()} /><Button icon={Upload} onclick={() => input?.click()}>Import theme…</Button></span>}
        below={
          results.get().length || custom.get().length || prefs.themesUnsaved ? (
            <div class="custom">
              {prefs.themesUnsaved ? <p class="unsaved" role="status">Couldn't save to this browser's storage; your custom themes last until you close this tab.</p> : null}
              {results.get().length ? (
                <ul class="results" aria-label="Import results" aria-live="polite">
                  <For each={results.get()} key={(r) => `${r.file}\u0000${resultText(r)}`}>
                    {(r) => <li class="result" class:bad={!r().ok}>{r().ok ? <CircleCheck size={14} strokeWidth={1.75} aria-hidden="true" /> : <CircleAlert size={14} strokeWidth={1.75} aria-hidden="true" />}<span>{resultText(r())}</span></li>}
                  </For>
                </ul>
              ) : null}
              {custom.get().length ? (
                <ul class="themes" aria-label="Custom themes" ref={(e) => (themesList = e)}>
                  <For each={custom.get()} key={(t) => t.id}>
                    {(t, idx) => (
                      <li class="theme">
                        <div class="t-main">
                          <p class="t-name">{t().name}</p>
                          <p class="t-meta"><Meta>{themeFacts(t()).map((f) => <span>{f}</span>)}<span class="t-id"><Ident value={t().id} kind="id" /></span></Meta></p>
                        </div>
                        <Button size="sm" aria-label={`Remove ${t().name}`} onclick={() => removeCustom(t().id, idx())}>Remove</Button>
                      </li>
                    )}
                  </For>
                </ul>
              ) : null}
            </div>
          ) : undefined
        }
      />
    </Panel>
  );
}

css`
  .pick { display: flex; align-items: center; gap: var(--space-3); width: 288px; max-width: 100%; }
  .palette { display: flex; flex: none; align-items: center; gap: var(--space-1); height: var(--control-md); padding: 0 var(--space-2); border-radius: var(--radius-md); border: 1px solid var(--line-default); }
  .palette > span { height: 12px; width: 12px; border-radius: 50%; box-shadow: inset 0 0 0 1px var(--line-subtle); }
  .pick > :global(.select) { min-width: 0; flex: 1; }
  .whole { display: block; color: var(--text-primary); overflow-wrap: anywhere; }
  .custom { display: grid; gap: var(--space-2); padding-bottom: var(--space-2); }
  .unsaved { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .results { display: grid; gap: var(--space-1); }
  .result { display: flex; align-items: flex-start; gap: var(--space-2); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .result > :global(svg) { flex-shrink: 0; margin-top: 1px; color: var(--success-solid); }
  .result.bad { color: var(--danger-text); }
  .result.bad > :global(svg) { color: var(--danger-solid); }
  .result > span { min-width: 0; overflow-wrap: anywhere; }
  .themes { border: 1px solid var(--line-subtle); border-radius: var(--radius-md); }
  .theme { display: flex; align-items: center; justify-content: space-between; gap: var(--space-4); min-height: 48px; padding: var(--space-2) var(--space-3); }
  .theme + .theme { border-top: 1px solid var(--line-subtle); }
  .t-main { min-width: 0; display: grid; gap: 2px; }
  .t-name { color: var(--text-primary); overflow-wrap: anywhere; }
  .t-meta { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .t-meta .t-id { display: flex; white-space: normal; }
  .t-id > :global(.ident) { min-width: 0; overflow-wrap: anywhere; }
`;
