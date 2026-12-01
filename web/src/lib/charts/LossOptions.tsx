// Loss chart options control: EMA smoothing and linear/log y-scale in a desktop popover or phone modal sheet.
import ChevronDown from '$icons/chevron-down';
import Check from '$icons/check';
import { bindable, createUniqueId, css, effect, For, MediaQuery, signal, tick } from 'fw';
import Dialog from '$lib/ui/Dialog';
import { media } from '$lib/design/tokens';

export type Smoothing = '0' | '0.6' | '0.9' | '0.98';
export type Scale = 'lin' | 'log';

/** Default per-step loss EMA smoothing weight (~50 steps). */
export const DEFAULT_SMOOTHING: Smoothing = '0.98';

/** Trigger summary label, e.g. "EMA 0.98 · Log". */
export const lossSummary = (smoothing: Smoothing, scale: Scale): string =>
  `${smoothing === '0' ? 'Raw' : `EMA ${smoothing}`} · ${scale === 'log' ? 'Log' : 'Linear'}`;

export interface LossOptionsProps {
  smoothing: Smoothing;
  scale: Scale;
  logDisabled?: boolean;
  logNote?: string | null;
}

const SMOOTHING: { value: Smoothing; label: string }[] = [
  { value: '0', label: 'Raw' },
  { value: '0.6', label: 'EMA 0.6' },
  { value: '0.9', label: 'EMA 0.9' },
  { value: '0.98', label: 'EMA 0.98' },
];
const SCALE: { value: Scale; label: string }[] = [
  { value: 'log', label: 'Log' },
  { value: 'lin', label: 'Linear' },
];

/** Compact trigger button opening smoothing and y-scale radio groups (popover on desktop, modal Dialog on phones). */
export default function LossOptions(props: LossOptionsProps) {
  const smoothing = bindable(props, 'smoothing');
  const scale = bindable(props, 'scale');
  const uid = createUniqueId();
  const open = signal(false);
  let root!: HTMLElement;
  let trigger!: HTMLButtonElement;
  const sheetBody = signal<HTMLElement>();
  const phone = new MediaQuery(media.phone, false);

  async function show() {
    open.set(true);
    await tick();
    (phone.current ? sheetBody.peek() : root)?.querySelector<HTMLInputElement>('input:checked')?.focus();
  }
  function hide(refocus = true) {
    open.set(false);
    if (refocus) trigger?.focus();
  }
  function onkeydown(e: KeyboardEvent) {
    if (open.peek() && e.key === 'Escape') {
      e.preventDefault();
      e.stopPropagation();
      hide();
    }
  }
  function onfocusout(e: FocusEvent) {
    if (open.peek() && !phone.current && root && !root.contains(e.relatedTarget as Node | null)) hide(false);
  }
  effect(() => {
    if (!open.get() || phone.current) return;
    const away = (e: PointerEvent) => {
      if (root && !root.contains(e.target as Node)) hide(false);
    };
    document.addEventListener('pointerdown', away);
    return () => document.removeEventListener('pointerdown', away);
  });

  const effectiveScale = (): Scale => (props.logDisabled ? 'lin' : scale.get());
  const scaleNote = () => (props.logDisabled ? 'Log scale requires positive values (> 0).' : (props.logNote ?? null));

  const group = (name: string, legend: string, options: { value: string; label: string }[], value: () => string, set: (v: string) => void, isDisabled?: (v: string) => boolean, note?: () => string | null) => (
    <fieldset>
      <legend class="group-label">{legend}</legend>
      <For each={options} key={(o) => o.value}>
        {(o) => {
          const disabled = () => !!isDisabled?.(o().value);
          return (
            <label class="opt" class:on={value() === o().value} class:disabled={disabled()}>
              <input type="radio" name={`${uid}-${name}`} value={o().value} checked={value() === o().value} disabled={disabled()} onchange={() => set(o().value)} />
              {phone.current ? <span class="mark" aria-hidden="true"></span> : null}
              <span>{o().label}</span>
              {value() === o().value && !phone.current ? <Check size={14} aria-hidden="true" /> : null}
            </label>
          );
        }}
      </For>
      {note?.() ? <p class="scale-note">{note()}</p> : null}
    </fieldset>
  );

  const groups = () => (
    <>
      {group('smoothing', 'Smoothing', SMOOTHING, () => smoothing.get(), (v) => smoothing.set(v as Smoothing))}
      {group('scale', 'Y scale', SCALE, effectiveScale, (v) => scale.set(v as Scale), (v) => v === 'log' && !!props.logDisabled, scaleNote)}
    </>
  );

  return (
    <>
      <div class="lo" ref={(e) => (root = e)} onfocusout={onfocusout} onkeydown={onkeydown}>
        <button
          ref={(e) => (trigger = e)}
          type="button"
          class="trigger num"
          aria-haspopup="dialog"
          aria-expanded={open.get()}
          aria-controls={`${uid}-panel`}
          aria-label={`Loss view: ${lossSummary(smoothing.get(), effectiveScale())}`}
          onclick={() => (open.peek() ? hide() : show())}
        >
          <span>{lossSummary(smoothing.get(), effectiveScale())}</span>
          <ChevronDown size={14} strokeWidth={1.75} aria-hidden="true" />
        </button>
        {open.get() && !phone.current ? (
          <div class="panel" id={`${uid}-panel`} role="dialog" aria-label="Loss view" tabindex={-1}>
            {groups()}
          </div>
        ) : null}
      </div>
      {phone.current ? (
        <Dialog bind:open={open} title="Loss view" size="sm">
          <div class="sheet" id={`${uid}-panel`} ref={sheetBody}>{groups()}</div>
        </Dialog>
      ) : null}
    </>
  );
}

css`
  .lo { position: relative; display: inline-flex; }
  .trigger { display: inline-flex; align-items: center; gap: var(--space-1); height: var(--control-sm); padding: 0 6px 0 8px; border-radius: var(--radius-sm); background: var(--bg-raised); border: 1px solid var(--line-control); color: var(--text-primary); font-size: var(--type-sm-size); white-space: nowrap; transition: border-color var(--dur-fast) var(--ease-standard); }
  .trigger :global(svg) { color: var(--text-tertiary); }
  .trigger:hover { border-color: var(--text-tertiary); }
  .panel { position: absolute; top: calc(100% + 6px); right: 0; z-index: var(--z-overlay); display: grid; gap: var(--space-1); min-width: 176px; padding: var(--space-1); background: var(--bg-overlay); border: 1px solid var(--line-default); border-radius: var(--radius-lg); box-shadow: var(--shadow-md); animation: in var(--dur-fast) var(--ease-out); }
  fieldset { display: grid; border: 0; padding: 0; margin: 0; min-width: 0; }
  fieldset + fieldset legend { width: 100%; margin-top: var(--space-1); padding-top: var(--space-2); border-top: 1px solid var(--line-subtle); }
  legend { padding: var(--space-1) var(--space-3) var(--space-1); }
  .opt { position: relative; display: flex; align-items: center; gap: var(--space-2); height: 28px; padding: 0 var(--space-3); border-radius: var(--radius-md); color: var(--text-secondary); cursor: pointer; font-variant-numeric: tabular-nums; }
  .opt span { flex: 1; }
  .opt input { position: absolute; opacity: 0; width: 1px; height: 1px; margin: 0; }
  .opt:hover { background: var(--bg-hover); }
  .opt:has(input:focus-visible) { outline: 2px solid var(--focus); outline-offset: -2px; }
  .opt.on { color: var(--text-primary); }
  .opt.disabled { color: var(--text-disabled); cursor: not-allowed; }
  .opt.disabled:hover { background: transparent; }
  .scale-note { margin: 2px 0 var(--space-1); padding: 0 var(--space-3); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); max-width: 200px; }
  @media (pointer: coarse) {
    .trigger { height: 44px; }
    .opt { height: 44px; }
  }
  @keyframes in { from { opacity: 0; transform: translateY(-2px); } }
  .sheet { display: grid; gap: var(--space-1); margin: 0 calc(-1 * var(--space-3)); }
  .sheet .scale-note { max-width: none; }
  .opt .mark { flex: none; display: grid; place-items: center; width: 18px; height: 18px; border: 1.5px solid var(--line-strong); border-radius: 50%; }
  .opt.disabled .mark { border-color: var(--text-disabled); }
  .on .mark { border-color: var(--text-primary); }
  .on .mark::after { content: ''; width: 8px; height: 8px; border-radius: 50%; background: var(--text-primary); }
`;
