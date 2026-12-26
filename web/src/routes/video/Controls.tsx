// Shared controls and banners for the four steps of video active learning.
import CircleCheck from '$icons/circle-check';
import Info from '$icons/info';
import TriangleAlert from '$icons/triangle-alert';
import { computed, css, Dynamic, MediaQuery, splitProps, type Signal } from 'fw';
import { media } from '$lib/design/tokens';
import Button, { type ButtonProps } from '$lib/ui/Button';
import Field from '$lib/ui/Field';
import Gate from '$lib/ui/Gate';
import Input from '$lib/ui/Input';
import Select, { type SelectOption } from '$lib/ui/Select';
import type { IconType } from '$lib/ui/types';
import type { VideoWorkflowState } from './state';

/** Keep the visible reason, hover tooltip and accessible description in sync. */
export function StepAction(props: Omit<ButtonProps, 'disabled' | 'aria-describedby'> & {
  reason: string | null; compact?: boolean; showBusyReason?: boolean; summary?: () => JSX.Element;
}) {
  const [, button] = splitProps(props, ['reason', 'compact', 'showBusyReason', 'summary']);
  const explanation = () => (!props.loading || props.showBusyReason ? props.reason : null);
  return (
    <div class="action-row" class:compact={props.compact} class:with-summary={!!props.summary}>
      {props.summary ? (
        <div class="summary">
          {props.summary()}
          {explanation() ? <span class="why-text" data-gate-why>{explanation()}</span> : null}
        </div>
      ) : explanation() ? <p class="why-text" data-gate-why>{explanation()}</p> : null}
      <Gate reason={props.reason}>
        {(why) => <Button {...button} disabled={!!why()} aria-describedby={why()} />}
      </Gate>
    </div>
  );
}

/** Group related inputs, collapsing four or three columns to two on tablets and one on phones. */
export function Fields(props: { columns: 2 | 3 | 4; children: JSX.Element }) {
  return <div class="fields" class:three={props.columns === 3} class:four={props.columns === 4}>{props.children}</div>;
}

/** Pair a numeric control and its hint with the same field id. */
export function NumberField(props: {
  id: string; label: string; hint?: string; value: Signal<number>; disabled: boolean;
  min: number; max: number; step?: number; suffix?: string;
}) {
  return (
    <Field label={props.label} for={props.id} hint={props.hint}>
      <Input id={props.id} type="number" min={props.min} max={props.max} step={props.step} suffix={props.suffix} bind:value={props.value} disabled={props.disabled} />
    </Field>
  );
}

/** Bind a workflow selection and its label to one id. */
export function ChoiceField<T extends string>(props: {
  id: string; label: string; hint?: string; optional?: boolean; value: Signal<T>;
  options: SelectOption<T>[]; disabled: boolean; onchange?: (next: T) => void;
}) {
  const phone = new MediaQuery(media.phone, false);
  const options = computed(() => (phone.current ? props.options : props.options.map(({ short: _short, ...rest }) => rest)));
  return (
    <Field label={props.label} for={props.id} hint={props.hint} optional={props.optional}>
      <Select id={props.id} bind:value={props.value} options={options.get()} disabled={props.disabled} onchange={props.onchange} />
    </Field>
  );
}

/** Keep resource names and ids intact while adding context to disambiguate choices. */
export function resourceOptions<T extends { id: string; name: string }>(items: readonly T[] | undefined, detail: (item: T) => string) {
  return (items ?? []).map((item) => ({ value: item.id, label: `${item.name} (${detail(item)})`, short: item.name }));
}

/** Only the base checkpoint sets the initial image size, never the comparison candidate. */
export function checkpointPicker(models: VideoWorkflowState['models'], busy: Signal<boolean>) {
  const options = computed(() => resourceOptions(models.data, (m) => `${m.arch}, ${m.imgsz} px`));
  return (id: string, label: string, value: Signal<string>, imgsz?: Signal<number>) => (
    <ChoiceField
      id={id} label={label} value={value} options={options.get()} disabled={busy.get() || !options.get().length}
      onchange={(next) => {
        if (!imgsz) return;
        const model = models.data?.find((m) => m.id === next);
        if (model) imgsz.set(model.imgsz);
      }}
    />
  );
}

const icons = { info: Info, ok: CircleCheck, warn: TriangleAlert, danger: TriangleAlert };

/** Announce blocking errors as alerts and other updates as status messages, with optional structured title/actions. */
export function Banner(props: {
  tone: keyof typeof icons; icon?: IconType; spaced?: boolean; upload?: boolean;
  title?: string; actions?: () => JSX.Element; children?: JSX.Element;
}) {
  const [, attrs] = splitProps(props, ['tone', 'icon', 'spaced', 'upload', 'title', 'actions', 'children']);
  return (
    <div
      class={`banner ${props.tone}`} class:spaced={props.spaced} class:upload={props.upload}
      role={props.tone === 'danger' || (props.upload && props.tone === 'warn') ? 'alert' : 'status'} {...attrs}
    >
      <Dynamic component={props.icon ?? icons[props.tone]} size={16} aria-hidden="true" />
      {props.title || props.actions ? (
        <div class="b-body">
          {props.title ? <p class="b-title">{props.title}</p> : null}
          {props.children}
          {props.actions ? <div class="b-actions">{props.actions()}</div> : null}
        </div>
      ) : props.children}
    </div>
  );
}

css`
  .action-row { display: flex; align-items: center; justify-content: flex-end; flex-wrap: wrap; gap: var(--space-3); padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); }
  .compact { padding-top: var(--space-2); }
  .why-text { margin-right: auto; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .with-summary { justify-content: space-between; }
  .summary { display: grid; gap: var(--space-1); min-width: 0; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .summary :global(.ui-meta > span) { display: inline-flex; max-width: 100%; white-space: normal; overflow-wrap: anywhere; }
  .summary .why-text { margin-right: 0; color: var(--text-tertiary); }
  .fields { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-4); }
  .three { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .four { grid-template-columns: repeat(4, minmax(0, 1fr)); }
  @media (max-width: 1023px) { .three, .four { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 767px) { .fields { grid-template-columns: minmax(0, 1fr); } }
  .banner { display: flex; align-items: flex-start; gap: var(--space-3); padding: var(--space-3) var(--space-4); border-radius: var(--radius-md); border: 1px solid var(--line-panel); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-primary); }
  .banner > :global(svg) { flex-shrink: 0; margin-top: 2px; }
  .b-body { display: grid; gap: var(--space-1); min-width: 0; }
  .b-body :global(.ui-meta > span) { display: inline-flex; max-width: 100%; white-space: normal; overflow-wrap: anywhere; }
  .upload .b-body { gap: var(--space-2); }
  .b-title { font-weight: var(--weight-semibold); color: var(--text-primary); }
  .b-body :global(ul) { display: grid; gap: var(--space-1); color: var(--text-secondary); }
  .b-body :global(.b-sub) { color: var(--text-secondary); }
  .b-actions { display: flex; flex-wrap: wrap; gap: var(--space-2); padding-top: var(--space-1); }
  .b-actions :global(.btn) { max-width: 100%; height: auto; min-height: var(--h); padding-block: var(--space-0-5); line-height: var(--type-sm-line); white-space: normal; text-align: center; }
  .b-actions :global(.btn svg) { flex-shrink: 0; }
  .b-actions :global(.btn .label) { min-width: 0; }
  .spaced { margin-top: var(--space-3); }
  .upload { padding: var(--space-4); color: inherit; }
  .banner.info { background: var(--bg-raised); }
  .banner.info > :global(svg) { color: var(--info-text); }
  .banner.danger { background: var(--danger-muted); border-color: color-mix(in srgb, var(--danger-solid) 45%, var(--line-panel)); }
  .banner.danger > :global(svg) { color: var(--danger-text); }
  .banner.warn { background: var(--warning-muted); border-color: color-mix(in srgb, var(--warning-solid) 35%, var(--line-panel)); }
  .banner.warn.upload { border-color: color-mix(in srgb, var(--warning-solid) 45%, var(--line-panel)); }
  .banner.warn > :global(svg) { color: var(--warning-text); }
  .banner.ok { background: var(--success-muted); border-color: color-mix(in srgb, var(--success-solid) 40%, var(--line-panel)); }
  .banner.ok > :global(svg) { color: var(--success-text); }
`;
