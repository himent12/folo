/** Video provenance formatting helpers, compact tile `<ProvenanceBadge>`, and editor `<ProvenancePanel>`. */
import { computed, css, For } from 'fw';
import type { LabelImage, LabelImageProvenance, LabelSelectionReason, Split } from '$lib/api/types';
import { count, num } from '$lib/format';
import Badge from '$lib/ui/Badge';
import Ident from '$lib/ui/Ident';
import type { Density } from '$lib/ui/TileGrid';

type BadgeTone = 'neutral' | 'accent' | 'success' | 'warning' | 'danger' | 'info' | 'outline';

export const STANDARD_REASONS: readonly LabelSelectionReason[] = ['uncertain', 'disappeared', 'disagreement', 'empty_frame', 'representative_holdout'];
const REASON_LABELS: Record<string, string> = { uncertain: 'Uncertain', disappeared: 'Disappeared', disagreement: 'Disagreement', empty_frame: 'Empty frame', representative_holdout: 'Untouched test' };
const REASON_TONES: Record<string, BadgeTone> = { uncertain: 'warning', disappeared: 'danger', disagreement: 'info', representative_holdout: 'info' };
const SPLIT_LABELS: Record<Split, string> = { train: 'Train', val: 'Val', test: 'Untouched test' };
const SPLIT_TONES: Record<Split, BadgeTone> = { test: 'info', val: 'outline', train: 'neutral' };
const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const cmpAscii = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0);

/** Formats a video timestamp in milliseconds as `MM:SS.s` (or `HH:MM:SS.s` at 1 hour and above). */
export function formatTimestampMs(ms: number): string {
  const totalTenths = Math.round((Number.isFinite(ms) && ms > 0 ? ms : 0) / 100);
  const totalSec = Math.floor(totalTenths / 10), totalMin = Math.floor(totalSec / 60), hrs = Math.floor(totalMin / 60);
  const mm = String(totalMin % 60).padStart(2, '0'), ss = String(totalSec % 60).padStart(2, '0');
  return hrs > 0 ? `${String(hrs).padStart(2, '0')}:${mm}:${ss}.${totalTenths % 10}` : `${mm}:${ss}.${totalTenths % 10}`;
}

/** Human-readable label for a video selection reason, including graceful formatting for custom server tags. */
export function reasonLabel(reason: string): string {
  const trimmed = reason.trim();
  if (!trimmed) return 'Selected';
  const key = trimmed.toLowerCase();
  if (Object.hasOwn(REASON_LABELS, key)) return REASON_LABELS[key]!;
  const words = trimmed.replace(/[_-]+/g, ' ').replace(/\s+/g, ' ').trim();
  return words ? words[0]!.toUpperCase() + words.slice(1) : 'Selected';
}

/** Human-readable label for a dataset split role (`train`, `val`, or `test`). */
export const splitHintLabel = (split: Split): string => SPLIT_LABELS[split];
/** Whether any image in the labeling job carries video provenance metadata. */
export const hasVideoProvenance = (images: readonly LabelImage[]): boolean => images.some((img) => Boolean(img.provenance));
/** Whether any image in the labeling job has model-proposed labels (`source === 'model'`). */
export const hasModelProposals = (images: readonly LabelImage[]): boolean => images.some((img) => img.source === 'model');

/** Sorted distinct non-empty clip names present across provenance-bearing images. */
export const distinctClips = (images: readonly LabelImage[]): string[] =>
  [...new Set(images.map((i) => i.provenance?.clip?.trim()).filter((c): c is string => Boolean(c)))].sort(cmpAscii);

/** Custom server selection reason tags not in `STANDARD_REASONS`, sorted deterministically. */
export function extraReasons(images: readonly LabelImage[]): string[] {
  const standard = new Set<string>(STANDARD_REASONS), extra = new Set<string>();
  for (const img of images) for (const r of img.provenance?.reasons ?? []) { const t = r.trim(); if (t && !standard.has(t)) extra.add(t); }
  return [...extra].sort(cmpAscii);
}

const reasonTone = (reason: string): BadgeTone => {
  const key = reason.trim().toLowerCase();
  return Object.hasOwn(REASON_TONES, key) ? REASON_TONES[key]! : 'neutral';
};
const normalizedReasons = (reasons: readonly string[] | undefined): string[] =>
  [...new Set((reasons ?? []).map((r) => r.trim()).filter(Boolean))];
const modelRef = (name?: string | null, id?: string | null) => {
  const value = name?.trim() || id?.trim() || null;
  return value ? { value, title: name && id && name !== id ? id : undefined } : null;
};

export interface ProvenanceBadgeProps { provenance: LabelImageProvenance; density?: Density; }

/** Compact thumbnail overlay strip showing clip, timestamp, split role chip, and top reason chips. */
export function ProvenanceBadge(props: ProvenanceBadgeProps) {
  const splitLabel = computed(() => (props.provenance.split_hint ? splitHintLabel(props.provenance.split_hint) : null));
  const filteredReasons = computed(() => normalizedReasons(props.provenance.reasons).filter((r) => !splitLabel.get() || reasonLabel(r) !== splitLabel.get()));
  const shownReasons = computed(() => filteredReasons.get().slice(0, (props.density ?? 'm') === 's' ? 1 : 2));
  const overflow = computed(() => Math.max(0, filteredReasons.get().length - shownReasons.get().length));

  return (
    <span class="prov-badge" data-provenance-badge>
      <span class="prov-row">
        <span class="prov-clip mono truncate" title={props.provenance.clip}>{props.provenance.clip}</span>
        {isNum(props.provenance.timestamp_ms) ? <span class="prov-ts num">{formatTimestampMs(props.provenance.timestamp_ms)}</span> : null}
      </span>
      {props.provenance.split_hint || shownReasons.get().length ? (
        <span class="prov-chips">
          {props.provenance.split_hint ? <span class={`pchip split-${props.provenance.split_hint}`} data-split-hint={props.provenance.split_hint}>{splitLabel.get()}</span> : null}
          <For each={shownReasons.get()}>{(r) => <span class={`pchip tone-${reasonTone(r())}`} data-reason={r()}>{reasonLabel(r())}</span>}</For>
          {overflow.get() > 0 ? <span class="pchip tone-neutral num">+{overflow.get()}</span> : null}
        </span>
      ) : null}
    </span>
  );
}

export interface ProvenancePanelProps { provenance: LabelImageProvenance; boxCount: number; }

/** Editor inspector card showing clip, timestamp/frame, detector models, reasons, detail, priority, split role, and proposal count. */
export function ProvenancePanel(props: ProvenancePanelProps) {
  const hasTs = computed(() => isNum(props.provenance.timestamp_ms)), hasFrame = computed(() => isNum(props.provenance.frame_index));
  const reasons = computed(() => normalizedReasons(props.provenance.reasons));
  const primary = computed(() => modelRef(props.provenance.model_name, props.provenance.model_id));
  const compare = computed(() => modelRef(props.provenance.compare_model_name, props.provenance.compare_model_id));
  const detail = computed(() => props.provenance.detail?.trim() || null);
  const proposalText = computed(() => {
    const proposed = props.provenance.proposed_boxes!, current = props.boxCount;
    return `${count(proposed, 'box')} proposed ${proposed === current ? '·' : '→'} ${num(current)} current`;
  });

  return (
    <section class="prov-panel" aria-label="Video provenance" data-provenance-panel>
      <div class="prov-head">
        <h3>Video provenance</h3>
        {props.provenance.split_hint ? <Badge tone={SPLIT_TONES[props.provenance.split_hint]}>{splitHintLabel(props.provenance.split_hint)}</Badge> : null}
      </div>
      <dl class="prov-facts">
        <div class="prov-fact"><dt>Clip</dt><dd class="prov-val"><Ident value={props.provenance.clip} kind="id" title={props.provenance.clip} /></dd></div>
        {hasTs.get() || hasFrame.get() ? (
          <div class="prov-fact"><dt>Frame</dt><dd class="prov-val num">{hasTs.get() ? formatTimestampMs(props.provenance.timestamp_ms!) : null}{hasTs.get() && hasFrame.get() ? ' · ' : null}{hasFrame.get() ? `frame ${num(props.provenance.frame_index)}` : null}</dd></div>
        ) : null}
        {primary.get() ? <div class="prov-fact"><dt>Model</dt><dd class="prov-val"><Ident value={primary.get()!.value} title={primary.get()!.title} /></dd></div> : null}
        {compare.get() ? <div class="prov-fact"><dt>Compare</dt><dd class="prov-val"><Ident value={compare.get()!.value} title={compare.get()!.title} /></dd></div> : null}
        {isNum(props.provenance.score) ? <div class="prov-fact"><dt>Priority</dt><dd class="prov-val num">{num(props.provenance.score, 2)}</dd></div> : null}
        {isNum(props.provenance.proposed_boxes) ? <div class="prov-fact"><dt>Proposals</dt><dd class="prov-val num" data-proposal-count>{proposalText.get()}</dd></div> : null}
      </dl>
      {reasons.get().length ? (
        <div class="prov-reasons" role="list" aria-label="Selection reasons">
          <For each={reasons.get()}>{(r) => <span role="listitem"><Badge tone={reasonTone(r())}>{reasonLabel(r())}</Badge></span>}</For>
        </div>
      ) : null}
      {detail.get() ? <p class="prov-detail">{detail.get()}</p> : null}
    </section>
  );
}

css`
  .prov-badge { position: absolute; left: 4px; right: 4px; bottom: 4px; display: grid; gap: 2px; pointer-events: none; }
  .prov-row { display: flex; align-items: center; justify-content: space-between; gap: var(--space-1); min-width: 0; height: 18px; padding: 0 4px; border-radius: var(--radius-xs); background: var(--bg-scrim); color: var(--text-primary); font-size: var(--type-micro-size); /* small: image chip */ backdrop-filter: blur(4px); }
  :global([data-theme='light']) .prov-row { background: color-mix(in srgb, var(--bg-overlay) 88%, transparent); }
  .prov-clip { min-width: 0; font-size: inherit; }
  .prov-ts { flex: none; font-weight: var(--weight-medium); color: var(--text-secondary); }
  .prov-chips { display: flex; flex-wrap: wrap; gap: 2px; min-width: 0; }
  .pchip { display: inline-block; max-width: 100%; overflow: hidden; text-overflow: ellipsis; height: 16px; line-height: 16px; padding: 0 4px; border-radius: var(--radius-xs); background: var(--bg-scrim); color: var(--text-primary); font-size: var(--type-micro-size); /* small: image chip */ font-weight: var(--weight-medium); white-space: nowrap; backdrop-filter: blur(4px); }
  :global([data-theme='light']) .pchip { background: color-mix(in srgb, var(--bg-overlay) 88%, transparent); }
  .pchip.split-test, .pchip.tone-info { box-shadow: inset 0 0 0 1px var(--info-solid); }
  .pchip.tone-warning { box-shadow: inset 0 0 0 1px var(--warning-solid); }
  .pchip.tone-danger { box-shadow: inset 0 0 0 1px var(--danger-solid); }
  .prov-panel { display: grid; gap: var(--space-2); padding: var(--space-3); border: 1px solid var(--line-panel); border-radius: var(--radius-md); background: var(--bg-inset); }
  .prov-head { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); min-width: 0; }
  .prov-head h3 { font-size: var(--type-md-size); font-weight: var(--weight-semibold); color: var(--text-primary); }
  .prov-facts { display: grid; gap: var(--space-1); }
  .prov-fact { display: grid; grid-template-columns: 64px minmax(0, 1fr); align-items: baseline; gap: var(--space-2); font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .prov-fact dt { color: var(--text-tertiary); }
  .prov-val { color: var(--text-primary); min-width: 0; overflow-wrap: anywhere; }
  .prov-reasons { display: flex; flex-wrap: wrap; gap: var(--space-1); }
  .prov-detail { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); overflow-wrap: anywhere; }
`;
