// Step 4 of Video Active Learning: honest matched-settings before/after evaluation, disclosures, and per-class regression table.
import CircleAlert from '$icons/circle-alert';
import CircleCheck from '$icons/circle-check';
import GitCompareArrows from '$icons/git-compare-arrows';
import TriangleAlert from '$icons/triangle-alert';
import { computed, createUniqueId, css, For } from 'fw';
import type { Split } from '$lib/api/types';
import { count, metric, num } from '$lib/format';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field.tsx';
import Gate from '$lib/ui/Gate';
import Input from '$lib/ui/Input';
import KpiStrip from '$lib/ui/KpiStrip';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Select from '$lib/ui/Select';
import Stat from '$lib/ui/Stat';
import type { EvaluateBeforeAfterResult } from '$lib/video/handoff';
import type { PerClassDeltaStatus } from '$lib/video/ranking';
import { formatSignedPp, SPLIT_ROLE_LABEL, VERDICT_META, type BadgeTone } from './helpers';
import type { VideoWorkflowState } from './state';

const SPLIT_OPTIONS: { value: 'auto' | Split; label: string }[] = [
  { value: 'auto', label: 'Auto (untouched test if present, else val)' },
  { value: 'test', label: 'Untouched test split' },
  { value: 'val', label: 'Validation split (checkpoint val)' },
  { value: 'train', label: 'Train split' },
];

const CLASS_STATUS_META: Record<PerClassDeltaStatus, { label: string; tone: BadgeTone }> = {
  improved: { label: 'Improved', tone: 'success' },
  regressed: { label: 'Regressed', tone: 'danger' },
  unchanged: { label: 'Unchanged', tone: 'neutral' },
  added: { label: 'Added', tone: 'info' },
  removed: { label: 'Removed', tone: 'warning' },
};

/** Pure presentation component for an honest before/after comparison report. */
export function EvalComparisonReport(props: { result: EvaluateBeforeAfterResult }) {
  const r = () => props.result;
  const cmp = () => r().comparison;
  const verdict = () => VERDICT_META[cmp().verdict];

  return (
    <div class="report-wrap" data-eval-report data-verdict={cmp().verdict} data-split-role={cmp().splitRole}>
      {cmp().disclosure ? (
        <div class="banner warn" role="status" data-eval-disclosure={cmp().splitRole}>
          <TriangleAlert size={16} aria-hidden="true" />
          <span>{cmp().disclosure}</span>
        </div>
      ) : cmp().settingsMatched && cmp().splitRole === 'untouched_test' ? (
        <div class="banner ok" role="status" data-eval-untouched>
          <CircleCheck size={16} aria-hidden="true" />
          <span>Evaluated on the untouched test holdout with matched settings across both models.</span>
        </div>
      ) : null}

      {!cmp().settingsMatched ? (
        <div class="banner danger" role="alert" data-eval-unmatched>
          <CircleAlert size={16} aria-hidden="true" />
          <div class="banner-body">
            <p class="banner-title">Unmatched evaluation settings ({count(cmp().settingDifferences.length, 'difference')})</p>
            <ul>
              <For each={cmp().settingDifferences} key={(d) => d}>{(d) => <li>{d()}</li>}</For>
            </ul>
          </div>
        </div>
      ) : null}

      <Panel
        title="Matched before / after result"
        actions={() => <Badge tone={verdict().tone} data-verdict-badge>{verdict().label}</Badge>}
      >
        <div class="stack">
          <p class="summary" data-eval-summary>{cmp().summary}</p>

          <div class="effective-settings num" data-eval-settings>
            <Meta>
              <span>Split: {r().split} ({SPLIT_ROLE_LABEL[cmp().splitRole]})</span>
              <span>imgsz {num(r().settings.imgsz)}</span>
              <span>conf {r().settings.conf}</span>
              <span>iou {r().settings.iou}</span>
              <span>{count(r().beforeSnapshot.images, 'image')}</span>
              <span>{count(r().beforeSnapshot.boxes, 'GT box')}</span>
              <span>{cmp().settingsMatched ? 'Settings matched' : 'Settings unmatched'}</span>
            </Meta>
          </div>

          {cmp().regressedClasses.length > 0 ? (
            <div class="banner warn" role="status" data-regressed-classes>
              <TriangleAlert size={16} aria-hidden="true" />
              <span>Regressed classes: {cmp().regressedClasses.join(', ')}.</span>
            </div>
          ) : null}

          <KpiStrip label="Aggregate metric deltas">
            <Stat
              label="mAP50-95"
              value={metric(r().afterSnapshot.map50_95)}
              sub={`${metric(r().beforeSnapshot.map50_95)} → ${metric(r().afterSnapshot.map50_95)} (${formatSignedPp(cmp().deltas.map50_95)})`}
            />
            <Stat
              label="mAP50"
              value={metric(r().afterSnapshot.map50)}
              sub={`${metric(r().beforeSnapshot.map50)} → ${metric(r().afterSnapshot.map50)} (${formatSignedPp(cmp().deltas.map50)})`}
            />
            <Stat
              label="Precision"
              value={metric(r().afterSnapshot.precision)}
              sub={`${metric(r().beforeSnapshot.precision)} → ${metric(r().afterSnapshot.precision)} (${formatSignedPp(cmp().deltas.precision)})`}
            />
            <Stat
              label="Recall"
              value={metric(r().afterSnapshot.recall)}
              sub={`${metric(r().beforeSnapshot.recall)} → ${metric(r().afterSnapshot.recall)} (${formatSignedPp(cmp().deltas.recall)})`}
            />
          </KpiStrip>

          <div class="table-scroll">
            <table class="table dense" aria-label="Per-class before and after metrics" data-per-class-table>
              <thead>
                <tr>
                  <th scope="col">Class</th>
                  <th scope="col" class="r" style:width="104px">Before mAP</th>
                  <th scope="col" class="r" style:width="104px">After mAP</th>
                  <th scope="col" class="r" style:width="96px">Δ mAP50-95</th>
                  <th scope="col" class="r hide-sm" style:width="96px">Δ mAP50</th>
                  <th scope="col" class="r hide-md" style:width="96px">Δ Prec</th>
                  <th scope="col" class="r hide-md" style:width="96px">Δ Recall</th>
                  <th scope="col" style:width="104px">Status</th>
                </tr>
              </thead>
              <tbody>
                <For each={cmp().perClass} key={(c) => c.class}>
                  {(c) => {
                    const st = () => CLASS_STATUS_META[c().status];
                    return (
                      <tr class:regressed-row={c().status === 'regressed'} data-class-row={c().name}>
                        <td>{c().name}</td>
                        <td class="r num muted">{metric(c().before?.map50_95)}</td>
                        <td class="r num">{metric(c().after?.map50_95)}</td>
                        <td class="r num" class:delta-pos={(c().deltaMap50_95 ?? 0) > 0.001} class:delta-neg={(c().deltaMap50_95 ?? 0) < -0.001}>
                          {formatSignedPp(c().deltaMap50_95)}
                        </td>
                        <td class="r num hide-sm">{formatSignedPp(c().deltaMap50)}</td>
                        <td class="r num hide-md">{formatSignedPp(c().deltaPrecision)}</td>
                        <td class="r num hide-md">{formatSignedPp(c().deltaRecall)}</td>
                        <td><Badge tone={st().tone}>{st().label}</Badge></td>
                      </tr>
                    );
                  }}
                </For>
              </tbody>
            </table>
          </div>
        </div>
      </Panel>
    </div>
  );
}

export default function BeforeAfterPanel(props: { s: VideoWorkflowState }) {
  const s = props.s;
  const uid = createUniqueId();

  const datasetOptions = computed(() =>
    (s.datasets.data ?? []).map((d) => ({
      value: d.id,
      label: `${d.name} (${num(d.splits.train)} train · ${num(d.splits.val)} val · ${num(d.splits.test)} test)`,
    })),
  );

  const modelOptions = computed(() =>
    (s.models.data ?? []).map((m) => ({
      value: m.id,
      label: `${m.name} (${m.arch}, ${m.imgsz} px)`,
    })),
  );

  const evalGateReason = computed(() => {
    if (s.evaluating.get()) return 'Evaluation is running';
    if (!s.evalDatasetId.get().trim()) return 'Select a dataset to evaluate on';
    if (!s.evalBeforeModelId.get().trim()) return 'Select a before (baseline) model';
    if (!s.evalAfterModelId.get().trim()) return 'Select an after (fine-tuned) model';
    return null;
  });

  return (
    <div class="eval-wrap" data-step-panel="eval">
      <Panel title="Matched-settings before / after evaluation">
        <div class="stack">
          <div class="three-col">
            <Field label="Evaluation dataset" for={`${uid}-ds`}>
              <Select id={`${uid}-ds`} bind:value={s.evalDatasetId} options={datasetOptions.get()} disabled={s.evaluating.get() || !datasetOptions.get().length} />
            </Field>
            <Field label="Before model (baseline)" for={`${uid}-before`}>
              <Select
                id={`${uid}-before`}
                bind:value={s.evalBeforeModelId}
                options={modelOptions.get()}
                disabled={s.evaluating.get() || !modelOptions.get().length}
                onchange={(id) => {
                  const found = (s.models.data ?? []).find((m) => m.id === id);
                  if (found) s.evalImgsz.set(found.imgsz);
                }}
              />
            </Field>
            <Field label="After model (candidate)" for={`${uid}-after`}>
              <Select id={`${uid}-after`} bind:value={s.evalAfterModelId} options={modelOptions.get()} disabled={s.evaluating.get() || !modelOptions.get().length} />
            </Field>
          </div>

          <div class="four-col">
            <Field label="Split" for={`${uid}-split`} hint="Prefers untouched test when available.">
              <Select id={`${uid}-split`} bind:value={s.evalSplit} options={SPLIT_OPTIONS} disabled={s.evaluating.get()} />
            </Field>
            <Field label="Pinned imgsz" for={`${uid}-imgsz`} hint="Identical for both runs.">
              <Input id={`${uid}-imgsz`} type="number" min={32} max={2048} step={32} suffix="px" bind:value={s.evalImgsz} disabled={s.evaluating.get()} />
            </Field>
            <Field label="Pinned conf" for={`${uid}-conf`} hint="Default 0.001 for mAP.">
              <Input id={`${uid}-conf`} type="number" min={0.0001} max={0.99} step={0.001} bind:value={s.evalConf} disabled={s.evaluating.get()} />
            </Field>
            <Field label="Pinned IoU" for={`${uid}-iou`} hint="Default 0.7 for NMS.">
              <Input id={`${uid}-iou`} type="number" min={0.05} max={0.99} step={0.05} bind:value={s.evalIou} disabled={s.evaluating.get()} />
            </Field>
          </div>

          {s.evalError.get() ? <ErrorState error={s.evalError.get()} title="Evaluation failed" compact /> : null}

          <div class="action-row">
            {evalGateReason.get() && !s.evaluating.get() ? <p class="why-text" data-gate-why>{evalGateReason.get()}</p> : null}
            <Gate reason={evalGateReason.get()}>
              {(why) => (
                <Button
                  variant="primary"
                  icon={GitCompareArrows}
                  loading={s.evaluating.get()}
                  disabled={!!why()}
                  aria-describedby={why()}
                  data-run-eval
                  onclick={() => void s.runEvaluation()}
                >
                  Run matched evaluation
                </Button>
              )}
            </Gate>
          </div>
        </div>
      </Panel>

      {s.evalResult.get() ? <EvalComparisonReport result={s.evalResult.get()!} /> : null}
    </div>
  );
}

css`
  .eval-wrap, .report-wrap, .stack { display: grid; gap: var(--space-4); }
  .eval-wrap { gap: var(--space-5); }
  .three-col { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: var(--space-4); }
  .four-col { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: var(--space-4); }
  .action-row { display: flex; align-items: center; justify-content: flex-end; flex-wrap: wrap; gap: var(--space-3); padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); }
  .why-text { margin-right: auto; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .summary { color: var(--text-primary); font-weight: var(--weight-medium); }
  .effective-settings { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .banner { display: flex; align-items: flex-start; gap: var(--space-3); padding: var(--space-3) var(--space-4); border-radius: var(--radius-md); border: 1px solid var(--line-panel); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-primary); }
  .banner > :global(svg) { flex-shrink: 0; margin-top: 2px; }
  .banner.danger { background: var(--danger-muted); border-color: color-mix(in srgb, var(--danger-solid) 45%, var(--line-panel)); }
  .banner.danger > :global(svg) { color: var(--danger-text); }
  .banner.warn { background: var(--warning-muted); border-color: color-mix(in srgb, var(--warning-solid) 35%, var(--line-panel)); }
  .banner.warn > :global(svg) { color: var(--warning-text); }
  .banner.ok { background: var(--success-muted); border-color: color-mix(in srgb, var(--success-solid) 40%, var(--line-panel)); }
  .banner.ok > :global(svg) { color: var(--success-text); }
  .banner-body { display: grid; gap: var(--space-1); min-width: 0; }
  .banner-title { font-weight: var(--weight-semibold); }
  .banner-body ul { display: grid; gap: var(--space-1); color: var(--text-secondary); }
  .table-scroll { overflow-x: auto; border: 1px solid var(--line-subtle); border-radius: var(--radius-md); }
  .regressed-row { background: color-mix(in srgb, var(--danger-muted) 45%, transparent); }
  .delta-pos { color: var(--success-text); font-weight: var(--weight-medium); }
  .delta-neg { color: var(--danger-text); font-weight: var(--weight-medium); }
  @media (max-width: 1023px) { .three-col, .four-col { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 767px) { .three-col, .four-col { grid-template-columns: minmax(0, 1fr); } }
`;
