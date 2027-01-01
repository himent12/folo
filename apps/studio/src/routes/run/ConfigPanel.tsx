// Run side-rail panels: `ConfigPanel` (requested/resolved settings, train CLI, Checkpoint CLI), `CheckpointCli`, and `PerClass`.
import Check from '$icons/check';
import ChevronRight from '$icons/chevron-right';
import Copy from '$icons/copy';
import Download from '$icons/download';
import FileJson from '$icons/file-json';
import TriangleAlert from '$icons/triangle-alert';
import { computed, css, For, Index, MediaQuery, signal } from 'fw';
import type { Epoch, ResolvedTrain, TrainConfig } from '$lib/api/types';
import { stepDecimals, unitTop } from '$lib/charts/domain';
import { classInk } from '$lib/design/classInk';
import { media } from '$lib/design/tokens';
import { score } from '$lib/format';
import { FROM_SCRATCH, type Origin } from '$lib/lineage';
import { exactSeed, OVER_SEED, SEED_LEFT_OUT, withoutInexactSeed } from '$lib/seed';
import { SHELL } from '$lib/trainCli';
import Button from '$lib/ui/Button';
import CommandLine from '$lib/ui/CommandLine';
import Ident, { identKind } from '$lib/ui/Ident';
import Lineage from '$lib/ui/Lineage';
import Menu, { type MenuItem } from '$lib/ui/Menu';
import Note from '$lib/ui/Note';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Skeleton from '$lib/ui/Skeleton';
import { copyWithToast, usePhone } from '../routeUi';
import Callout from './Callout';
import { tooltip } from '$lib/ui/tooltip';
import type { IconType } from '$lib/ui/types';
import { buildLatestPerClass, COPIED_NOT_EXACT, NOT_EXACT, type CheckpointCliBundle, type CheckpointCliMode } from './runExport';
import { batchSetting, closeMosaicSetting, effectiveBatchSetting, headSetting, lrSetting, optimizerSetting, precisionSetting, resolvedRows, type Setting } from './runModel';

/** `text` with each flag such as `--weights` kept on one line: a browser may break it after either hyphen. */
const wholeFlags = (text: string) => text.split(/(?<=^|\s)(--[a-z-]+)/).map((part, i) => (i % 2 ? <span class="nowrap">{part}</span> : part));

export interface ConfigPanelProps {
  config: TrainConfig; resolved?: ResolvedTrain | null; datasetName?: string; compact?: boolean; essential?: boolean;
  weights?: Origin | null; cli?: string | null; cliWarning?: string | null; checkpointCli?: CheckpointCliBundle | null; runId?: string;
}

type Row = [string, Setting];
const id = (value: string): Setting => ({ value, ident: identKind(value) === 'id' });
const plain = (value: string): Setting => ({ value });
const isLong = (v: Setting) => v.value.length + (v.note ? v.note.length + 1 : 0) > 32;

export default function ConfigPanel(props: ConfigPanelProps) {
  const resolved = () => props.resolved ?? null, compact = () => props.compact ?? false, essential = () => props.essential ?? false;
  const effective = computed<Row[]>(() => (resolved() ? [['Effective batch', effectiveBatchSetting(resolved()!)]] : []));
  const core = computed<Row[]>(() => {
    const c = props.config;
    return [
      ['Dataset', plain(props.datasetName ?? c.dataset_id)], ['Model', id(c.arch)], ['Epochs', plain(String(c.epochs))],
      ['Batch', batchSetting(c, resolved())], ...(essential() ? [] : effective.get()), ['Image size', plain(`${c.imgsz} px`)], ['Device', plain(c.device)],
    ];
  });
  const grouped = () => !essential() && !compact();
  const optim = computed<Row[]>(() => {
    const r = resolved();
    return [[grouped() ? 'Type' : 'Optimizer', optimizerSetting(props.config, r)], ['Initial LR', lrSetting(props.config, r)], ...(r ? resolvedRows(r) : [])];
  });
  const setup = computed<Row[]>(() => {
    const c = props.config;
    return [
      ['Precision', precisionSetting(c)], ['Head', headSetting(c)], ['Weights', c.weights ? id(c.weights) : plain(FROM_SCRATCH)],
      ['Seed', exactSeed(c.seed) ? plain(String(c.seed)) : { value: OVER_SEED, about: 'Too large for a browser to show exactly.' }],
    ];
  });
  const aug = computed<Row[]>(() => {
    const au = props.config.augment;
    return [
      ['Mosaic', plain(String(au.mosaic))], ['Mixup', plain(String(au.mixup))], ['HSV h · s · v', plain(au.hsv.join(' · '))],
      ['Flip LR', plain(String(au.fliplr))], ['Scale', plain(`±${au.scale}`)], ['Translate', plain(`±${au.translate}`)],
      ['Close mosaic', closeMosaicSetting({ config: props.config, resolved: resolved() })],
    ];
  });

  const copy = () => void copyWithToast(
    JSON.stringify(withoutInexactSeed(props.config), null, 2), 'Config copied', 'Could not copy',
    `The request as POST /api/runs and MCP train take it.${exactSeed(props.config.seed) ? '' : ` ${SEED_LEFT_OUT}`}`,
  );
  const copiedCli = () => props.cliWarning ? COPIED_NOT_EXACT : "The run's folo train command, for the server's machine.";
  const copyCli = () => void copyWithToast(props.cli ?? '', `${SHELL} command copied`, 'Could not copy', copiedCli());

  const list = (heading: string | null, items: () => Row[]) => (
    <dl>
      {heading ? <p class="group group-label">{heading}</p> : null}
      <For each={items()} key={(r) => r[0]}>
        {(row) => {
          const k = () => row()[0], v = () => row()[1], long = () => isLong(v());
          return (
            <>
              <dt class:long={long()}>{k()}{v().about ? <span class="sub">{v().about}</span> : null}</dt>
              {k() === 'Weights' && props.weights
                ? <dd>{props.weights.kind === 'scratch' ? FROM_SCRATCH : <Lineage origin={props.weights} />}</dd>
                : <dd class="num" class:long={long()}><span class:mono={v().ident ?? false}>{v().value}</span>{v().note ? <Note text={v().note!} /> : null}</dd>}
            </>
          );
        }}
      </For>
    </dl>
  );
  const fold = (title: string, items: () => Row[]) => <details><summary>{title}</summary>{list(null, items)}</details>;

  const laptop = new MediaQuery(media.laptopUp, false), belowDesktop = new MediaQuery(media.upToDesktop, false), phone = usePhone();
  const tight = () => (laptop.current && belowDesktop.current) || phone.current;
  const headerBtn = (tip: string, icon: IconType, label: string, onclick: () => void) => (
    <span class="act-tip" use:tooltip={tip}>
      {tight() ? <Button size="sm" variant="ghost" icon={icon} aria-label={label} onclick={onclick} /> : <Button size="sm" variant="ghost" icon={icon} onclick={onclick}>{label}</Button>}
    </span>
  );

  return (
    <Panel
      title="Config" id="config"
      actions={() => (
        <>
          {props.runId ? <Ident value={props.runId} class="run-id" /> : null}
          {props.cli ? headerBtn(`Copy ${SHELL} command`, Copy, 'Copy command', copyCli) : null}
          {headerBtn('Copy request JSON', FileJson, 'Copy JSON', copy)}
        </>
      )}
    >
      {essential() ? (
        <>
          {list(null, () => core.get())}
          {fold('More training settings', () => [...effective.get(), ...optim.get(), ...setup.get()])}
          {fold('Augmentation', () => aug.get())}
        </>
      ) : compact() ? (
        <>
          {list(null, () => [...core.get(), ...optim.get(), ...setup.get()])}
          {fold('Augmentation', () => aug.get())}
        </>
      ) : (
        <div class="cols">
          {list('Training', () => [...core.get(), ...setup.get()])}
          <div class="col">{list('Optimizer settings', () => optim.get())}{list('Augmentation', () => aug.get())}</div>
        </div>
      )}
      {props.cli ? (
        <div class="cli">
          <p class="shell">In {SHELL} (for the server&apos;s machine):</p>
          <CommandLine command={props.cli} label={`${SHELL} command`} copied={copiedCli()} />
          {props.cliWarning ? <Callout tone="warning" icon={TriangleAlert} title={NOT_EXACT} role="note">{wholeFlags(props.cliWarning)}</Callout> : null}
        </div>
      ) : null}
      {props.checkpointCli ? <CheckpointCli bundle={props.checkpointCli} /> : null}
    </Panel>
  );
}

interface PerClassProps {
  classes: string[]; epochs: Epoch[]; version: number; loading: boolean;
  compact?: boolean; unavailable?: boolean; ended?: boolean; exportItems?: MenuItem[];
}

const sameTwo = (a: [Epoch | undefined, Epoch | undefined], b: [Epoch | undefined, Epoch | undefined]) => a[0] === b[0] && a[1] === b[1];

function formatBarTop(top: number): string {
  const d = stepDecimals(top);
  if (d > 12) return top.toExponential(1);
  const s = top.toFixed(d).replace(/(\.\d*?[1-9])0+$/, '$1').replace(/\.0+$/, '');
  return s === '0' ? top.toExponential(1) : s;
}

/** Per-class validation AP table for the latest epoch with delta vs previous epoch and adaptive bar scaling. */
export function PerClass(props: PerClassProps) {
  const lastTwo = computed((): [Epoch | undefined, Epoch | undefined] => (void props.version, [props.epochs.at(-1), props.epochs.at(-2)]), { equals: sameTwo });
  const rows = computed(() => {
    const [last, prev] = lastTwo.get();
    return last ? buildLatestPerClass(prev ? [prev, last] : [last], props.classes) : [];
  });
  const barTop = computed(() => {
    const max = Math.max(0, ...rows.get().map((r) => r.map50_95)), top = unitTop(max);
    return max > 0 && top < 0.5 ? top : 1;
  });
  const epochNo = computed(() => lastTwo.get()[0]?.epoch ?? null), compact = () => props.compact ?? false;

  return (
    <Panel
      title="Per class" meta={epochNo.get() ? `epoch ${epochNo.get()}${barTop.get() < 1 ? ` · bars 0–${formatBarTop(barTop.get())}` : ''}` : undefined}
      pad="none" id="per-class"
      actions={props.exportItems?.length ? () => <Menu variant="ghost" icon={Download} text="Export" label="Export run metrics" items={props.exportItems!} /> : undefined}
    >
      {props.unavailable ? (
        <p class="none">Per-class results show once the run's metrics load.</p>
      ) : props.loading ? (
        <div class="sk"><Index each={[0, 1, 2, 3]}>{() => <Skeleton h="18px" />}</Index></div>
      ) : rows.get().length === 0 ? (
        <p class="none">
          {lastTwo.get()[0]
            ? 'No per-class results: no class has a box in the validation images.'
            : props.ended ? 'No per-class results: it ended before its first validation.' : 'Per-class metrics appear after the first validation pass.'}
        </p>
      ) : (
        <div class="scroll">
          <table class="table dense">
            <thead>
              <tr>
                <th>Class</th><th class="r">AP50-95</th>
                <th class="r delta-h" use:tooltip={'Change since the previous epoch'}><span aria-hidden="true">Δ prev</span><span class="sr-only">Change since the previous epoch</span></th>
                <th class="bar-col"><span class="sr-only">{barTop.get() < 1 ? `AP50-95 bar, scaled to 0–${formatBarTop(barTop.get())}` : 'AP50-95 bar'}</span></th>
                {!compact() ? <><th class="r">AP50</th><th class="r">Precision</th><th class="r">Recall</th></> : null}
              </tr>
            </thead>
            <tbody>
              <For each={rows.get()} key={(c) => c.class}>
                {(c) => {
                  const d = () => c().delta_prev ?? 0;
                  return (
                    <tr>
                      <td class="c-name"><span class="cls"><span class="sw" style:background={classInk(c().class)} /><span class="truncate" title={c().name}>{c().name}</span></span></td>
                      <td class="r num">{score(c().map50_95)}</td>
                      <td class="r num delta" class:up={d() > 0.0005} class:down={d() < -0.0005}>
                        {Math.abs(d()) >= 0.0005 ? <span aria-label={`${d() > 0 ? 'up' : 'down'} ${Math.abs(d()).toFixed(3)}`}>{d() > 0 ? '▲' : '▼'}&#8201;{Math.abs(d()).toFixed(3)}</span> : <span aria-label="no change">·</span>}
                      </td>
                      <td class="bar-col"><span class="bar"><span style:width={`${Math.min(1, c().map50_95 / barTop.get()) * 100}%`} /></span></td>
                      {!compact() ? <><td class="r num">{score(c().map50)}</td><td class="r num faint">{score(c().precision)}</td><td class="r num faint">{score(c().recall)}</td></> : null}
                    </tr>
                  );
                }}
              </For>
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}

const CKPT_MODES: { value: CheckpointCliMode; label: string }[] = [{ value: 'val', label: 'Validate' }, { value: 'predict', label: 'Predict' }];

/** Collapsible Checkpoint CLI quick-copy block (`folo val` / `folo predict` with optional calibrated-thresholds toggle). */
export function CheckpointCli(props: { bundle: CheckpointCliBundle }) {
  const open = signal(false), mode = signal<CheckpointCliMode>('val'), calibrated = signal(false);
  const isVal = () => mode.get() === 'val';
  const command = computed(() => (isVal() ? (calibrated.get() ? props.bundle.valThresholds : props.bundle.val) : (calibrated.get() ? props.bundle.predictThresholds : props.bundle.predict)));
  const copied = computed(() =>
    isVal()
      ? (calibrated.get() ? 'Run this command to evaluate the checkpoint and write calibrated thresholds JSON.' : 'Run this command in a terminal to evaluate the run checkpoint.')
      : (calibrated.get() ? 'Run this command to predict with calibrated per-class thresholds.' : 'Run this command in a terminal to predict with the run checkpoint.'),
  );
  const placeholders = computed(() => [
    ...(props.bundle.modelPlaceholder ? [`<path to ${props.bundle.modelPlaceholder}>`] : []),
    ...(isVal() && props.bundle.dataPlaceholder ? [`<path to ${props.bundle.dataPlaceholder}>`] : []),
    ...(!isVal() ? ['<images>'] : []),
  ]);
  return (
    <div class="ckpt-cli" data-checkpoint-cli>
      <button type="button" class="ckpt-toggle" aria-expanded={open.get()} onclick={() => open.set(!open.peek())}>
        <ChevronRight size={14} class={open.get() ? 'chev open' : 'chev'} aria-hidden="true" />
        <span class="ckpt-title">Checkpoint CLI</span><span class="ckpt-meta">val &amp; predict</span>
      </button>
      {open.get() ? (
        <div class="ckpt-body">
          <div class="ckpt-head"><span class="ckpt-shell">In {SHELL}:</span><Segmented label="Checkpoint CLI command" size="sm" bind:value={mode} options={CKPT_MODES} /></div>
          <label class="ckpt-check">
            <input type="checkbox" bind:checked={calibrated} />
            <span class="cbox" aria-hidden="true"><Check size={11} strokeWidth={2.5} /></span>
            <span>{isVal() ? <>Save calibrated thresholds (<span class="mono">--save-thresholds</span>)</> : <>Use calibrated thresholds (<span class="mono">--thresholds</span>)</>}</span>
          </label>
          <CommandLine command={command.get()} label={isVal() ? 'Validate checkpoint CLI command' : 'Predict checkpoint CLI command'} copied={copied.get()} />
          {placeholders.get().length > 0 ? <p class="ckpt-hint">Replace {placeholders.get().map((ph, i) => <>{i > 0 ? ' and ' : null}<span class="mono">{ph}</span></>)} with local paths{!isVal() && !props.bundle.modelPlaceholder ? ' (an image file or folder)' : ' on the server'}.</p> : null}
        </div>
      ) : null}
    </div>
  );
}

css`
  :global(.ident.run-id) { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .act-tip { display: inline-flex; }
  .cli { display: grid; gap: var(--space-1); margin-top: var(--space-4); min-width: 0; }
  .cli :global(.callout) { margin-top: var(--space-1); }
  .cli :global(.c-title), .cli :global(.c-msg) { display: block; overflow-wrap: anywhere; }
  .shell { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .cols { display: grid; grid-template-columns: 1fr 1fr; gap: var(--space-6); }
  .col { display: grid; gap: var(--space-4); align-content: start; }
  dl { display: grid; grid-template-columns: auto 1fr; gap: 0; align-content: start; container-type: inline-size; }
  .group { grid-column: 1 / -1; margin-bottom: var(--space-1); }
  dt, dd { padding: 4px 0; border-bottom: 1px solid var(--line-subtle); }
  details { margin-top: var(--space-3); }
  details + details { margin-top: var(--space-1); }
  summary { display: flex; align-items: center; gap: var(--space-2); height: 28px; font-size: var(--type-sm-size); color: var(--text-secondary); cursor: pointer; list-style: none; }
  @media (pointer: coarse) { summary { height: 44px; } }
  summary::before { content: ''; width: 6px; height: 6px; border-right: 1.5px solid currentColor; border-bottom: 1.5px solid currentColor; transform: rotate(-45deg); transition: transform var(--dur-fast) var(--ease-standard); }
  details[open] summary::before { transform: rotate(45deg); }
  summary:hover { color: var(--text-primary); }
  dt, .none, .delta, .delta.down { color: var(--text-tertiary); }
  dt .sub { display: block; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  dd { padding-left: var(--space-4); text-align: right; overflow-wrap: anywhere; }
  @container (max-width: 359px) {
    dt.long { grid-column: 1 / -1; padding-bottom: 0; border-bottom: 0; }
    dd.long { grid-column: 1 / -1; padding-top: 2px; padding-left: 0; text-align: left; }
  }
  @media (max-width: 767px) { .cols { grid-template-columns: 1fr; } }
  .sk { display: grid; gap: var(--space-3); padding: var(--space-4); }
  .none { padding: 0 var(--space-4) var(--space-4); }
  .cls { display: flex; align-items: center; gap: var(--space-2); min-width: 0; }
  td.c-name { width: 60%; max-width: 0; }
  .sw { box-shadow: 0 0 0 1px var(--class-halo); }
  .delta { font-size: var(--type-sm-size); white-space: nowrap; }
  .delta.up { color: var(--text-secondary); }
  .bar-col { width: 20%; min-width: 40px; }
  .bar { display: block; height: 4px; border-radius: 2px; background: var(--bg-active); overflow: hidden; }
  th.delta-h { white-space: nowrap; }
  .bar span { display: block; height: 100%; border-radius: 2px; background: var(--text-tertiary); transition: width var(--dur-chart) var(--ease-standard), background-color var(--dur-fast) var(--ease-standard); }
  @media (hover: hover) { tr:hover .bar span { background: var(--text-primary); } }
  .ckpt-cli { margin-top: var(--space-3); padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); display: grid; gap: var(--space-2); min-width: 0; }
  .ckpt-toggle { display: flex; align-items: center; gap: var(--space-2); width: 100%; min-height: var(--control-sm); padding: 0; color: var(--text-primary); text-align: left; }
  .ckpt-toggle :global(svg.chev) { flex-shrink: 0; color: var(--text-tertiary); transition: transform var(--dur-fast) var(--ease-standard); }
  .ckpt-toggle :global(svg.chev.open) { transform: rotate(90deg); }
  .ckpt-title { font-size: var(--type-sm-size); font-weight: var(--weight-medium); color: var(--text-secondary); }
  .ckpt-meta { margin-left: auto; font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .ckpt-body { display: grid; gap: var(--space-2); padding-top: var(--space-1); min-width: 0; }
  .ckpt-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--space-2); }
  .ckpt-shell, .ckpt-hint { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .ckpt-check { position: relative; display: inline-flex; align-items: center; gap: var(--space-2); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); cursor: pointer; width: fit-content; }
  .ckpt-check input { position: absolute; opacity: 0; width: 1px; height: 1px; }
  .cbox { display: grid; place-items: center; width: 14px; height: 14px; border-radius: var(--radius-xs); border: 1px solid var(--line-control); background: var(--bg-inset); color: transparent; flex-shrink: 0; }
  .ckpt-check input:checked + .cbox { border-color: var(--text-primary); background: var(--text-primary); color: var(--bg-panel); }
  .ckpt-check input:focus-visible + .cbox { outline: var(--size-focus-ring) solid var(--focus); outline-offset: 2px; }
  .ckpt-hint .mono, .ckpt-check .mono { color: var(--text-secondary); }
  @media (pointer: coarse) { .ckpt-toggle { min-height: 44px; } }
`;
