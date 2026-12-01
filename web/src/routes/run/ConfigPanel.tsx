// Run configuration panel showing requested and trainer-resolved settings, CLI command, and Checkpoint CLI.
import Copy from '$icons/copy';
import FileJson from '$icons/file-json';
import { computed, css, For, MediaQuery } from 'fw';
import type { ResolvedTrain, TrainConfig } from '$lib/api/types';
import { media } from '$lib/design/tokens';
import { FROM_SCRATCH, type Origin } from '$lib/lineage';
import { exactSeed, OVER_SEED, SEED_LEFT_OUT, withoutInexactSeed } from '$lib/seed';
import { SHELL } from '$lib/trainCli';
import Button from '$lib/ui/Button';
import CommandLine from '$lib/ui/CommandLine';
import Ident, { identKind } from '$lib/ui/Ident';
import Lineage from '$lib/ui/Lineage';
import Note from '$lib/ui/Note';
import Panel from '$lib/ui/Panel';
import { toast } from '$lib/ui/toast';
import { tooltip } from '$lib/ui/tooltip';
import type { IconType } from '$lib/ui/types';
import CheckpointCli from './CheckpointCli';
import { batchSetting, closeMosaicSetting, effectiveBatchSetting, headSetting, lrSetting, optimizerSetting, precisionSetting, resolvedRows, type Setting } from './resolved';
import type { CheckpointCliBundle } from './runExport';

export interface ConfigPanelProps {
  config: TrainConfig;
  resolved?: ResolvedTrain | null;
  datasetName?: string;
  compact?: boolean;
  essential?: boolean;
  weights?: Origin | null;
  cli?: string | null;
  checkpointCli?: CheckpointCliBundle | null;
  runId?: string;
}

type Row = [string, Setting];
const id = (value: string): Setting => ({ value, ident: identKind(value) === 'id' });
const plain = (value: string): Setting => ({ value });
const isLong = (v: Setting) => v.value.length + (v.note ? v.note.length + 1 : 0) > 32;

export default function ConfigPanel(props: ConfigPanelProps) {
  const resolved = () => props.resolved ?? null;
  const compact = () => props.compact ?? false;
  const essential = () => props.essential ?? false;
  const effective = computed<Row[]>(() => (resolved() ? [['Effective batch', effectiveBatchSetting(resolved()!)]] : []));
  const core = computed<Row[]>(() => {
    const c = props.config;
    return [
      ['Dataset', plain(props.datasetName ?? c.dataset_id)],
      ['Model', id(c.arch)],
      ['Epochs', plain(String(c.epochs))],
      ['Batch', batchSetting(c, resolved())],
      ...(essential() ? [] : effective.get()),
      ['Image size', plain(`${c.imgsz} px`)],
      ['Device', plain(c.device)],
    ];
  });
  const grouped = () => !essential() && !compact();
  const optim = computed<Row[]>(() => {
    const r = resolved();
    return [
      [grouped() ? 'Type' : 'Optimizer', optimizerSetting(props.config, r)],
      ['Initial LR', lrSetting(props.config, r)],
      ...(r ? resolvedRows(r) : []),
    ];
  });
  const setup = computed<Row[]>(() => {
    const c = props.config;
    return [
      ['Precision', precisionSetting(c)],
      ['Head', headSetting(c)],
      ['Weights', c.weights ? id(c.weights) : plain(FROM_SCRATCH)],
      ['Seed', exactSeed(c.seed) ? plain(String(c.seed)) : { value: OVER_SEED, about: 'Too large for a browser to show exactly.' }],
    ];
  });
  const aug = computed<Row[]>(() => {
    const au = props.config.augment;
    return [
      ['Mosaic', plain(String(au.mosaic))],
      ['Mixup', plain(String(au.mixup))],
      ['HSV h · s · v', plain(au.hsv.join(' · '))],
      ['Flip LR', plain(String(au.fliplr))],
      ['Scale', plain(`±${au.scale}`)],
      ['Translate', plain(`±${au.translate}`)],
      ['Close mosaic', closeMosaicSetting({ config: props.config, resolved: resolved() })],
    ];
  });

  async function copyClip(text: string, title: string, detail: string) {
    try {
      await navigator.clipboard.writeText(text);
      toast.success(title, detail);
    } catch (e) {
      toast.error(e, 'Could not copy');
    }
  }
  const copy = () => {
    const why = exactSeed(props.config.seed) ? '' : ` ${SEED_LEFT_OUT}`;
    return copyClip(JSON.stringify(withoutInexactSeed(props.config), null, 2), 'Config copied', `The request as POST /api/runs and MCP train take it.${why}`);
  };
  const copyCli = () => copyClip(props.cli ?? '', `${SHELL} command copied`, "The run's folo train command, for the server's machine.");

  const list = (heading: string | null, items: () => Row[]) => (
    <dl>
      {heading ? <p class="group group-label">{heading}</p> : null}
      <For each={items()} key={(r) => r[0]}>
        {(row) => {
          const k = () => row()[0];
          const v = () => row()[1];
          const long = () => isLong(v());
          return (
            <>
              <dt class:long={long()}>
                {k()}
                {v().about ? <span class="sub">{v().about}</span> : null}
              </dt>
              {k() === 'Weights' && props.weights ? (
                <dd>{props.weights.kind === 'scratch' ? FROM_SCRATCH : <Lineage origin={props.weights} />}</dd>
              ) : (
                <dd class="num" class:long={long()}>
                  <span class:mono={v().ident ?? false}>{v().value}</span>
                  {v().note ? <Note text={v().note!} /> : null}
                </dd>
              )}
            </>
          );
        }}
      </For>
    </dl>
  );

  const fold = (title: string, items: () => Row[]) => (
    <details>
      <summary>{title}</summary>
      {list(null, items)}
    </details>
  );

  const laptop = new MediaQuery(media.laptopUp, false);
  const belowDesktop = new MediaQuery(media.upToDesktop, false);
  const phone = new MediaQuery(media.phone, false);
  const tight = () => (laptop.current && belowDesktop.current) || phone.current;

  const headerBtn = (tip: string, icon: IconType, label: string, onclick: () => void) => (
    <span class="act-tip" use:tooltip={tip}>
      {tight() ? (
        <Button size="sm" variant="ghost" icon={icon} aria-label={label} onclick={onclick} />
      ) : (
        <Button size="sm" variant="ghost" icon={icon} onclick={onclick}>{label}</Button>
      )}
    </span>
  );

  return (
    <Panel
      title="Config"
      id="config"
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
          <div class="col">
            {list('Optimizer settings', () => optim.get())}
            {list('Augmentation', () => aug.get())}
          </div>
        </div>
      )}
      {props.cli ? (
        <div class="cli">
          <p class="shell">In {SHELL} (for the server&apos;s machine):</p>
          <CommandLine command={props.cli} label={`${SHELL} command`} copied="The run's folo train command, for the server's machine." />
        </div>
      ) : null}
      {props.checkpointCli ? <CheckpointCli bundle={props.checkpointCli} /> : null}
    </Panel>
  );
}

css`
  :global(.ident.run-id) { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .act-tip { display: inline-flex; }
  .cli { display: grid; gap: var(--space-1); margin-top: var(--space-4); min-width: 0; }
  .shell { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .cols { display: grid; grid-template-columns: 1fr 1fr; gap: var(--space-6); }
  .col { display: grid; gap: var(--space-4); align-content: start; }
  dl { display: grid; grid-template-columns: auto 1fr; gap: 0; align-content: start; container-type: inline-size; }
  .group { grid-column: 1 / -1; margin-bottom: var(--space-1); }
  dt, dd { padding: 4px 0; border-bottom: 1px solid var(--line-subtle); }
  details { margin-top: var(--space-3); }
  details + details { margin-top: var(--space-1); }
  summary {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    height: 28px;
    font-size: var(--type-sm-size);
    color: var(--text-secondary);
    cursor: pointer;
    list-style: none;
  }
  @media (pointer: coarse) { summary { height: 44px; } }
  summary::-webkit-details-marker { display: none; }
  summary::before {
    content: '';
    width: 6px;
    height: 6px;
    border-right: 1.5px solid currentColor;
    border-bottom: 1.5px solid currentColor;
    transform: rotate(-45deg);
    transition: transform var(--dur-fast) var(--ease-standard);
  }
  details[open] summary::before { transform: rotate(45deg); }
  summary:hover { color: var(--text-primary); }
  dt { color: var(--text-tertiary); }
  dt .sub { display: block; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  dd { padding-left: var(--space-4); text-align: right; overflow-wrap: anywhere; }
  @container (max-width: 359px) {
    dt.long { grid-column: 1 / -1; padding-bottom: 0; border-bottom: 0; }
    dd.long { grid-column: 1 / -1; padding-top: 2px; padding-left: 0; text-align: left; }
  }
  @media (max-width: 767px) { .cols { grid-template-columns: 1fr; } }
`;
