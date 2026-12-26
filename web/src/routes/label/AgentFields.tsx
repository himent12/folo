/** Agent CLI/model/effort selector (`AgentFields`, shared with Bench) and labeling job rail (`AgentPanel`). */
import CircleAlert from '$icons/circle-alert';
import Pencil from '$icons/pencil';
import RotateCw from '$icons/rotate-cw';
import Sparkles from '$icons/sparkles';
import Square from '$icons/square';
import { bindable, computed, createUniqueId, css, effect, field, For, Index, signal } from 'fw';
import type { LabelAgent, LabelJob, LabelRun } from '$lib/api/types';
import { classColor } from '$lib/design/tokens';
import { ago, count, duration, num, sentence } from '$lib/format';
import { AGENT_NAME, INSTRUCTIONS_MAX } from '$lib/label';
import Button from '$lib/ui/Button';
import CodeText from '$lib/ui/CodeText';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field.tsx';
import Gate from '$lib/ui/Gate';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Progress from '$lib/ui/Progress';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Skeleton from '$lib/ui/Skeleton';
import Switch from '$lib/ui/Switch';
import TextArea from '$lib/ui/TextArea';
import Callout from '../run/Callout';
import type { AgentChoice } from './agentChoice';
import { images, modelLabel, OUTCOME, runAgent, toLabel, usageFacts } from './words';

const EFFORTS = [{ value: 'low', label: 'Low' }, { value: 'medium', label: 'Medium' }, { value: 'high', label: 'High' }] as const;

export default function AgentFields(props: {
  agents: readonly LabelAgent[] | undefined; agentsError: unknown; retryAgents: () => void;
  choice: AgentChoice; effortHint?: (agent: LabelAgent) => string;
}) {
  const uid = createUniqueId(), agent = computed(() => props.choice.agent);
  const notReady = computed(() => (props.agents ?? []).filter((a) => !a.available && a.hint));
  const modelOptions = computed(() => {
    const a = agent.get();
    return [...(a && a.default_model === null ? [{ value: '', label: 'Default' }] : []), ...(a?.models.map((m) => ({ value: m.id, label: m.label })) ?? [])];
  });
  const hint = (a: LabelAgent) =>
    props.effortHint?.(a) ?? `More effort means more reasoning tokens per call and a slower run. The default, ${a.default_effort}, is the best value for ${a.name}.`;

  return (
    <>
      {props.agentsError && !props.agents ? (
        <ErrorState error={props.agentsError} title="Could not ask which agents are installed" retry={props.retryAgents} compact />
      ) : !props.agents ? (
        <div class="sk" aria-hidden="true">
          <Skeleton w="64px" h="12px" /><Skeleton h="32px" r="var(--radius-md)" />
          <Skeleton w="64px" h="12px" /><Skeleton h="32px" r="var(--radius-md)" />
        </div>
      ) : (
        <>
          <Field label="CLI" hint={notReady.get().map((a) => `${a.name}: ${a.hint}`).join(' ') || undefined}>
            <Segmented
              label="Agent CLI" wrap value={agent.get()?.id ?? 'claude'}
              options={(props.agents ?? []).map((a) => ({ value: a.id, label: a.name, disabled: !a.available, tip: a.hint ?? undefined }))}
              onchange={(id) => props.choice.pick(id)}
            />
          </Field>
          {agent.get() ? (
            <>
              <Field label="Model" for={`${uid}-model`} hint={agent.get()!.id === 'claude' && agent.get()!.default_model === 'haiku' ? 'Haiku is the default: about as accurate as the larger models here, at a fraction of the cost.' : undefined}>
                <Select id={`${uid}-model`} bind:value={field(props.choice, 'model')} options={modelOptions.get()} />
              </Field>
              <Field label="Effort" hint={hint(agent.get()!)}>
                <Segmented label="Effort" wrap bind:value={field(props.choice, 'effort')} options={[...EFFORTS]} />
              </Field>
            </>
          ) : null}
        </>
      )}
    </>
  );
}

const ModelId = (props: { id: string }) => <span class="model"><span>{props.id}</span></span>;

function LastRun(props: { job: LabelJob; run: LabelRun; agents: readonly LabelAgent[] | undefined }) {
  const used = computed(() => usageFacts(props.run.usage));
  const total = computed(() => (props.job.usage.calls > props.run.usage.calls ? usageFacts(props.job.usage) : []));
  const who = computed(() => runAgent(props.run, props.agents));
  return (
    <div class="last">
      <p class="group-label">Last run</p>
      <p class="line num">
        <Meta>
          <span>{props.run.outcome ? OUTCOME[props.run.outcome] : 'Running'}</span>
          <span>{num(props.run.done)} labeled</span>
          {props.run.failed ? <span>{num(props.run.failed)} failed</span> : null}
          <span>{who.get()[0]}</span><ModelId id={who.get()[1]} />
          {props.run.finished ? <span>{ago(props.run.finished)}</span> : null}
        </Meta>
      </p>
      {used.get().length ? <p class="line num"><Meta><For each={used.get()}>{(f) => <span>{f()}</span>}</For></Meta></p> : null}
      {total.get().length ? <p class="line num"><Meta><span>All runs</span><For each={total.get()}>{(f) => <span>{f()}</span>}</For></Meta></p> : null}
      {used.get().length ? <p class="last-note">Tokens and cost as reported by the agent.</p> : null}
    </div>
  );
}

export function AgentPanel(props: {
  job: LabelJob; agents: readonly LabelAgent[] | undefined; agentsError: unknown; retryAgents: () => void;
  choice: AgentChoice; instructions?: string; instructionsError: string | null; instructionsSaved?: boolean;
  otherInstructions?: string | null; onresolveinstructions?: (keepDraft: boolean) => void;
  starting: boolean; startError: unknown; lost: boolean;
  onsaveinstructions: () => void; onstart: () => void; onagain: () => void; onstop: () => void; onedit: () => void;
}) {
  const instructions = bindable(props, 'instructions', ''), uid = createUniqueId();
  const running = computed(() => props.job.status !== 'idle'), run = computed(() => props.job.run);
  const who = computed((): [string, string] => (run.get() ? runAgent(run.get()!, props.agents) : ['', '']));
  const failed = computed(() => !running.get() && run.get()?.outcome === 'failed');
  const n = computed(() => toLabel(props.job)), agent = computed(() => props.choice.agent);
  function resolveInstructions(keepDraft: boolean) {
    props.onresolveinstructions?.(keepDraft);
    document.getElementById(`${uid}-instructions`)?.focus();
  }
  const why = computed(() =>
    props.job.counts.images === 0 ? 'Add images to label first'
      : !agent.get() ? (props.agents ? 'Install Claude Code, Codex or Antigravity on the server’s machine' : 'Checking which agents are installed')
      : props.otherInstructions != null ? 'Review the changed instructions first'
      : instructions.get().length > INSTRUCTIONS_MAX ? 'Shorten the instructions first' : null,
  );
  const done = computed(() => { const r = run.get(); return r ? r.done + r.failed : 0; });
  const waiting = computed(() => props.job.status === 'running' && !!run.get() && done.get() === 0);
  const elapsed = signal(0);
  effect(() => {
    const r = run.get();
    if (!waiting.get() || !r) return;
    const from = Date.parse(r.started), tick = () => elapsed.set(Math.max(0, (Date.now() - from) / 1000));
    tick();
    const t = setInterval(tick, 1000);
    return () => clearInterval(t);
  });

  return (
    <Panel title="Agent" pad="none">
      <div class="sec run">
        {running.get() && run.get() ? (
          <>
            <div class="progress">
              <p class="p-head num"><b>{num(run.get()!.done)} of {images(run.get()!.total)} labeled</b>{run.get()!.failed ? <span class="faint">{num(run.get()!.failed)} failed</span> : null}</p>
              <Progress value={run.get()!.total ? done.get() / run.get()!.total : 0} size="md" tone={props.lost ? 'neutral' : 'accent'} label={`${done.get()} of ${count(run.get()!.total, 'image')} done`} />
              {waiting.get() ? <p class="p-wait num">{AGENT_NAME[run.get()!.agent]} is working on the first images · {duration(elapsed.get())}</p> : null}
              <p class="p-meta"><Meta><span>{who.get()[0]}</span><ModelId id={who.get()[1]} /><span>{run.get()!.effort} effort</span>{run.get()!.fast ? <span>fast</span> : null}</Meta></p>
            </div>
            {props.job.status === 'stopping' ? <p class="note">Stopping: ending the calls in flight.</p> : <Button variant="danger" icon={Square} block onclick={props.onstop}>Stop</Button>}
          </>
        ) : (
          <>
            {failed.get() && run.get() ? (
              <>
                <Callout tone="danger" icon={CircleAlert} title={`${AGENT_NAME[run.get()!.agent]} stopped`} role="alert" label="Last run failed">
                  <CodeText text={sentence(run.get()!.error ?? 'The agent kept failing.')} />
                </Callout>
                {run.get()!.hint ? <p class="note"><CodeText text={sentence(run.get()!.hint!)} /></p> : null}
              </>
            ) : null}
            {n.get() > 0 || props.job.counts.images === 0 ? (
              <>
                <Gate reason={why.get()}>
                  {(reason) => (
                    <Button variant={reason() ? 'secondary' : 'primary'} icon={failed.get() ? RotateCw : Sparkles} block loading={props.starting} disabled={!!reason()} aria-describedby={reason()} onclick={props.onstart}>
                      {failed.get() ? 'Try again' : n.get() > 0 ? `Label ${images(n.get())}` : 'Label images'}
                    </Button>
                  )}
                </Gate>
                {why.get() ? <p class="note" data-gate-why>{why.get()}</p> : agent.get() ? (
                  <p class="note">{agent.get()!.name} · {modelLabel(props.choice.model || null, agent.get())} · {props.choice.effort} effort{props.choice.fast ? ' · fast' : ''}. The boxes are a draft for you to review.</p>
                ) : null}
              </>
            ) : (
              <>
                <p class="note">Every image has labels. Review them, then create a dataset.</p>
                <Button icon={RotateCw} block disabled={!agent.get()} onclick={props.onagain}>Label all again</Button>
              </>
            )}
            {props.startError ? <ErrorState error={props.startError} title="Could not start the agent" compact /> : null}
            {run.get() ? <LastRun job={props.job} run={run.get()!} agents={props.agents} /> : null}
          </>
        )}
      </div>
      {!running.get() ? (
        <div class="sec">
          <AgentFields agents={props.agents} agentsError={props.agentsError} retryAgents={props.retryAgents} choice={props.choice} />
          {props.choice.fastOffered ? (
            <Switch label="Fast" hint={`${agent.get()!.name}'s faster service tier: answers sooner and uses more of the account's usage.`} checked={props.choice.fast} onchange={(on) => (props.choice.fast = on)} />
          ) : null}
        </div>
      ) : null}

      <div class="sec">
        <Field label="Instructions" for={`${uid}-instructions`} error={props.instructionsError} hint={running.get() ? 'You can edit these after the run.' : props.instructionsSaved ? 'Saved. Sent with every image.' : 'Describe what to include or ignore. Sent with every image.'}>
          <TextArea id={`${uid}-instructions`} bind:value={instructions} rows={running.get() ? 3 : 5} readonly={running.get() || props.starting} placeholder="None: the agent goes by the class names alone." onblur={props.onsaveinstructions} />
        </Field>
        {props.otherInstructions != null ? (
          <div class="progress">
            <p class="note" role="status">Instructions changed elsewhere. Your draft is above. The saved version is below.</p>
            <div class="saved-copy">{props.otherInstructions || 'No instructions'}</div>
            {!running.get() ? (
              <div class="chips">
                <Button size="sm" onclick={() => resolveInstructions(false)}>Use saved</Button>
                <Button size="sm" onclick={() => resolveInstructions(true)}>Edit my draft</Button>
              </div>
            ) : null}
          </div>
        ) : null}
        <Field label="Classes" aside={() => (
          <Gate reason={running.get() ? 'Classes can be changed once the agent is done' : null}>
            {(reason) => <Button variant="ghost" size="sm" icon={Pencil} disabled={!!reason()} aria-describedby={reason()} onclick={props.onedit}>Edit</Button>}
          </Gate>
        )}>
          <ul class="chips" aria-label="Classes"><Index each={props.job.classes}>{(c, i) => <li class="chip"><span class="sw" style:background={classColor(i)}></span>{c()}</li>}</Index></ul>
        </Field>
      </div>
    </Panel>
  );
}

css`
  .sk { display: grid; gap: var(--space-2); }
  .sec { display: grid; gap: var(--space-4); padding: var(--space-4); border-top: 1px solid var(--line-subtle); }
  .sec:first-child { border-top: 0; }
  .sec.run { gap: var(--space-3); }
  .sec :global(.seg) { justify-self: start; }
  .chips { display: flex; flex-wrap: wrap; gap: var(--space-1); }
  .saved-copy { max-height: 144px; overflow: auto; white-space: pre-wrap; overflow-wrap: anywhere; padding: var(--space-2); background: var(--bg-active); border-radius: var(--radius-sm); font-size: var(--type-sm-size); }
  .chip { display: inline-flex; align-items: center; gap: 6px; min-height: 24px; padding: 0 var(--space-2); border-radius: var(--radius-sm); background: var(--bg-active); font-size: var(--type-sm-size); overflow-wrap: anywhere; }
  .sw { flex: none; width: 8px; height: 8px; border-radius: 2px; }
  .progress { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--space-2); }
  .p-head { display: flex; justify-content: space-between; gap: var(--space-3); }
  .p-head b { font-weight: var(--weight-medium); }
  .p-meta, .p-wait, .note, .line { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); max-inline-size: none; }
  .last { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--space-1); padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); }
  .last-note { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  :global(.ui-meta) > .model { display: flex; white-space: normal; }
  .model > span { min-width: 0; overflow-wrap: anywhere; }
`;
