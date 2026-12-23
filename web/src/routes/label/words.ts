// Shared copy and formatting for labeling jobs, runs, usage, and editor status messages.
import type { LabelAgent, LabelImage, LabelJob, LabelRun, LabelUsage, RunStatus } from '$lib/api/types';
import { num, sentence, usd } from '$lib/format';
import { AGENT_NAME, CLASSES_MAX } from '$lib/label';

export const OUTCOME: Record<NonNullable<LabelRun['outcome']>, string> = { completed: 'Completed', stopped: 'Stopped', failed: 'Failed' };
export const toLabel = (job: LabelJob) => job.counts.pending + job.counts.failed;
export const images = (n: number) => `${num(n)} ${n === 1 ? 'image' : 'images'}`;

export function jobStatus(job: LabelJob): { status: RunStatus; label: string } {
  if (job.status === 'running') return { status: 'running', label: 'Labeling' };
  if (job.status === 'stopping') return { status: 'stopping', label: 'Stopping' };
  if (job.run?.outcome === 'failed' && toLabel(job) > 0) return { status: 'failed', label: 'Last run failed' };
  return { status: 'queued', label: 'Idle' };
}

export function leftOutText(names: readonly string[]): string {
  const shown = names.length > 4 ? [...names.slice(0, 3), `${num(names.length - 3)} more`] : names;
  const list = shown.length > 1 ? `${shown.slice(0, -1).join(', ')} and ${shown.at(-1)}` : (shown[0] ?? '');
  return `Only ${num(CLASSES_MAX)} classes fit: ${list} ${names.length === 1 ? 'was' : 'were'} not added.`;
}

export const modelLabel = (model: string | null, agent: LabelAgent | undefined): string =>
  !model ? 'Default model' : (agent?.models.find((m) => m.id === model)?.label ?? model);

export const runAgent = (run: LabelRun, agents: readonly LabelAgent[] | undefined): [string, string] =>
  [AGENT_NAME[run.agent], modelLabel(run.model, agents?.find((a) => a.id === run.agent))];

export const tokens = (n: number): string =>
  n < 1000 ? num(n) : n < 1e6 ? `${num(n / 1000, n < 1e5 ? 1 : 0)}k` : `${num(n / 1e6, 1)}M`;

export function usageFacts(u: LabelUsage): string[] {
  if (u.calls === 0) return [];
  return [
    `${num(u.calls)} ${u.calls === 1 ? 'call' : 'calls'}`,
    `${tokens(u.input_tokens)} tokens in${u.cached_input_tokens ? ` (${tokens(u.cached_input_tokens)} cached)` : ''}`,
    `${tokens(u.output_tokens)} out`,
    ...(u.cost_usd !== null ? [usd(u.cost_usd)] : []),
  ];
}

export function askOutcome(run: LabelRun, img: LabelImage | undefined): { tone: 'success' | 'info' | 'error'; title: string; detail?: string } | null {
  const failed = `${AGENT_NAME[run.agent]} could not label it again`;
  const said = (...parts: (string | null | undefined)[]) => parts.flatMap((p) => (p ? [sentence(p)] : [])).join(' ') || undefined;
  if (run.outcome === 'failed') return { tone: 'error', title: failed, detail: said(run.error, run.hint) };
  if (run.outcome === 'stopped') return { tone: 'info', title: 'The run was stopped', detail: 'The image keeps the boxes it had.' };
  if (!img || img.status === 'labeling') return null;
  if (img.status === 'failed') return { tone: 'error', title: failed, detail: said(img.error) };
  if (img.error) return { tone: 'error', title: failed, detail: said(img.error, 'It keeps the boxes it had.') };
  return { tone: 'success', title: 'New boxes', detail: imageState(img) };
}

export function imageState(img: LabelImage): string {
  if (img.status === 'labeling') return 'The agent is labeling it';
  if (img.status === 'failed') return img.error ? `The agent could not label it: ${img.error}` : 'The agent could not label it';
  if (img.status === 'pending') return 'Not labeled yet';
  const n = img.boxes.length;
  const what = n === 0 ? 'No objects' : `${num(n)} ${n === 1 ? 'box' : 'boxes'}`;
  const sourceText = img.source === 'manual' ? 'edited by hand' : img.source === 'model' ? 'proposed by model' : 'drawn by the agent';
  const by = `${what}, ${sourceText}`;
  const state = img.reviewed ? `${by}, reviewed` : by;
  return img.error ? `${state}. Last ask failed: ${img.error}` : state;
}

export function leaveDescription(file: string | undefined, locked: boolean, elsewhere: boolean, awaitingImage = false): string {
  const base = `${file ?? 'This image'} has boxes you have not saved.`;
  if (locked) return `${base} The agent is labeling this image right now, so Save is unavailable until it finishes. Stay to save once it is done, or discard your changes.`;
  if (awaitingImage) return `${base} Stay and load the image to save your edits, or discard them to continue.`;
  if (elsewhere) return `${base} Its labels were also saved from another tab or window while you edited: Save replaces them with yours; Discard keeps those.`;
  return base;
}

/** True when an image carries unreviewed model-proposed labels from video mining or pre-labeling. */
export const isUnreviewedModelProposal = (img: LabelImage | undefined): boolean =>
  !!img && img.status === 'labeled' && img.source === 'model' && !img.reviewed;

/** True when an image is an unreviewed model proposal with 0 boxes awaiting explicit empty-frame confirmation. */
export const isEmptyModelProposal = (img: LabelImage | undefined): boolean =>
  isUnreviewedModelProposal(img) && img!.boxes.length === 0;

/** Primary approval button label in the labeling editor for an unreviewed labeled image. */
export function reviewActionLabel(img: LabelImage | undefined): string {
  if (!isUnreviewedModelProposal(img)) return 'Looks right';
  return img!.boxes.length === 0 ? 'Confirm empty frame' : 'Approve proposals';
}
