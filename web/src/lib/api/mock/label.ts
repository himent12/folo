// Mock agent labeling (docs/API.md): agent catalog/validation, deterministic job simulation, and dataset export.

import { AGENT_NAME, boxRevision, classChangeError, classesError, folderPath, folderPathError, INSTRUCTIONS_MAX, JOB_NAME_MAX, NOTE_MAX } from '../../label';
import { ApiError, type LabelEventHandlers } from '../client';
import type {
  Box, CreateLabelJob, LabelAgent, LabelAgentId, LabelDatasetRequest, LabelEffort, LabelImage, LabelImagePage,
  LabelImagesAdded, LabelImagesQuery, LabelImageStatus, LabelJob, LabelOutcome, LabelUsage, LogLine, SkippedImage,
  StartLabeling, UpdateLabelJob,
} from '../types';
import { image, specs, total, type MockDatasetSpec } from './datasets';
import { renderImage } from './render';
import { hash, hashBytes } from './rng';
import {
  agentCallUsage, clamp, EventHub, HOUR, imageSize, inventBoxes, iso, MIN, normPath, pageSlice, plural,
  predictBoxes, round, shortId, sliceLogs, UrlCache,
} from './util';

export const BATCH_MS = 1500;
const MAX_IMAGES = 10_000;
const FULL = `a job holds at most ${MAX_IMAGES} images`;
const LEFT_OUT = "the agent's reply left this image out";
const EFFORT_SUFFIXES = ['minimal', 'low', 'medium', 'high', 'xhigh', 'max'] as const;
const DEFAULT_BATCH: Record<LabelAgentId, number> = { claude: 4, codex: 8, antigravity: 8 };
const QUALITY: Record<string, number> = {
  sonnet: 0.86, haiku: 0.74, opus: 0.92,
  'gemini-4-neon': 0.91, 'gemini-4-hydrogen': 0.88, 'gemini-4-carbon': 0.84, 'gemini-4-argon': 0.8, 'gemini-3.8-flash': 0.78,
};

const inRange = (v: number | null | undefined, max: number) => v == null || (Number.isInteger(v) && v >= 1 && v <= max);

export function checkAgentId(agent: string): asserts agent is LabelAgentId {
  if (agent !== 'claude' && agent !== 'codex' && agent !== 'antigravity')
    throw new ApiError(422, 'invalid_body', `field \`agent\`: unknown variant \`${String(agent)}\`, expected \`claude\`, \`codex\` or \`antigravity\``);
}

export function checkMockModel(rawModel: string | null | undefined): string | null {
  const model = rawModel?.trim() || null;
  if (model && !/^[A-Za-z0-9._:/[\]-]{1,100}$/.test(model))
    throw new ApiError(400, 'invalid_body', 'model must be at most 100 characters of A-Z a-z 0-9 . _ : / - [ ]');
  return model;
}

export function resolveAgentRequest(
  agent: LabelAgentId, rawModel: string | null | undefined, explicitEffort: LabelEffort | null | undefined,
  defaultModel: string | null, defaultEffort: LabelEffort,
): { model: string | null; effort: LabelEffort } {
  const model = checkMockModel(rawModel);
  if (agent === 'antigravity' && model) {
    const lower = model.toLowerCase();
    for (const suffix of EFFORT_SUFFIXES) {
      const tail = `-${suffix}`;
      if (lower.endsWith(tail) && model.length > tail.length) {
        const mapped: LabelEffort = suffix === 'minimal' || suffix === 'low' ? 'low' : suffix === 'medium' ? 'medium' : 'high';
        if (explicitEffort && explicitEffort !== mapped)
          throw new ApiError(400, 'invalid_body', `model '${model}' already specifies effort '${suffix}', which conflicts with effort '${explicitEffort}': omit effort or pass the base model '${model.slice(0, -tail.length)}'`);
        return { model, effort: mapped };
      }
    }
  }
  return { model: model ?? defaultModel, effort: explicitEffort ?? defaultEffort };
}

export function mockAgents(codex: boolean): LabelAgent[] {
  const mk = (id: LabelAgentId, available: boolean, version: string, models: LabelAgent['models'], default_model: string | null, fast: boolean, hint: string): LabelAgent => ({
    id, name: AGENT_NAME[id], available, version: available ? version : null, models, default_model, default_effort: 'low', fast, hint: available ? null : hint,
  });
  return [
    mk('claude', true, '2.1.302', [{ id: 'haiku', label: 'Haiku' }, { id: 'sonnet', label: 'Sonnet' }, { id: 'opus', label: 'Opus' }], 'haiku', false, ''),
    mk('codex', codex, '0.58.0', [
      { id: 'gpt-6.1-sol', label: 'GPT-6.1-Sol', fast: true }, { id: 'gpt-6-astra', label: 'GPT-6-Astra', fast: true },
      { id: 'gpt-6.1-terra', label: 'GPT-6.1 Terra', fast: true }, { id: 'gpt-6-luna', label: 'GPT-6-Luna', fast: true },
    ], null, true, 'Install Codex (npm install -g @openai/codex) and sign in with `codex login`, or set FOLO_CODEX_BIN to its path.'),
    mk('antigravity', codex, '1.5.13', [
      { id: 'gemini-4-neon', label: 'Gemini 4 Neon' }, { id: 'gemini-4-hydrogen', label: 'Gemini 4 Hydrogen' },
      { id: 'gemini-4-carbon', label: 'Gemini 4 Carbon' }, { id: 'gemini-4-argon', label: 'Gemini 4 Argon' }, { id: 'gemini-3.8-flash', label: 'Gemini 3.8 Flash' },
    ], null, false, 'Install Antigravity CLI (https://antigravity.google/docs/getting-started) and sign in by running `agy` once, or set FOLO_ANTIGRAVITY_BIN to its path.'),
  ];
}

export type ImgSource = { spec: MockDatasetSpec; index: number } | { blob: Blob; key: string };

type Img = LabelImage & { from: ImgSource; before: { status: LabelImageStatus; error: string | null } | null; failures: number };
type Run = {
  agent: LabelAgentId; model: string | null; effort: LabelEffort; fast: boolean; note: string;
  startedAt: number; finishedAt: number | null; ids: string[]; left: Set<string>;
  batch: number; parallel: number; applied: number; done: number; failed: number;
  outcome: LabelOutcome | null; error: string | null; hint: string | null; usage: LabelUsage; stopAt: number | null;
};
type Job = {
  id: string; name: string; classes: string[]; instructions: string; createdAt: number;
  images: Img[]; run: Run | null; usage: LabelUsage; datasetId: string | null; logs: LogLine[]; nextImage: number; runs: number;
};

const zeroUsage = (): LabelUsage => ({ calls: 0, input_tokens: 0, cached_input_tokens: 0, output_tokens: 0, cost_usd: null });
function addUsage(a: LabelUsage, b: LabelUsage) {
  a.calls += b.calls;
  a.input_tokens += b.input_tokens;
  a.cached_input_tokens += b.cached_input_tokens;
  a.output_tokens += b.output_tokens;
  if (b.cost_usd !== null) a.cost_usd = round((a.cost_usd ?? 0) + b.cost_usd, 6);
}

const serializeImage = ({ id, file, width, height, status, boxes, source, error, reviewed }: Img): LabelImage =>
  ({ id, file, width, height, status, boxes, source, error, reviewed: reviewed && status === 'labeled' });

function serializeJob(j: Job): LabelJob {
  const counts = { images: j.images.length, pending: 0, labeled: 0, failed: 0, boxes: 0 };
  for (const im of j.images) {
    const s = im.status === 'labeling' ? (im.before?.status ?? 'pending') : im.status;
    if (s === 'labeled') {
      counts.labeled++;
      counts.boxes += im.boxes.length;
    } else if (s === 'failed') counts.failed++;
    else counts.pending++;
  }
  const r = j.run;
  return {
    id: j.id, name: j.name, classes: [...j.classes], instructions: j.instructions, created: iso(j.createdAt),
    status: !r || r.outcome ? 'idle' : r.stopAt !== null ? 'stopping' : 'running', counts,
    run: r
      ? {
          agent: r.agent, model: r.model, effort: r.effort, ...(r.fast ? { fast: true } : {}),
          started: iso(r.startedAt), finished: r.finishedAt === null ? null : iso(r.finishedAt),
          total: r.ids.length - r.left.size, done: r.done, failed: r.failed, outcome: r.outcome,
          error: r.error, ...(r.hint ? { hint: r.hint } : {}), usage: { ...r.usage },
        }
      : null,
    usage: { ...j.usage }, dataset_id: j.datasetId,
  };
}

function draftBoxes(j: Job, im: Img, r: Run): Box[] {
  const seed = hash(`${j.id}:${im.id}:${j.runs}`);
  const quality = Math.min(0.97, (r.model ? (QUALITY[r.model] ?? 0.85) : 0.85) + (r.effort === 'high' ? 0.04 : r.effort === 'medium' ? 0.02 : 0) + (r.note ? 0.03 : 0));
  const drawn = 'spec' in im.from
    ? predictBoxes(
        image(im.from.spec, im.from.index).boxes.flatMap((b) => {
          const c = j.classes.findIndex((x) => x.toLowerCase() === (im.from as { spec: MockDatasetSpec }).spec.classes[b.class]?.toLowerCase());
          return c < 0 ? [] : [{ ...b, class: c }];
        }),
        im.width, im.height, quality, seed, j.classes.length,
      ).filter((b) => b.score >= 0.3)
    : inventBoxes(im.width, im.height, seed, j.classes.length).filter((b) => b.score >= 0.5);
  return drawn.map(({ class: c, x1, y1, x2, y2 }) => ({ class: c, x1, y1, x2, y2 }));
}

const runSummary = (r: Run) => {
  const n = r.ids.length - r.left.size;
  const u = r.usage;
  return `${r.done} of ${n} ${plural(n, 'image')} labeled, ${r.failed} failed · ${u.calls} ${plural(u.calls, 'call')}, ${u.input_tokens} tokens in, ${u.output_tokens} out`;
};

export class MockLabeling {
  #jobs: Job[] = [];
  #hub = new EventHub<LabelEventHandlers>();
  #urls = new UrlCache();
  #next = 1;

  constructor(readonly t0: number, seeded: boolean, readonly codex = false) {
    if (seeded) this.#seed();
  }

  #seed() {
    const t0 = this.t0;
    const seedJob = (id: string, name: string, classes: string[], instr: string, at: number, dsId: string, first: number, count: number, prefix: string) => {
      const j = this.#make(id, name, classes, instr, at);
      const s = specs.find((x) => x.id === dsId)!;
      for (let idx = first; idx < first + count; idx++) {
        const d = image(s, idx);
        j.images.push(this.#img(j, `${prefix}-${String(idx + 1).padStart(4, '0')}.jpg`, d.width, d.height, { spec: s, index: idx }));
      }
      return j;
    };

    const failed = seedJob('lb_9e44', 'parts-bench', ['bolt', 'nut', 'washer'], '', t0 - 26 * HOUR, 'ds_fasteners', 1500, 24, 'bench');
    this.#run(failed, { agent: 'claude', image_ids: failed.images.slice(0, 8).map((i) => i.id) }, t0 - 26 * HOUR + MIN);
    this.advance(failed, t0);
    this.#run(failed, { agent: 'claude' }, t0 - 25 * HOUR);
    for (const im of failed.images) if (im.status === 'labeling') this.#giveBack(im);
    Object.assign(failed.run!, { outcome: 'failed', finishedAt: t0 - 25 * HOUR + 4000, error: 'Not logged in · Please run /login', hint: 'Sign in to Claude Code on the server’s machine (run `claude` and follow /login), then start the run again.' });
    failed.run!.usage.calls = 1;
    failed.usage.calls += 1;
    this.#log(failed, t0 - 25 * HOUR + 4000, 'error', `${AGENT_NAME.claude} stopped: Not logged in · Please run /login (${runSummary(failed.run!)})`);

    const done = seedJob('lb_51d0', 'fasteners-review', ['bolt', 'nut', 'washer', 'screw'], 'Label every bolt, nut, washer and screw, also partly hidden ones. A spring washer is a washer.', t0 - 5 * HOUR, 'ds_fasteners', 600, 36, 'line');
    this.#run(done, { agent: 'claude' }, t0 - 3 * HOUR);
    this.advance(done, t0 - 3 * HOUR + 30 * MIN);
    this.#run(done, { agent: 'claude', note: 'Washers under a nut count too.' }, t0 - 2 * HOUR);
    this.advance(done, t0);
    done.images.slice(4, 7).forEach((im, k) => Object.assign(im, { boxes: im.boxes.slice(0, Math.max(1, im.boxes.length - k)), source: 'manual' }));
    for (const im of done.images.slice(20, 22)) Object.assign(im, { boxes: [], source: 'manual' });
    for (const im of done.images.slice(0, 22)) im.reviewed = true;

    const live = seedJob('lb_3f9a', 'shapes-sorting', ['circle', 'square', 'triangle', 'star'], 'Label every circle, square, triangle and star, also partly hidden ones. Ignore hexagons and crosses.', t0 - 40 * MIN, 'ds_shapes_hard', 0, 96, 'tray');
    this.#run(live, { agent: 'claude', model: 'sonnet', effort: 'low' }, t0 - 12_000);
    this.advance(live, t0);

    seedJob('lb_7c21', 'warehouse-bins', ['bolt', 'nut', 'washer', 'screw'], 'Label every bolt, nut, washer and screw, also partly hidden ones. Ignore the rivets on the conveyor.', t0 - 20 * MIN, 'ds_fasteners', 900, 40, 'bin');
  }

  #make(id: string, name: string, classes: string[], instructions: string, createdAt: number): Job {
    const job: Job = { id, name, classes, instructions, createdAt, images: [], run: null, usage: zeroUsage(), datasetId: null, logs: [], nextImage: 1, runs: 0 };
    this.#jobs.unshift(job);
    return job;
  }

  #img = (job: Job, file: string, width: number, height: number, from: ImgSource): Img => ({
    id: String(job.nextImage++), file, width, height, status: 'pending', boxes: [], source: null, error: null, reviewed: false, from, before: null, failures: 0,
  });

  #job(id: string, now?: number): Job {
    const j = this.#jobs.find((x) => x.id === id);
    if (!j) throw new ApiError(404, 'label_job_not_found', `No labeling job with id ${id}.`, 'List them with GET /api/label/jobs.');
    if (now !== undefined) this.advance(j, now);
    return j;
  }

  #image(job: Job, imageId: string): Img {
    const im = job.images.find((i) => i.id === imageId);
    if (!im) throw new ApiError(404, 'label_image_not_found', `Job ${job.name} has no image ${imageId}.`);
    return im;
  }

  #active = (j: Job) => !!j.run && !j.run.outcome;
  #busy = (j: Job) => new ApiError(409, 'label_job_active', `An agent is labeling images of ${j.name}.`, 'Wait for the run to finish, or stop it first.');

  jobs(now: number): LabelJob[] {
    for (const j of this.#jobs) this.advance(j, now);
    return [...this.#jobs].sort((a, b) => b.createdAt - a.createdAt).map(serializeJob);
  }

  job(id: string, now: number): LabelJob { return serializeJob(this.#job(id, now)); }

  images(id: string, q: LabelImagesQuery, now: number): LabelImagePage {
    const j = this.#job(id, now);
    if (q.status && !['pending', 'labeling', 'labeled', 'failed'].includes(q.status))
      throw new ApiError(400, 'invalid_query', `unknown status \`${q.status}\`: pending, labeling, labeled or failed`);
    const all = j.images.filter((i) => (!q.status || i.status === q.status) && (!q.ids || q.ids.includes(i.id)));
    return { total: all.length, images: pageSlice(all, q.offset, q.limit, 1000).map(serializeImage) };
  }

  logs(id: string, limit: number, now: number): { lines: LogLine[] } { return { lines: sliceLogs(this.#job(id, now).logs, limit) }; }

  imageUrl(jobId: string, imageId: string, thumb?: number): Promise<string> {
    const from = this.#image(this.#job(jobId), imageId).from;
    const key = 'blob' in from ? from.key : `${from.spec.id}/${from.index}/${thumb ?? 0}`;
    return this.#urls.get(key, () => ('blob' in from ? Promise.resolve(from.blob) : renderImage(from.spec, image(from.spec, from.index), from.index, thumb)));
  }

  labeled(id: string, now: number): { name: string; classes: string[]; images: { file: string; width: number; height: number; boxes: Box[]; from: ImgSource }[] } {
    const j = this.#job(id, now);
    return {
      name: j.name, classes: [...j.classes],
      images: j.images.filter((i) => i.status === 'labeled').map((i) => ({ file: i.file, width: i.width, height: i.height, boxes: i.boxes.map((b) => ({ ...b })), from: i.from })),
    };
  }

  #checkJobFields(b: UpdateLabelJob) {
    if (b.name !== undefined && (!b.name.trim() || b.name.trim().length > JOB_NAME_MAX))
      throw new ApiError(400, 'invalid_body', `field \`name\`: must not be blank, at most ${JOB_NAME_MAX} characters`);
    const ce = b.classes ? classesError(b.classes) : null;
    if (ce) throw new ApiError(400, 'invalid_body', `field \`classes\`: ${ce}`);
    if (b.instructions !== undefined && b.instructions.length > INSTRUCTIONS_MAX)
      throw new ApiError(400, 'invalid_body', `field \`instructions\`: at most ${INSTRUCTIONS_MAX} characters`);
  }

  create(body: CreateLabelJob, now: number): LabelJob {
    this.#checkJobFields(body);
    const folder = body.path && folderPath(body.path) ? this.#folder(body.path) : null;
    const job = this.#make(shortId('lb', body.name + now + this.#next++), body.name.trim(), body.classes.map((c) => c.trim()), body.instructions ?? '', now);
    if (folder) this.#import(job, folder);
    return serializeJob(job);
  }

  update(id: string, body: UpdateLabelJob, now: number): LabelJob {
    const j = this.#job(id, now);
    if (this.#active(j)) throw this.#busy(j);
    this.#checkJobFields(body);
    if (body.classes) {
      const ce = classChangeError(j.classes, body.classes, j.images.some((i) => i.boxes.length > 0));
      if (ce) throw new ApiError(400, 'invalid_body', `field \`classes\`: ${ce}`);
      j.classes = body.classes.map((c) => c.trim());
    }
    if (body.name !== undefined) j.name = body.name.trim();
    if (body.instructions !== undefined) j.instructions = body.instructions;
    return this.#emitJob(j);
  }

  delete(id: string, now: number) {
    const j = this.#job(id, now);
    if (this.#active(j)) throw this.#busy(j);
    this.#jobs = this.#jobs.filter((x) => x !== j);
  }

  #folder(raw: string): MockDatasetSpec {
    const path = folderPath(raw);
    if (folderPathError(path)) throw new ApiError(400, 'invalid_body', `path must be a full path: ${path} is relative`);
    const s = specs.find((d) => normPath(d.path) === normPath(path));
    if (!s) throw new ApiError(404, 'path_not_found', `No folder at ${path}.`, 'The demo server cannot read your disk: try one of its own folders, such as D:/data/shapes.');
    return s;
  }

  #pushImage(job: Job, file: string, width: number, height: number, from: ImgSource, added: Img[], skipped: SkippedImage[], skipFile = file) {
    if (job.images.length >= MAX_IMAGES) return void skipped.push({ file: skipFile, reason: FULL });
    const taken = new Set(job.images.map((i) => i.file.toLowerCase()));
    let name = file;
    if (taken.has(name.toLowerCase())) {
      const dot = file.lastIndexOf('.');
      const [stem, ext] = dot > 0 ? [file.slice(0, dot), file.slice(dot)] : [file, ''];
      for (let k = 2; taken.has(name.toLowerCase()); k++) name = `${stem}-${k}${ext}`;
    }
    const im = this.#img(job, name, width, height, from);
    job.images.push(im);
    added.push(im);
  }

  #import(job: Job, spec: MockDatasetSpec): LabelImagesAdded {
    const added: Img[] = [];
    const skipped: SkippedImage[] = [];
    for (let index = 0; index < total(spec); index++) {
      const d = image(spec, index);
      if (job.images.some((i) => 'spec' in i.from && i.from.spec.id === spec.id && i.from.index === index))
        skipped.push({ file: d.file, reason: 'the job already has this file' });
      else this.#pushImage(job, d.file.split('/').pop() ?? d.file, d.width, d.height, { spec, index }, added, skipped, d.file);
    }
    return this.#added(job, added, skipped);
  }

  importPath(id: string, path: string, now: number): LabelImagesAdded { return this.#import(this.#job(id, now), this.#folder(path)); }

  async upload(id: string, files: File[], now: number): Promise<LabelImagesAdded> {
    const j = this.#job(id);
    const added: Img[] = [];
    const skipped: SkippedImage[] = [];
    for (const f of files) {
      let size: { width: number; height: number };
      try {
        size = await imageSize(f);
      } catch {
        skipped.push({ file: f.name, reason: 'not a readable image' });
        continue;
      }
      const key = `upload:${hashBytes(new Uint8Array(await f.arrayBuffer()))}`;
      const same = j.images.find((i) => 'blob' in i.from && i.from.key === key);
      if (same) skipped.push({ file: f.name, reason: `the job already has this image (${same.file})` });
      else this.#pushImage(j, f.name, size.width, size.height, { blob: f, key }, added, skipped);
    }
    this.advance(j, now);
    return this.#added(j, added, skipped);
  }

  #added(job: Job, added: Img[], skipped: SkippedImage[]): LabelImagesAdded {
    if (added.length > 100) this.#hub.emit(job.id, (h) => h.reload?.({}));
    else for (const im of added) this.#hub.emit(job.id, (h) => h.image?.(serializeImage(im)));
    return { added: added.map(serializeImage), skipped, job: this.#emitJob(job) };
  }

  #claim(j: Job, im: Img) {
    if (im.status === 'labeling')
      throw new ApiError(409, 'label_job_active', `${im.file} is with the agent right now.`, 'Change it once that call is done, or stop the run.');
    const r = j.run;
    if (r && !r.outcome && r.ids.slice(r.applied * r.batch).includes(im.id)) r.left.add(im.id);
  }

  #expect(im: Img, expect: string | undefined) {
    const rev = boxRevision(im.boxes);
    if (expect !== undefined && expect !== rev)
      throw new ApiError(409, 'label_boxes_changed', `image '${im.id}' has other boxes than revision ${expect} (now ${rev})`);
  }

  updateImage(id: string, imageId: string, boxes: Box[], now: number, expect?: string): LabelImage {
    const j = this.#job(id, now);
    const im = this.#image(j, imageId);
    this.#expect(im, expect);
    if (boxes.length > 1000) throw new ApiError(400, 'invalid_body', 'field `boxes`: at most 1000');
    const clipped: Box[] = boxes.map((b) => {
      if (!Number.isInteger(b.class) || b.class < 0 || b.class >= j.classes.length)
        throw new ApiError(400, 'invalid_body', `field \`boxes\`: class ${b.class} is not one of the job's ${j.classes.length} classes`);
      if (![b.x1, b.y1, b.x2, b.y2].every(Number.isFinite)) throw new ApiError(400, 'invalid_body', 'field `boxes`: a coordinate is not a number');
      const c = {
        class: b.class,
        x1: clamp(Math.min(b.x1, b.x2), 0, im.width), y1: clamp(Math.min(b.y1, b.y2), 0, im.height),
        x2: clamp(Math.max(b.x1, b.x2), 0, im.width), y2: clamp(Math.max(b.y1, b.y2), 0, im.height),
      };
      if (c.x2 - c.x1 < 1 || c.y2 - c.y1 < 1) throw new ApiError(400, 'invalid_body', 'field `boxes`: a box has less than a pixel left inside the image');
      return c;
    });
    this.#claim(j, im);
    Object.assign(im, { boxes: clipped, status: 'labeled', source: 'manual', error: null, reviewed: true });
    const out = serializeImage(im);
    this.#hub.emit(j.id, (h) => h.image?.(out));
    this.#emitJob(j);
    return out;
  }

  reviewImage(id: string, imageId: string, reviewed: boolean, now: number, expect?: string): LabelImage {
    const j = this.#job(id, now);
    const im = this.#image(j, imageId);
    this.#expect(im, expect);
    if (im.status === 'labeling')
      throw new ApiError(409, 'label_job_active', `${im.file} is with the agent right now.`, 'Change it once that call is done, or stop the run.');
    if (im.status !== 'labeled') throw new ApiError(400, 'invalid_body', `image '${imageId}' has no labels to mark reviewed: save its boxes instead`);
    this.#claim(j, im);
    im.reviewed = reviewed;
    const out = serializeImage(im);
    this.#hub.emit(j.id, (h) => h.image?.(out));
    return out;
  }

  deleteImage(id: string, imageId: string, now: number) {
    const j = this.#job(id, now);
    const im = this.#image(j, imageId);
    this.#claim(j, im);
    j.images = j.images.filter((x) => x !== im);
    this.#hub.emit(j.id, (h) => h.removed?.({ id: im.id }));
    this.#emitJob(j);
  }

  start(id: string, body: StartLabeling, now: number): LabelJob {
    const j = this.#job(id, now);
    checkAgentId(body.agent);
    if ([...(body.note ?? '')].length > NOTE_MAX) throw new ApiError(400, 'invalid_body', `note must be at most ${NOTE_MAX} characters`);
    const model = checkMockModel(body.model);
    if (!inRange(body.batch, 16)) throw new ApiError(400, 'invalid_body', 'batch must be in 1..=16');
    if (!inRange(body.parallel, 8)) throw new ApiError(400, 'invalid_body', 'parallel must be in 1..=8');
    if (body.fast) {
      const offers = mockAgents(true).find((a) => a.id === body.agent);
      const why = !offers?.fast ? `${AGENT_NAME[body.agent]} has no faster service tier` : model && !offers.models.find((m) => m.id === model)?.fast ? `Codex's model catalog lists no faster service tier for ${model}` : null;
      if (why) throw new ApiError(400, 'invalid_body', `${why}: send "fast": false`);
    }
    const agent = mockAgents(this.codex).find((a) => a.id === body.agent);
    if (!agent?.available) throw new ApiError(501, 'not_supported', `${AGENT_NAME[body.agent]} is not installed on the server's machine.`, agent?.hint);
    const resolved = resolveAgentRequest(body.agent, model, body.effort, agent.default_model, agent.default_effort);
    if (this.#active(j)) throw new ApiError(409, 'label_job_active', `An agent is already labeling ${j.name}.`, 'Wait for the run to finish, or stop it first.');
    const unknown = body.image_ids?.find((x) => !j.images.some((i) => i.id === x));
    if (unknown) throw new ApiError(400, 'invalid_body', `image_ids: the job has no image '${unknown}'`);
    this.#run(j, { ...body, model: resolved.model, effort: resolved.effort, image_ids: body.image_ids ? [...new Set(body.image_ids)] : body.image_ids }, now);
    if (!j.run?.ids.length) {
      j.run = null;
      throw new ApiError(400, 'invalid_body', 'nothing to label: every image of the job is labeled', 'Start with `scope: all` to label them again.');
    }
    this.advance(j, now);
    return serializeJob(j);
  }

  #run(j: Job, body: StartLabeling, at: number) {
    const ids = body.image_ids ? [...body.image_ids] : j.images.filter((i) => body.scope === 'all' || i.status === 'pending' || i.status === 'failed').map((i) => i.id);
    const agent = mockAgents(true).find((a) => a.id === body.agent);
    const r: Run = {
      agent: body.agent, model: body.model ?? agent?.default_model ?? null, effort: body.effort ?? agent?.default_effort ?? 'low',
      fast: !!body.fast, note: body.note ?? '', startedAt: at, finishedAt: null, ids, left: new Set(),
      batch: body.batch ?? DEFAULT_BATCH[body.agent], parallel: body.parallel ?? 3,
      applied: 0, done: 0, failed: 0, outcome: null, error: null, hint: null, usage: zeroUsage(), stopAt: null,
    };
    j.run = r;
    j.runs++;
    if (!ids.length) return;
    const calls = Math.ceil(ids.length / r.batch);
    this.#log(j, at, 'info', `${AGENT_NAME[r.agent]} (${r.model ?? 'its default model'}, ${r.effort} effort) starts on ${ids.length} ${plural(ids.length, 'image')}: ${calls} ${plural(calls, 'call')} of up to ${r.batch}`);
    this.#send(j);
  }

  stop(id: string, now: number): LabelJob {
    const j = this.#job(id, now);
    const r = j.run;
    if (!r || r.outcome) throw new ApiError(409, 'label_job_not_active', `No agent is labeling ${j.name}.`);
    if (r.stopAt === null) {
      r.stopAt = now + 1000;
      this.#log(j, now, 'info', 'stop requested');
    }
    return this.#emitJob(j);
  }

  #batch = (r: Run, k: number) => r.ids.slice(k * r.batch, (k + 1) * r.batch);

  #send(j: Job) {
    const r = j.run!;
    const calls = Math.ceil(r.ids.length / r.batch);
    for (let k = r.applied; k < Math.min(calls, r.applied + r.parallel); k++)
      for (const id of this.#batch(r, k)) {
        const im = j.images.find((i) => i.id === id);
        if (!im || im.status === 'labeling' || r.left.has(id)) continue;
        im.before = { status: im.status, error: im.error };
        im.status = 'labeling';
        this.#hub.emit(j.id, (h) => h.image?.(serializeImage(im)));
      }
  }

  #giveBack(im: Img) {
    if (im.status !== 'labeling') return;
    Object.assign(im, { status: im.before?.status ?? 'pending', error: im.before?.error ?? null, before: null });
  }

  advance(j: Job, now: number) {
    const r = j.run;
    if (!r || r.outcome) return;
    if (r.stopAt !== null) {
      if (now < r.stopAt) return;
      for (const im of j.images)
        if (im.status === 'labeling') {
          this.#giveBack(im);
          this.#hub.emit(j.id, (h) => h.image?.(serializeImage(im)));
        }
      return this.#end(j, 'stopped', r.stopAt);
    }
    const calls = Math.ceil(r.ids.length / r.batch);
    const due = Math.min(calls, Math.floor((now - r.startedAt) / BATCH_MS));
    if (r.applied >= due) return;
    while (r.applied < due) {
      this.#answer(j, r.applied, r.startedAt + (r.applied + 1) * BATCH_MS);
      r.applied++;
    }
    this.#send(j);
    if (r.applied >= calls) this.#end(j, 'completed', r.startedAt + calls * BATCH_MS);
    else this.#emitJob(j);
  }

  #answer(j: Job, k: number, at: number) {
    const r = j.run!;
    const ids = this.#batch(r, k).filter((id) => !r.left.has(id));
    if (!ids.length) return;
    let boxes = 0;
    let labeled = 0;
    let leftOut = false;
    for (const id of ids) {
      const im = j.images.find((i) => i.id === id);
      if (!im) continue;
      im.before = null;
      if (im.failures === 0 && hash(`${j.id}:${im.id}`) % 13 === 0) {
        Object.assign(im, { status: 'failed', error: LEFT_OUT, reviewed: false });
        im.failures++;
        r.failed++;
        leftOut = true;
      } else {
        Object.assign(im, { status: 'labeled', boxes: draftBoxes(j, im, r), source: 'agent', error: null, reviewed: false });
        boxes += im.boxes.length;
        labeled++;
        r.done++;
      }
      this.#hub.emit(j.id, (h) => h.image?.(serializeImage(im)));
    }
    const usage = agentCallUsage(r.agent, r.model, r.effort, 1, ids.length, boxes, j.instructions.length, `${j.id}:${k}`, 60, k === 0 ? 0 : 1);
    addUsage(r.usage, usage);
    addUsage(j.usage, usage);
    this.#log(j, at, 'info', `call ${k + 1}: ${labeled} ${plural(labeled, 'image')} labeled, ${boxes} ${plural(boxes, 'box')} · ${usage.input_tokens} tokens in, ${usage.output_tokens} out`);
    if (hash(`${j.id}:drop:${k}:${j.runs}`) % 6 === 0) this.#log(j, at, 'warn', `call ${k + 1}: 1 box dropped (a label that is not a class, or a box that is not one)`);
    if (leftOut) this.#log(j, at, 'warn', `call ${k + 1}: ${LEFT_OUT}`);
  }

  #end(j: Job, outcome: LabelOutcome, at: number) {
    const r = j.run!;
    Object.assign(r, { outcome, finishedAt: at, stopAt: null });
    this.#log(j, at, 'info', `${AGENT_NAME[r.agent]} ${outcome === 'completed' ? 'is done' : 'was stopped'}: ${runSummary(r)}`);
    this.#emitJob(j);
  }

  dataset(id: string, body: LabelDatasetRequest, taken: readonly string[], now: number): MockDatasetSpec {
    const j = this.#job(id, now);
    if (this.#active(j)) throw this.#busy(j);
    const frac = body.val_fraction ?? 0.2;
    if (!(frac >= 0 && frac <= 0.5)) throw new ApiError(400, 'invalid_body', 'field `val_fraction`: between 0 and 0.5');
    const labeled = j.images.filter((i) => i.status === 'labeled');
    if (!labeled.length) throw new ApiError(400, 'invalid_dataset', `No image of ${j.name} is labeled yet.`, 'Label some images first.');
    const base = (body.name?.trim() || j.name).toLowerCase().replace(/[^a-z0-9-]+/g, '-').replace(/^-+|-+$/g, '') || 'labeled';
    let name = base;
    for (let k = 2; taken.includes(name); k++) name = `${base}-${k}`;
    const val = Math.min(labeled.length - 1, Math.round(labeled.length * frac));
    const first = labeled.find((i) => 'spec' in i.from)?.from;
    const look = first && 'spec' in first ? first.spec : specs[1]!;
    const counts = j.classes.map((_, c) => labeled.reduce((a, i) => a + i.boxes.filter((b) => b.class === c).length, 0));
    const dsId = shortId('ds', name + now);
    j.datasetId = dsId;
    this.#log(j, now, 'info', `dataset '${name}' made: ${labeled.length - val} train and ${val} val images`);
    return {
      ...look, id: dsId, name, path: `D:/folo/datasets/${name}`, format: 'yolo', classes: [...j.classes],
      classWeights: counts.map((c) => Math.max(1, c)),
      classShape: j.classes.map((_, c) => look.classShape[c] ?? 'square'),
      splits: { train: labeled.length - val, val, test: 0 },
      meanBoxes: counts.reduce((a, b) => a + b, 0) / labeled.length,
      emptyRate: labeled.filter((i) => !i.boxes.length).length / labeled.length,
      brokenLabels: 0, createdAgoS: (this.t0 - now) / 1000, seed: hash(j.id),
    };
  }

  announce(id: string, now: number) { this.#emitJob(this.#job(id, now)); }
  subscribe(id: string, h: LabelEventHandlers) { return this.#hub.subscribe(id, h); }
  tick(id: string, now: number) { const j = this.#jobs.find((x) => x.id === id); if (j) this.advance(j, now); }

  #emitJob(j: Job): LabelJob {
    const out = serializeJob(j);
    this.#hub.emit(j.id, (h) => h.job?.(out));
    return out;
  }

  #log(j: Job, at: number, level: LogLine['level'], message: string) {
    const line: LogLine = { t: iso(at), level, message };
    j.logs.push(line);
    if (j.logs.length > 5000) j.logs.splice(0, j.logs.length - 5000);
    this.#hub.emit(j.id, (h) => h.log?.(line));
  }
}
