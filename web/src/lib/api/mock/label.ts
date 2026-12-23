// Mock agent labeling (docs/API.md): agent catalog/validation, deterministic job simulation, and dataset export.
import { dhashRgb, dhashRgba, formatDhash, lumaGrid64x36Rgb, lumaGrid64x36Rgba, parseDhash } from '../../video/dhash';
import { AGENT_NAME, boxRevision, classChangeError, classesError, folderPath, folderPathError, INSTRUCTIONS_MAX, JOB_NAME_MAX, NOTE_MAX } from '../../label';
import { ApiError, type LabelEventHandlers } from '../client';
import type {
  Box, CreateLabelJob, LabelAgent, LabelAgentId, LabelDatasetRequest, LabelEffort, LabelImage, LabelImagePage,
  LabelImageProvenance, LabelImagesAdded, LabelImagesQuery, LabelImageStatus, LabelJob, LabelOutcome, LabelSplitSummary,
  LabelUsage, LogLine, SkippedImage, StartLabeling, UpdateLabelJob, UploadImageMeta,
} from '../types';
import { matchChunkMeta } from '../upload';
import { image, specs, total, type MockDatasetSpec } from './datasets';
import { planMockLabelSplit } from './labelSplit';
import { renderImage } from './render';
import { hash, hashBytes } from './rng';
import {
  agentCallUsage, badBody, clamp, conflict, decodeBmp24, EventHub, HOUR, imageSize, inventBoxes, iso, MIN, mustFind,
  normPath, pageSlice, plural, predictBoxes, round, shortId, sliceLogs, tryDecodeRgba, UrlCache,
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

/** Validates agent id, model syntax, availability, and effort resolution across labeling and benchmarks. */
export function resolveAvailableAgent(
  agents: readonly LabelAgent[], agentId: string, rawModel: string | null | undefined, explicitEffort: LabelEffort | null | undefined,
  beforeAvail?: (model: string | null) => void, beforeModel?: () => void,
): { agent: LabelAgentId; model: string | null; effort: LabelEffort } {
  if (agentId !== 'claude' && agentId !== 'codex' && agentId !== 'antigravity')
    throw new ApiError(422, 'invalid_body', `field \`agent\`: unknown variant \`${String(agentId)}\`, expected \`claude\`, \`codex\` or \`antigravity\``);
  beforeModel?.();
  const model = rawModel?.trim() || null;
  if (model && !/^[A-Za-z0-9._:/[\]-]{1,100}$/.test(model))
    throw badBody('model must be at most 100 characters of A-Z a-z 0-9 . _ : / - [ ]');
  beforeAvail?.(model);
  const agent = agents.find((a) => a.id === agentId);
  if (!agent?.available) throw new ApiError(501, 'not_supported', `${AGENT_NAME[agentId]} is not installed on the server's machine.`, agent?.hint);
  if (agentId === 'antigravity' && model) {
    const lower = model.toLowerCase();
    for (const suffix of EFFORT_SUFFIXES) {
      const tail = `-${suffix}`;
      if (lower.endsWith(tail) && model.length > tail.length) {
        const mapped: LabelEffort = suffix === 'minimal' || suffix === 'low' ? 'low' : suffix === 'medium' ? 'medium' : 'high';
        if (explicitEffort && explicitEffort !== mapped)
          throw badBody(`model '${model}' already specifies effort '${suffix}', which conflicts with effort '${explicitEffort}': omit effort or pass the base model '${model.slice(0, -tail.length)}'`);
        return { agent: agentId, model, effort: mapped };
      }
    }
  }
  return { agent: agentId, model: model ?? agent.default_model, effort: explicitEffort ?? agent.default_effort };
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
type Img = LabelImage & {
  from: ImgSource;
  before: { status: LabelImageStatus; error: string | null } | null;
  failures: number;
  contentKey: string;
  dhash: bigint | null;
  lumaGrid: Uint8Array | null;
};
type Run = {
  agent: LabelAgentId; model: string | null; effort: LabelEffort; fast: boolean; note: string;
  startedAt: number; finishedAt: number | null; ids: string[]; left: Set<string>;
  batch: number; parallel: number; applied: number; done: number; failed: number;
  outcome: LabelOutcome | null; error: string | null; hint: string | null; usage: LabelUsage; stopAt: number | null;
};
type Job = {
  id: string; name: string; classes: string[]; instructions: string; createdAt: number;
  images: Img[]; run: Run | null; usage: LabelUsage; datasetId: string | null; lastExport: LabelSplitSummary | null;
  logs: LogLine[]; nextImage: number; runs: number;
};

const zeroUsage = (): LabelUsage => ({ calls: 0, input_tokens: 0, cached_input_tokens: 0, output_tokens: 0, cost_usd: null });
function addUsage(a: LabelUsage, b: LabelUsage) {
  a.calls += b.calls; a.input_tokens += b.input_tokens; a.cached_input_tokens += b.cached_input_tokens; a.output_tokens += b.output_tokens;
  if (b.cost_usd !== null) a.cost_usd = round((a.cost_usd ?? 0) + b.cost_usd, 6);
}
const serializeImage = ({ id, file, width, height, status, boxes, source, error, reviewed, provenance }: Img): LabelImage => ({
  id, file, width, height, status, boxes, source, error, reviewed: reviewed && status === 'labeled',
  ...(provenance !== undefined ? { provenance: provenance ? structuredClone(provenance) : null } : {}),
});

function serializeJob(j: Job): LabelJob {
  const counts = { images: j.images.length, pending: 0, labeled: 0, failed: 0, boxes: 0 };
  for (const im of j.images) {
    const s = im.status === 'labeling' ? (im.before?.status ?? 'pending') : im.status;
    if (s === 'labeled') { counts.labeled++; counts.boxes += im.boxes.length; }
    else if (s === 'failed') counts.failed++;
    else counts.pending++;
  }
  const r = j.run;
  return {
    id: j.id, name: j.name, classes: [...j.classes], instructions: j.instructions, created: iso(j.createdAt),
    status: !r || r.outcome ? 'idle' : r.stopAt !== null ? 'stopping' : 'running', counts,
    run: r ? {
      agent: r.agent, model: r.model, effort: r.effort, ...(r.fast ? { fast: true } : {}),
      started: iso(r.startedAt), finished: r.finishedAt === null ? null : iso(r.finishedAt),
      total: r.ids.length - r.left.size, done: r.done, failed: r.failed, outcome: r.outcome,
      error: r.error, ...(r.hint ? { hint: r.hint } : {}), usage: { ...r.usage },
    } : null,
    usage: { ...j.usage }, dataset_id: j.datasetId,
    ...(j.lastExport ? { last_export: structuredClone(j.lastExport) } : {}),
  };
}

function draftBoxes(j: Job, im: Img, r: Run): Box[] {
  const seed = hash(`${j.id}:${im.id}:${j.runs}`);
  const quality = Math.min(0.97, (r.model && Object.hasOwn(QUALITY, r.model) ? QUALITY[r.model]! : 0.85) + (r.effort === 'high' ? 0.04 : r.effort === 'medium' ? 0.02 : 0) + (r.note ? 0.03 : 0));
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
  const [n, u] = [r.ids.length - r.left.size, r.usage];
  return `${r.done} of ${n} ${plural(n, 'image')} labeled, ${r.failed} failed · ${u.calls} ${plural(u.calls, 'call')}, ${u.input_tokens} tokens in, ${u.output_tokens} out`;
};

export class MockLabeling {
  #jobs: Job[] = [];
  #hub = new EventHub<LabelEventHandlers>();
  #urls = new UrlCache();
  #next = 1;

  constructor(readonly t0: number, seeded: boolean, readonly codex = false) { if (seeded) this.#seed(); }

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
    const job: Job = { id, name, classes, instructions, createdAt, images: [], run: null, usage: zeroUsage(), datasetId: null, lastExport: null, logs: [], nextImage: 1, runs: 0 };
    this.#jobs.unshift(job);
    return job;
  }
  #img = (job: Job, file: string, width: number, height: number, from: ImgSource): Img => ({
    id: String(job.nextImage++), file, width, height, status: 'pending', boxes: [], source: null, error: null, reviewed: false,
    from, before: null, failures: 0, contentKey: 'blob' in from ? from.key : `spec:${from.spec.id}:${from.index}`,
    dhash: null, lumaGrid: null,
  });
  #job(id: string, now?: number): Job {
    const j = mustFind(this.#jobs, (x) => x.id === id, 'label_job_not_found', `No labeling job with id ${id}.`, 'List them with GET /api/label/jobs.');
    if (now !== undefined) this.advance(j, now);
    return j;
  }
  #image = (job: Job, imageId: string): Img => mustFind(job.images, (i) => i.id === imageId, 'label_image_not_found', `Job ${job.name} has no image ${imageId}.`);
  #active = (j: Job) => !!j.run && !j.run.outcome;
  #busy = (j: Job) => conflict('label_job_active', `An agent is labeling images of ${j.name}.`, 'Wait for the run to finish, or stop it first.');

  jobs(now: number): LabelJob[] { for (const j of this.#jobs) this.advance(j, now); return [...this.#jobs].sort((a, b) => b.createdAt - a.createdAt).map(serializeJob); }
  job = (id: string, now: number): LabelJob => serializeJob(this.#job(id, now));
  logs = (id: string, limit: number, now: number): { lines: LogLine[] } => ({ lines: sliceLogs(this.#job(id, now).logs, limit) });

  images(id: string, q: LabelImagesQuery, now: number): LabelImagePage {
    const j = this.#job(id, now);
    if (q.status && !['pending', 'labeling', 'labeled', 'failed'].includes(q.status))
      throw new ApiError(400, 'invalid_query', `unknown status \`${q.status}\`: pending, labeling, labeled or failed`);
    const all = j.images.filter((i) =>
      (!q.status || i.status === q.status)
      && (q.reviewed === undefined || Boolean(i.reviewed && i.status === 'labeled') === q.reviewed)
      && (!q.ids || q.ids.includes(i.id)),
    );
    return { total: all.length, images: pageSlice(all, q.offset, q.limit, 1000).map(serializeImage) };
  }

  imageUrl(jobId: string, imageId: string, thumb?: number): Promise<string> {
    const from = this.#image(this.#job(jobId), imageId).from;
    const key = 'blob' in from ? from.key : `${from.spec.id}/${from.index}/${thumb ?? 0}`;
    return this.#urls.get(key, () => ('blob' in from ? Promise.resolve(from.blob) : renderImage(from.spec, image(from.spec, from.index), from.index, thumb)));
  }

  labeled(id: string, now: number) {
    const j = this.#job(id, now);
    return { name: j.name, classes: [...j.classes], images: j.images.filter((i) => i.status === 'labeled').map((i) => ({ file: i.file, width: i.width, height: i.height, boxes: i.boxes.map((b) => ({ ...b })), from: i.from })) };
  }

  #checkJobFields(b: UpdateLabelJob) {
    if (b.name !== undefined && (!b.name.trim() || b.name.trim().length > JOB_NAME_MAX)) throw badBody(`field \`name\`: must not be blank, at most ${JOB_NAME_MAX} characters`);
    const ce = b.classes ? classesError(b.classes) : null;
    if (ce) throw badBody(`field \`classes\`: ${ce}`);
    if (b.instructions !== undefined && b.instructions.length > INSTRUCTIONS_MAX) throw badBody(`field \`instructions\`: at most ${INSTRUCTIONS_MAX} characters`);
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
    const prev = body.expect;
    if (prev && ((prev.name !== undefined && prev.name !== j.name)
      || (prev.classes && (prev.classes.length !== j.classes.length || prev.classes.some((c, i) => c !== j.classes[i])))
      || (prev.instructions !== undefined && prev.instructions !== j.instructions))) {
      throw conflict('label_job_changed', 'This field changed on the server. Reopen the job to review the latest value.');
    }
    this.#checkJobFields(body);
    if (body.classes) {
      const ce = classChangeError(j.classes, body.classes, j.images.some((i) => i.boxes.length > 0));
      if (ce) throw badBody(`field \`classes\`: ${ce}`);
      j.classes = body.classes.map((c) => c.trim());
    }
    if (body.name !== undefined) j.name = body.name.trim();
    if (body.instructions !== undefined) j.instructions = body.instructions.trim();
    return this.#emitJob(j);
  }

  delete(id: string, now: number) {
    const j = this.#job(id, now);
    if (this.#active(j)) throw this.#busy(j);
    this.#jobs = this.#jobs.filter((x) => x !== j);
  }

  #folder(raw: string): MockDatasetSpec {
    const path = folderPath(raw);
    if (folderPathError(path)) throw badBody(`path must be a full path: ${path} is relative`);
    return mustFind(specs, (d) => normPath(d.path) === normPath(path), 'path_not_found', `No folder at ${path}.`, 'The demo server cannot read your disk: try one of its own folders, such as D:/data/shapes.');
  }

  #pushImage(job: Job, file: string, width: number, height: number, from: ImgSource, added: Img[], skipped: SkippedImage[], skipFile = file): Img | null {
    if (job.images.length >= MAX_IMAGES) { skipped.push({ file: skipFile, reason: FULL }); return null; }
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
    return im;
  }

  #clipBoxes(j: Job, width: number, height: number, boxes: readonly Box[]): Box[] {
    if (boxes.length > 1000) throw badBody('field `boxes`: at most 1000');
    return boxes.map((b) => {
      if (!Number.isInteger(b.class) || b.class < 0 || b.class >= j.classes.length) throw badBody(`field \`boxes\`: class ${b.class} is not one of the job's ${j.classes.length} classes`);
      if (![b.x1, b.y1, b.x2, b.y2].every(Number.isFinite)) throw badBody('field `boxes`: a coordinate is not a number');
      const c = { class: b.class, x1: clamp(Math.min(b.x1, b.x2), 0, width), y1: clamp(Math.min(b.y1, b.y2), 0, height), x2: clamp(Math.max(b.x1, b.x2), 0, width), y2: clamp(Math.max(b.y1, b.y2), 0, height) };
      if (c.x2 - c.x1 < 1 || c.y2 - c.y1 < 1) throw badBody('field `boxes`: a box has less than a pixel left inside the image');
      return c;
    });
  }

  #import(job: Job, spec: MockDatasetSpec): LabelImagesAdded {
    const [added, skipped]: [Img[], SkippedImage[]] = [[], []];
    for (let index = 0; index < total(spec); index++) {
      const d = image(spec, index);
      if (job.images.some((i) => 'spec' in i.from && i.from.spec.id === spec.id && i.from.index === index)) skipped.push({ file: d.file, reason: 'the job already has this file' });
      else this.#pushImage(job, d.file.split('/').pop() ?? d.file, d.width, d.height, { spec, index }, added, skipped, d.file);
    }
    return this.#added(job, added, skipped);
  }

  importPath = (id: string, path: string, now: number): LabelImagesAdded => this.#import(this.#job(id, now), this.#folder(path));

  async upload(id: string, files: File[], now: number, meta?: readonly UploadImageMeta[]): Promise<LabelImagesAdded> {
    this.#job(id);
    const matchedMeta = matchChunkMeta(files, meta, badBody);
    const provUploadKey = (contentKey: string, p: LabelImageProvenance) =>
      JSON.stringify([contentKey, p.clip?.trim() ?? '', p.split_hint ?? null, p.timestamp_ms ?? null]);

    // Phase 1 (async): decode bytes, dimensions, and perceptual hashes without touching live job state.
    interface DecodedUpload {
      file: File;
      size: { width: number; height: number };
      key: string;
      dhash: bigint | null;
      lumaGrid: Uint8Array | null;
      provenance: LabelImageProvenance | null;
      rawBoxes: readonly Box[] | null;
    }
    const decodedItems: (DecodedUpload | { skipped: SkippedImage })[] = [];

    for (let i = 0; i < files.length; i++) {
      const f = files[i]!;
      const itemMeta = matchedMeta[i];
      let size: { width: number; height: number };
      try { size = await imageSize(f); } catch { decodedItems.push({ skipped: { file: f.name, reason: 'not a readable image' } }); continue; }
      const raw = new Uint8Array(await f.arrayBuffer());
      const key = `upload:${hashBytes(raw)}`;
      let dhash: bigint | null = null;
      let lumaGrid: Uint8Array | null = null;
      const bmp = decodeBmp24(raw);
      if (bmp) {
        dhash = dhashRgb(bmp.rgb, bmp.width, bmp.height);
        lumaGrid = lumaGrid64x36Rgb(bmp.rgb, bmp.width, bmp.height);
      } else {
        const decoded = await tryDecodeRgba(f);
        if (decoded) {
          dhash = dhashRgba(decoded.rgba, decoded.width, decoded.height);
          lumaGrid = lumaGrid64x36Rgba(decoded.rgba, decoded.width, decoded.height);
        }
      }
      const incomingProv = itemMeta?.provenance ? structuredClone(itemMeta.provenance) : null;
      if (incomingProv) {
        // Server-computed dHash is authoritative whenever pixels decoded; never trust a spoofed client hash.
        if (dhash !== null) incomingProv.dhash = formatDhash(dhash);
        else if (incomingProv.dhash) dhash = parseDhash(incomingProv.dhash);
      }
      const rawBoxes = itemMeta?.boxes !== undefined && itemMeta?.boxes !== null ? itemMeta.boxes : null;
      decodedItems.push({ file: f, size, key, dhash, lumaGrid, provenance: incomingProv, rawBoxes });
    }

    // Phase 2 (synchronous commit): re-read the live job, validate every box against live `j.classes`,
    // deduplicate against live `j.images` + earlier items in this chunk, and commit atomically.
    const j = this.#job(id);
    const validatedBoxes: (Box[] | null)[] = decodedItems.map((entry) =>
      'skipped' in entry || entry.rawBoxes === null ? null : this.#clipBoxes(j, entry.size.width, entry.size.height, entry.rawBoxes),
    );
    const existingKeys = new Map<string, string>();
    const existingProvKeys = new Map<string, string>();
    for (const im of j.images) {
      if (!('blob' in im.from)) continue;
      existingKeys.set(im.from.key, im.file);
      if (im.provenance) existingProvKeys.set(provUploadKey(im.from.key, im.provenance), im.file);
    }

    const added: Img[] = [];
    const skipped: SkippedImage[] = [];
    for (let i = 0; i < decodedItems.length; i++) {
      const entry = decodedItems[i]!;
      if ('skipped' in entry) { skipped.push(entry.skipped); continue; }
      const incomingProvKey = entry.provenance ? provUploadKey(entry.key, entry.provenance) : null;
      const dupFile = incomingProvKey ? existingProvKeys.get(incomingProvKey) : existingKeys.get(entry.key);
      if (dupFile !== undefined) {
        skipped.push({ file: entry.file.name, reason: `the job already has this image (${dupFile})` });
        continue;
      }
      const im = this.#pushImage(j, entry.file.name, entry.size.width, entry.size.height, { blob: entry.file, key: entry.key }, added, skipped);
      if (!im) continue;
      existingKeys.set(entry.key, im.file);
      if (incomingProvKey) existingProvKeys.set(incomingProvKey, im.file);
      im.dhash = entry.dhash;
      im.lumaGrid = entry.lumaGrid;
      const clipped = validatedBoxes[i]!;
      if (entry.provenance) {
        if (clipped !== null) entry.provenance.proposed_boxes = clipped.length;
        im.provenance = entry.provenance;
      }
      if (clipped !== null) Object.assign(im, { boxes: clipped, status: 'labeled', source: 'model', error: null, reviewed: false });
    }
    this.advance(j, now);
    return this.#added(j, added, skipped);
  }

  #added(job: Job, added: Img[], skipped: SkippedImage[]): LabelImagesAdded {
    if (added.length > 100) this.#hub.emit(job.id, (h) => h.reload?.({}));
    else for (const im of added) this.#emitImage(job, im);
    return { added: added.map(serializeImage), skipped, job: this.#emitJob(job) };
  }

  #notLabeling(im: Img) {
    if (im.status === 'labeling') throw conflict('label_job_active', `${im.file} is with the agent right now.`, 'Change it once that call is done, or stop the run.');
  }
  #claim(j: Job, im: Img) {
    this.#notLabeling(im);
    const r = j.run;
    if (r && !r.outcome && r.ids.slice(r.applied * r.batch).includes(im.id)) r.left.add(im.id);
  }

  #expect(im: Img, expect: string | undefined) {
    const rev = boxRevision(im.boxes);
    if (expect !== undefined && expect !== rev) throw conflict('label_boxes_changed', `image '${im.id}' has other boxes than revision ${expect} (now ${rev})`);
  }

  updateImage(id: string, imageId: string, boxes: Box[], now: number, expect?: string): LabelImage {
    const j = this.#job(id, now);
    const im = this.#image(j, imageId);
    this.#expect(im, expect);
    const clipped = this.#clipBoxes(j, im.width, im.height, boxes);
    this.#claim(j, im);
    Object.assign(im, { boxes: clipped, status: 'labeled', source: 'manual', error: null, reviewed: true });
    const out = this.#emitImage(j, im);
    this.#emitJob(j);
    return out;
  }

  reviewImage(id: string, imageId: string, reviewed: boolean, now: number, expect?: string): LabelImage {
    const j = this.#job(id, now);
    const im = this.#image(j, imageId);
    this.#expect(im, expect);
    this.#notLabeling(im);
    if (im.status !== 'labeled') throw badBody(`image '${imageId}' has no labels to mark reviewed: save its boxes instead`);
    this.#claim(j, im);
    im.reviewed = reviewed;
    return this.#emitImage(j, im);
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
    const resolved = resolveAvailableAgent(mockAgents(this.codex), body.agent, body.model, body.effort, (model) => {
      if (body.fast) {
        const offers = mockAgents(true).find((a) => a.id === body.agent);
        const why = !offers?.fast ? `${AGENT_NAME[body.agent]} has no faster service tier` : model && !offers.models.find((m) => m.id === model)?.fast ? `Codex's model catalog lists no faster service tier for ${model}` : null;
        if (why) throw badBody(`${why}: send "fast": false`);
      }
    }, () => {
      if ([...(body.note ?? '')].length > NOTE_MAX) throw badBody(`note must be at most ${NOTE_MAX} characters`);
      if (!inRange(body.batch, 16)) throw badBody('batch must be in 1..=16');
      if (!inRange(body.parallel, 8)) throw badBody('parallel must be in 1..=8');
    });
    if (this.#active(j)) throw conflict('label_job_active', `An agent is already labeling ${j.name}.`, 'Wait for the run to finish, or stop it first.');
    const unknown = body.image_ids?.find((x) => !j.images.some((i) => i.id === x));
    if (unknown) throw badBody(`image_ids: the job has no image '${unknown}'`);
    this.#run(j, { ...body, model: resolved.model, effort: resolved.effort, image_ids: body.image_ids ? [...new Set(body.image_ids)] : body.image_ids }, now);
    if (!j.run?.ids.length) { j.run = null; throw badBody('nothing to label: every image of the job is labeled', 'Start with `scope: all` to label them again.'); }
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
    if (!r || r.outcome) throw conflict('label_job_not_active', `No agent is labeling ${j.name}.`);
    if (r.stopAt === null) { r.stopAt = now + 1000; this.#log(j, now, 'info', 'stop requested'); }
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
        this.#emitImage(j, im);
      }
  }
  #giveBack(im: Img) { if (im.status === 'labeling') Object.assign(im, { status: im.before?.status ?? 'pending', error: im.before?.error ?? null, before: null }); }

  advance(j: Job, now: number) {
    const r = j.run;
    if (!r || r.outcome) return;
    if (r.stopAt !== null) {
      if (now < r.stopAt) return;
      for (const im of j.images) if (im.status === 'labeling') { this.#giveBack(im); this.#emitImage(j, im); }
      return this.#end(j, 'stopped', r.stopAt);
    }
    const calls = Math.ceil(r.ids.length / r.batch);
    const due = Math.min(calls, Math.floor((now - r.startedAt) / BATCH_MS));
    if (r.applied >= due) return;
    while (r.applied < due) { this.#answer(j, r.applied, r.startedAt + (r.applied + 1) * BATCH_MS); r.applied++; }
    this.#send(j);
    if (r.applied >= calls) this.#end(j, 'completed', r.startedAt + calls * BATCH_MS);
    else this.#emitJob(j);
  }

  #answer(j: Job, k: number, at: number) {
    const r = j.run!;
    const ids = this.#batch(r, k).filter((id) => !r.left.has(id));
    if (!ids.length) return;
    let [boxes, labeled, leftOut] = [0, 0, false];
    for (const id of ids) {
      const im = j.images.find((i) => i.id === id);
      if (!im) continue;
      im.before = null;
      if (im.failures === 0 && hash(`${j.id}:${im.id}`) % 13 === 0) {
        Object.assign(im, { status: 'failed', error: LEFT_OUT, reviewed: false });
        im.failures++; r.failed++; leftOut = true;
      } else {
        Object.assign(im, { status: 'labeled', boxes: draftBoxes(j, im, r), source: 'agent', error: null, reviewed: false });
        boxes += im.boxes.length; labeled++; r.done++;
      }
      this.#emitImage(j, im);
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

  previewDataset(id: string, body: LabelDatasetRequest, now: number): LabelSplitSummary {
    const j = this.#job(id, now);
    return planMockLabelSplit(j.images, body).summary;
  }

  dataset(id: string, body: LabelDatasetRequest, taken: readonly string[], now: number): MockDatasetSpec {
    const j = this.#job(id, now);
    if (this.#active(j)) throw this.#busy(j);
    const planned = planMockLabelSplit(j.images, body);
    const { summary } = planned;
    if (planned.discardedReservedTest.length > 0) {
      const sample = planned.discardedReservedTest.slice(0, 3).join(', ');
      const extra = planned.discardedReservedTest.length > 3 ? ` (+${planned.discardedReservedTest.length - 3} more)` : '';
      throw new ApiError(
        400,
        'invalid_dataset',
        `labeling job '${id}' has ${planned.discardedReservedTest.length} reserved untouched test frame(s) (${sample}${extra}); random split would discard the test holdout`,
        'use split_strategy "temporal_blocks" to protect the untouched test holdout, or explicitly confirm retiring the holdout (refuse_discarding_test_holdout: false)',
      );
    }
    if (planned.unreviewedReservedTest.length > 0) {
      const sample = planned.unreviewedReservedTest.slice(0, 3).join(', ');
      const extra = planned.unreviewedReservedTest.length > 3 ? ` (+${planned.unreviewedReservedTest.length - 3} more)` : '';
      throw new ApiError(
        400,
        'invalid_dataset',
        `labeling job '${id}' still has ${planned.unreviewedReservedTest.length} unreviewed reserved untouched test frame(s) (${sample}${extra})`,
        'review or remove reserved test frames before exporting with reviewed_only so cross-split deduplication and guard gaps protect the test holdout',
      );
    }
    if (planned.unmatchedTestClips.length > 0) {
      throw new ApiError(400, 'invalid_dataset', `Requested untouched test clip(s) matched no eligible images: ${planned.unmatchedTestClips.join(', ')}.`, 'Fix test_clips or review images from those clips before exporting.');
    }
    if (planned.unmatchedValClips.length > 0) {
      throw new ApiError(400, 'invalid_dataset', `Requested validation clip(s) matched no eligible images: ${planned.unmatchedValClips.join(', ')}.`, 'Fix val_clips or review images from those clips before exporting.');
    }
    const kept = [...planned.train, ...planned.val, ...planned.test];
    if (summary.train_images === 0) {
      if (summary.reviewed_only && summary.excluded_unreviewed > 0) {
        throw new ApiError(400, 'invalid_dataset', `No reviewed images of ${j.name} are ready to export (${summary.excluded_unreviewed} unreviewed).`, 'Review labeled images before exporting with reviewed_only.');
      }
      throw new ApiError(400, 'invalid_dataset', `No image of ${j.name} is eligible for training yet.`, 'Label and review some images first.');
    }
    const base = (body.name?.trim() || j.name).toLowerCase().replace(/[^a-z0-9-]+/g, '-').replace(/^-+|-+$/g, '') || 'labeled';
    let name = base;
    for (let k = 2; taken.includes(name); k++) name = `${base}-${k}`;
    const first = kept.find((i) => 'spec' in i.from)?.from;
    const look = first && 'spec' in first ? first.spec : specs[1]!;
    const counts = j.classes.map((_, c) => kept.reduce((a, i) => a + i.boxes.filter((b) => b.class === c).length, 0));
    const dsId = shortId('ds', name + now);
    j.datasetId = dsId;
    j.lastExport = summary;
    this.#log(j, now, 'info', `dataset '${name}' made: ${summary.train_images} train, ${summary.val_images} val and ${summary.test_images} test images`);
    return {
      ...look, id: dsId, name, path: `D:/folo/datasets/${name}`, format: 'yolo', classes: [...j.classes],
      classWeights: counts.map((c) => Math.max(1, c)), classShape: j.classes.map((_, c) => look.classShape[c] ?? 'square'),
      splits: { train: summary.train_images, val: summary.val_images, test: summary.test_images },
      meanBoxes: Math.max(0, counts.reduce((a, b) => a + b, 0) / Math.max(1, kept.length)),
      emptyRate: kept.filter((i) => !i.boxes.length).length / Math.max(1, kept.length),
      brokenLabels: 0, createdAgoS: (this.t0 - now) / 1000, seed: hash(j.id),
    };
  }

  announce(id: string, now: number) { this.#emitJob(this.#job(id, now)); }
  subscribe(id: string, h: LabelEventHandlers) { return this.#hub.subscribe(id, h); }
  tick(id: string, now: number) { const j = this.#jobs.find((x) => x.id === id); if (j) this.advance(j, now); }
  #emitJob(j: Job): LabelJob { const out = serializeJob(j); this.#hub.emit(j.id, (h) => h.job?.(out)); return out; }
  #emitImage(j: Job, im: Img): LabelImage { const out = serializeImage(im); this.#hub.emit(j.id, (h) => h.image?.(out)); return out; }
  #log(j: Job, at: number, level: LogLine['level'], message: string) {
    const line: LogLine = { t: iso(at), level, message };
    j.logs.push(line);
    if (j.logs.length > 5000) j.logs.splice(0, j.logs.length - 5000);
    this.#hub.emit(j.id, (h) => h.log?.(line));
  }
}
