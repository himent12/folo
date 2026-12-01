// Pure helpers for Playground live ByteTrack tracking: option mapping, trails, bounded history, and JSON/CSV export builders.
import type { ViewBox } from '$lib/detect/DetectionView';
import type { FoloTrackedBox, FoloTrackOptions } from '$lib/inference/browser';
import type { CsvCell } from '$lib/tableExport';
import { score } from './predict';

export interface TrackTrailPoint { x: number; y: number }
export interface TrackTrail { track_id: number; class: number; points: TrackTrailPoint[] }
export interface TrackObservation { frame: number; timestamp_ms: number; track_id: number; class_id: number; class_name: string; confidence: number; x1: number; y1: number; x2: number; y2: number }
export interface TrackClassCount { class_id: number; class_name: string; unique_tracks: number; observations: number }
export interface TrackSessionSummary { active_tracks: number; unique_tracks: number; frames_recorded: number; observations_recorded: number; observations_dropped: number; truncated: boolean; by_class: TrackClassCount[] }
export interface TrackExportPayload { source: string; mode: 'video' | 'webcam'; model_id: string | null; model_name: string | null; summary: TrackSessionSummary; observations: TrackObservation[] }

export const MAX_TRAIL_POINTS = 20, MAX_TRACK_OBSERVATIONS = 10_000, MAX_TRACK_SUMMARIES = 5_000;
const TRAIL_STALE_FRAMES = 3;
export const TRACK_CSV_HEADERS = ['frame', 'timestamp_ms', 'track_id', 'class_id', 'class_name', 'confidence', 'x1', 'y1', 'x2', 'y2'] as const;
export const EMPTY_TRACK_SUMMARY: TrackSessionSummary = { active_tracks: 0, unique_tracks: 0, frames_recorded: 0, observations_recorded: 0, observations_dropped: 0, truncated: false, by_class: [] };

export function trackerOptionsForConf(conf: number): FoloTrackOptions {
  const high = Math.max(0, Math.min(1, Number.isFinite(conf) ? conf : 0.25));
  return { highThresh: high, lowThresh: Math.min(0.1, high), newTrackThresh: high, minHits: 1, classAware: true };
}

export function formatBoxChipText(box: Pick<ViewBox, 'class' | 'score' | 'track_id'>, classes: readonly string[], showScore: boolean): string {
  const clsName = classes[box.class] ?? `class ${box.class}`;
  const head = box.track_id !== undefined ? `#${box.track_id} ${clsName}` : clsName;
  return showScore && box.score !== undefined ? `${head} ${score(box.score)}` : head;
}

export class TrackTrailHistory {
  #entries = new Map<number, { class: number; points: TrackTrailPoint[]; missed: number }>();
  constructor(readonly maxPoints = MAX_TRAIL_POINTS, readonly staleAfter = TRAIL_STALE_FRAMES) {}

  update(boxes: readonly Pick<FoloTrackedBox, 'track_id' | 'class' | 'x1' | 'y1' | 'x2' | 'y2'>[]): TrackTrail[] {
    const seen = new Set<number>();
    for (const b of boxes) {
      seen.add(b.track_id);
      const pt = { x: (b.x1 + b.x2) / 2, y: (b.y1 + b.y2) / 2 };
      const prev = this.#entries.get(b.track_id);
      if (prev) {
        prev.class = b.class; prev.missed = 0; prev.points.push(pt);
        if (prev.points.length > this.maxPoints) prev.points.shift();
      } else this.#entries.set(b.track_id, { class: b.class, points: [pt], missed: 0 });
    }
    for (const [id, entry] of this.#entries) if (!seen.has(id) && ++entry.missed > this.staleAfter) this.#entries.delete(id);
    const out: TrackTrail[] = [];
    for (const [track_id, entry] of this.#entries) if (entry.points.length >= 2) out.push({ track_id, class: entry.class, points: [...entry.points] });
    return out;
  }

  clear(): void { this.#entries.clear(); }
}

const fix = (v: number, digits: number) => (Number.isFinite(v) ? Number(v.toFixed(digits)) : 0);

export class TrackHistoryRecorder {
  #observations: TrackObservation[] = [];
  #seenTracks = new Map<number, { class_id: number; class_name: string; observations: number }>();
  #framesRecorded = 0;
  #activeTracks = 0;
  #droppedObservations = 0;
  #trackSummaryCapped = false;
  constructor(readonly maxObservations = MAX_TRACK_OBSERVATIONS, readonly maxTrackSummaries = MAX_TRACK_SUMMARIES) {}

  record(
    frame: number,
    timestampMs: number,
    boxes: readonly Pick<FoloTrackedBox, 'track_id' | 'class' | 'name' | 'score' | 'x1' | 'y1' | 'x2' | 'y2'>[],
    classes: readonly string[],
  ): TrackSessionSummary {
    const safeFrame = Number.isFinite(frame) ? Math.max(0, Math.round(frame)) : this.#framesRecorded + 1;
    const safeTs = Number.isFinite(timestampMs) ? Math.max(0, Math.round(timestampMs)) : 0;
    this.#framesRecorded++;
    this.#activeTracks = boxes.length;
    for (const b of boxes) {
      const className = classes[b.class] ?? b.name ?? `class ${b.class}`;
      this.#observations.push({
        frame: safeFrame, timestamp_ms: safeTs, track_id: b.track_id, class_id: b.class, class_name: className,
        confidence: fix(b.score, 4), x1: fix(b.x1, 2), y1: fix(b.y1, 2), x2: fix(b.x2, 2), y2: fix(b.y2, 2),
      });
      const prev = this.#seenTracks.get(b.track_id);
      if (prev) { prev.class_id = b.class; prev.class_name = className; prev.observations++; }
      else if (this.#seenTracks.size < this.maxTrackSummaries) this.#seenTracks.set(b.track_id, { class_id: b.class, class_name: className, observations: 1 });
      else this.#trackSummaryCapped = true;
    }
    if (this.#observations.length > this.maxObservations) {
      const excess = this.#observations.length - this.maxObservations;
      this.#observations.splice(0, excess);
      this.#droppedObservations += excess;
    }
    return this.summary();
  }

  observations(): TrackObservation[] { return this.#observations.slice(); }

  summary(): TrackSessionSummary {
    const byClass = new Map<number, TrackClassCount>();
    for (const e of this.#seenTracks.values()) {
      const cur = byClass.get(e.class_id);
      if (cur) { cur.unique_tracks++; cur.observations += e.observations; }
      else byClass.set(e.class_id, { class_id: e.class_id, class_name: e.class_name, unique_tracks: 1, observations: e.observations });
    }
    return {
      active_tracks: this.#activeTracks, unique_tracks: this.#seenTracks.size, frames_recorded: this.#framesRecorded,
      observations_recorded: this.#observations.length, observations_dropped: this.#droppedObservations,
      truncated: this.#droppedObservations > 0 || this.#trackSummaryCapped,
      by_class: [...byClass.values()].sort((a, b) => b.unique_tracks - a.unique_tracks || b.observations - a.observations || a.class_id - b.class_id),
    };
  }

  clear(): void {
    this.#observations = [];
    this.#seenTracks.clear();
    this.#framesRecorded = this.#activeTracks = this.#droppedObservations = 0;
    this.#trackSummaryCapped = false;
  }
}

export const buildTrackExportJson = (opts: {
  sourceName: string; mode: 'video' | 'webcam'; modelId: string | null; modelName: string | null;
  summary: TrackSessionSummary; observations: readonly TrackObservation[];
}): TrackExportPayload => ({ source: opts.sourceName || opts.mode, mode: opts.mode, model_id: opts.modelId, model_name: opts.modelName, summary: opts.summary, observations: [...opts.observations] });

export const buildTrackExportCsvRows = (observations: readonly TrackObservation[]): CsvCell[][] =>
  observations.map((o) => [o.frame, o.timestamp_ms, o.track_id, o.class_id, o.class_name, o.confidence, o.x1, o.y1, o.x2, o.y2]);
