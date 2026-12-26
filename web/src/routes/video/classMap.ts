// Pure class-name validation, comparison alignment, and exact-order checks for Video Active Learning.
import type { ScoredBox } from '$lib/api/types';
import type { SelectedVideoFrame } from '$lib/video/scanner';

export type UploadClassMappingResult =
  | { ok: true; selectedFrames: SelectedVideoFrame[]; representativeFrames: SelectedVideoFrame[]; remappedBoxCount: number; remappedPairs: string[] }
  | { ok: false; error: string; missingClasses: string[] };

const boxClassName = (box: ScoredBox, classes: readonly string[]) => box.name?.trim() || classes[box.class]?.trim() || '';

function remapList(
  frames: readonly SelectedVideoFrame[], sourceModelClasses: readonly string[], targetClasses: readonly string[],
  targetIndexByNorm: Map<string, number>, sameOrder: boolean, missing: Set<string>, remappedPairs: Map<string, string>,
): { frames: SelectedVideoFrame[]; remappedBoxes: number } {
  let remappedBoxes = 0;
  const out = frames.map((frame) => {
    let changed = false;
    const boxes = frame.candidate.boxes.map((box) => {
      const rawName = boxClassName(box, sourceModelClasses);
      const targetIdx = rawName
        ? targetIndexByNorm.get(rawName.toLowerCase())
        : (sameOrder && Number.isInteger(box.class) && box.class >= 0 && box.class < targetClasses.length ? box.class : undefined);
      if (targetIdx === undefined) { missing.add(rawName || `class #${box.class}`); return box; }
      const canonical = targetClasses[targetIdx]!;
      if (targetIdx !== box.class) {
        remappedBoxes++;
        remappedPairs.set(rawName.toLowerCase(), `${canonical} (#${box.class} → #${targetIdx})`);
        changed = true;
        return { ...box, class: targetIdx, name: canonical };
      }
      if (box.name !== canonical) { changed = true; return { ...box, name: canonical }; }
      return box;
    });
    return changed ? { ...frame, candidate: { ...frame.candidate, boxes } } : frame;
  });
  return { frames: out, remappedBoxes };
}

/** Validates and remaps proposed boxes by class name onto `targetClasses` without mutating the original scan result. */
export function resolveUploadClassMapping(
  selectedFrames: readonly SelectedVideoFrame[], representativeFrames: readonly SelectedVideoFrame[],
  sourceModelClasses: readonly string[], targetClasses: readonly string[],
): UploadClassMappingResult {
  const cleanedTarget = targetClasses.map((c) => c.trim()).filter(Boolean);
  if (!cleanedTarget.length) return { ok: false, error: 'Target labeling job must define at least one class.', missingClasses: [] };
  const targetIndexByNorm = new Map<string, number>();
  for (let i = 0; i < cleanedTarget.length; i++) {
    const key = cleanedTarget[i]!.toLowerCase();
    if (targetIndexByNorm.has(key)) return { ok: false, error: `Class "${cleanedTarget[i]}" is listed twice (class names are matched without case).`, missingClasses: [] };
    targetIndexByNorm.set(key, i);
  }
  const sameOrder = sourceModelClasses.length === cleanedTarget.length && sourceModelClasses.every((c, i) => c.trim().toLowerCase() === cleanedTarget[i]!.toLowerCase());
  const missing = new Set<string>(), remappedPairs = new Map<string, string>();
  const sel = remapList(selectedFrames, sourceModelClasses, cleanedTarget, targetIndexByNorm, sameOrder, missing, remappedPairs);
  const rep = remapList(representativeFrames, sourceModelClasses, cleanedTarget, targetIndexByNorm, sameOrder, missing, remappedPairs);
  if (missing.size > 0) {
    const missingList = [...missing];
    const shown = missingList.slice(0, 4).join(', ') + (missingList.length > 4 ? ` (+${missingList.length - 4} more)` : '');
    const targetPreview = cleanedTarget.slice(0, 6).join(', ') + (cleanedTarget.length > 6 ? ', …' : '');
    const noun = missingList.length === 1 ? 'class' : 'classes';
    return { ok: false, missingClasses: missingList, error: `Cannot map proposed ${noun} (${shown}) onto target job classes [${targetPreview}]. Add the missing ${noun} or choose a matching job.` };
  }
  return { ok: true, selectedFrames: sel.frames, representativeFrames: rep.frames, remappedBoxCount: sel.remappedBoxes + rep.remappedBoxes, remappedPairs: [...remappedPairs.values()] };
}

/** Aligns comparison boxes onto primary class indices by case-insensitive name (compare-only classes get negative sentinels). */
export function alignCompareBoxesToPrimary(boxes: readonly ScoredBox[], compareClasses: readonly string[], primaryClasses: readonly string[]): ScoredBox[] {
  if (!boxes.length) return [];
  const primaryIndex = new Map<string, number>();
  primaryClasses.forEach((c, i) => { const k = c.trim().toLowerCase(); if (k && !primaryIndex.has(k)) primaryIndex.set(k, i); });
  const extraIndex = new Map<string, number>();
  return boxes.map((box) => {
    const rawName = boxClassName(box, compareClasses);
    if (!rawName) return { ...box, class: -(10_000 + Math.max(0, box.class)) };
    const norm = rawName.toLowerCase(), mapped = primaryIndex.get(norm);
    if (mapped !== undefined) return { ...box, class: mapped, name: primaryClasses[mapped]! };
    let extra = extraIndex.get(norm);
    if (extra === undefined) { extra = -(extraIndex.size + 1); extraIndex.set(norm, extra); }
    return { ...box, class: extra, name: rawName };
  });
}

/** Counts shared case-insensitive class names between two detector class lists. */
export function countSharedClassNames(a: readonly string[], b: readonly string[]): number {
  const setA = new Set(a.map((c) => c.trim().toLowerCase()).filter(Boolean));
  let shared = 0;
  for (const c of new Set(b.map((x) => x.trim().toLowerCase()).filter(Boolean))) if (setA.has(c)) shared++;
  return shared;
}

/** Returns true iff two class lists match in exact length and exact order (required by `/api/val`). */
export const classesMatchExactOrder = (a: readonly string[], b: readonly string[]): boolean =>
  a.length === b.length && a.every((c, i) => c === b[i]);

/** Formats a concise class-list preview for compatibility warnings. */
export const formatClassListPreview = (classes: readonly string[], max = 6): string =>
  classes.length > max ? `[${classes.slice(0, max).join(', ')}, +${classes.length - max} more]` : `[${classes.join(', ')}]`;
