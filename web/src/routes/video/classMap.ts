// Pure class-name validation, comparison alignment, and exact-order checks for Video Active Learning.
import type { ScoredBox } from '$lib/api/types';
import type { SelectedVideoFrame } from '$lib/video/scanner';

export type UploadClassMappingResult =
  | {
    ok: true;
    selectedFrames: SelectedVideoFrame[];
    representativeFrames: SelectedVideoFrame[];
    remappedBoxCount: number;
    remappedPairs: string[];
  }
  | {
    ok: false;
    error: string;
    missingClasses: string[];
  };

function remapList(
  frames: readonly SelectedVideoFrame[],
  sourceModelClasses: readonly string[],
  targetClasses: readonly string[],
  targetIndexByNorm: Map<string, number>,
  sameOrder: boolean,
  missing: Set<string>,
  remappedPairs: Map<string, string>,
): { frames: SelectedVideoFrame[]; remappedBoxes: number } {
  let remappedBoxes = 0;
  const out: SelectedVideoFrame[] = frames.map((frame) => {
    let changed = false;
    const boxes = frame.candidate.boxes.map((box) => {
      const rawName = box.name?.trim() || sourceModelClasses[box.class]?.trim() || '';
      if (rawName) {
        const targetIdx = targetIndexByNorm.get(rawName.toLowerCase());
        if (targetIdx === undefined) {
          missing.add(rawName);
          return box;
        }
        const canonical = targetClasses[targetIdx]!;
        if (targetIdx !== box.class) {
          remappedBoxes++;
          remappedPairs.set(rawName.toLowerCase(), `${canonical} (#${box.class} → #${targetIdx})`);
          changed = true;
          return { ...box, class: targetIdx, name: canonical };
        }
        if (box.name !== canonical) {
          changed = true;
          return { ...box, name: canonical };
        }
        return box;
      }
      if (sameOrder && Number.isInteger(box.class) && box.class >= 0 && box.class < targetClasses.length) {
        const canonical = targetClasses[box.class]!;
        if (box.name !== canonical) {
          changed = true;
          return { ...box, name: canonical };
        }
        return box;
      }
      missing.add(`class #${box.class}`);
      return box;
    });
    if (!changed) return frame;
    return { ...frame, candidate: { ...frame.candidate, boxes } };
  });
  return { frames: out, remappedBoxes };
}

/**
 * Validates and remaps every proposed box from detector class names onto `targetClasses` indices.
 * Refuses upload cleanly (without mutating the original scan result) if any proposed box cannot
 * be mapped unambiguously onto the target job's class list.
 */
export function resolveUploadClassMapping(
  selectedFrames: readonly SelectedVideoFrame[],
  representativeFrames: readonly SelectedVideoFrame[],
  sourceModelClasses: readonly string[],
  targetClasses: readonly string[],
): UploadClassMappingResult {
  const cleanedTarget = targetClasses.map((c) => c.trim()).filter(Boolean);
  if (cleanedTarget.length === 0) {
    return { ok: false, error: 'Target labeling job must define at least one class.', missingClasses: [] };
  }

  const targetIndexByNorm = new Map<string, number>();
  for (let i = 0; i < cleanedTarget.length; i++) {
    const key = cleanedTarget[i]!.toLowerCase();
    if (targetIndexByNorm.has(key)) {
      return {
        ok: false,
        error: `Class "${cleanedTarget[i]}" is listed twice (class names are matched without case).`,
        missingClasses: [],
      };
    }
    targetIndexByNorm.set(key, i);
  }

  const sameOrder =
    sourceModelClasses.length === cleanedTarget.length
    && sourceModelClasses.every((c, i) => c.trim().toLowerCase() === cleanedTarget[i]!.toLowerCase());

  const missing = new Set<string>();
  const remappedPairs = new Map<string, string>();
  const sel = remapList(selectedFrames, sourceModelClasses, cleanedTarget, targetIndexByNorm, sameOrder, missing, remappedPairs);
  const rep = remapList(representativeFrames, sourceModelClasses, cleanedTarget, targetIndexByNorm, sameOrder, missing, remappedPairs);

  if (missing.size > 0) {
    const missingList = [...missing];
    const shown = missingList.slice(0, 4).join(', ') + (missingList.length > 4 ? ` (+${missingList.length - 4} more)` : '');
    const targetPreview = cleanedTarget.slice(0, 6).join(', ') + (cleanedTarget.length > 6 ? ', …' : '');
    return {
      ok: false,
      missingClasses: missingList,
      error: `Cannot map proposed ${missingList.length === 1 ? 'class' : 'classes'} (${shown}) onto target job classes [${targetPreview}]. Add the missing ${missingList.length === 1 ? 'class' : 'classes'} or choose a matching job.`,
    };
  }

  return {
    ok: true,
    selectedFrames: sel.frames,
    representativeFrames: rep.frames,
    remappedBoxCount: sel.remappedBoxes + rep.remappedBoxes,
    remappedPairs: [...remappedPairs.values()],
  };
}

/**
 * Aligns a comparison detector's boxes onto the primary detector's class index space by case-insensitive
 * class name so two checkpoints with different class orderings do not score false class disagreements.
 * Compare-only classes not present in `primaryClasses` receive deterministic negative sentinel indices.
 */
export function alignCompareBoxesToPrimary(
  boxes: readonly ScoredBox[],
  compareClasses: readonly string[],
  primaryClasses: readonly string[],
): ScoredBox[] {
  if (boxes.length === 0) return [];
  const primaryIndexByNorm = new Map<string, number>();
  for (let i = 0; i < primaryClasses.length; i++) {
    const key = primaryClasses[i]!.trim().toLowerCase();
    if (key && !primaryIndexByNorm.has(key)) primaryIndexByNorm.set(key, i);
  }
  const extraKeyIndex = new Map<string, number>();
  return boxes.map((box) => {
    const rawName = box.name?.trim() || compareClasses[box.class]?.trim() || '';
    if (rawName) {
      const norm = rawName.toLowerCase();
      const mapped = primaryIndexByNorm.get(norm);
      if (mapped !== undefined) {
        return { ...box, class: mapped, name: primaryClasses[mapped]! };
      }
      let extra = extraKeyIndex.get(norm);
      if (extra === undefined) {
        extra = -(extraKeyIndex.size + 1);
        extraKeyIndex.set(norm, extra);
      }
      return { ...box, class: extra, name: rawName };
    }
    return { ...box, class: -(10_000 + Math.max(0, box.class)) };
  });
}

/** Counts shared case-insensitive class names between two detector class lists. */
export function countSharedClassNames(a: readonly string[], b: readonly string[]): number {
  const setA = new Set(a.map((c) => c.trim().toLowerCase()).filter(Boolean));
  let shared = 0;
  for (const c of new Set(b.map((x) => x.trim().toLowerCase()).filter(Boolean))) {
    if (setA.has(c)) shared++;
  }
  return shared;
}

/** Returns true iff two class lists match in exact length and exact order (required by `/api/val`). */
export function classesMatchExactOrder(a: readonly string[], b: readonly string[]): boolean {
  return a.length === b.length && a.every((c, i) => c === b[i]);
}

/** Formats a concise class-list preview for compatibility warnings. */
export function formatClassListPreview(classes: readonly string[], max = 6): string {
  const head = classes.slice(0, max).join(', ');
  return classes.length > max ? `[${head}, +${classes.length - max} more]` : `[${head}]`;
}
