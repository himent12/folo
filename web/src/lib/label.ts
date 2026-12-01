// Agent labeling validation and box revision rules (docs/API.md), shared by forms and the mock API.
import type { Box, LabelAgentId } from './api/types';

export const LABEL_FEATURE = 'agent_labeling';
export const AGENT_NAME: Record<LabelAgentId, string> = { claude: 'Claude Code', codex: 'Codex', antigravity: 'Antigravity' };
export const JOB_NAME_MAX = 100;
export const CLASSES_MAX = 80;
export const CLASS_NAME_MAX = 64;
export const INSTRUCTIONS_MAX = 4000;
export const NOTE_MAX = 2000;

/** Strips surrounding whitespace and one matching pair of quotes from a pasted folder path. */
export function folderPath(raw: string): string {
  const p = raw.trim();
  const q = p[0];
  return p.length >= 2 && (q === '"' || q === "'") && p.at(-1) === q ? p.slice(1, -1).trim() : p;
}

/** Returns an error if `path` is relative, or null when empty or absolute. */
export function folderPathError(path: string): string | null {
  return !path || /^([A-Za-z]:[\\/]|[\\/])/.test(path)
    ? null
    : 'Give the full path, such as D:/photos: a relative one would be read from wherever folo serve was started.';
}

/** Validates a single class name (1–64 chars, no comma, colon, or line break). */
export function classNameError(name: string): string | null {
  const n = name.trim();
  if (!n) return 'A class needs a name.';
  if (n.length > CLASS_NAME_MAX) return `"${n.slice(0, 24)}…" is longer than ${CLASS_NAME_MAX} characters.`;
  if (/[,:\r\n]/.test(n)) return `"${n}" has a comma, a colon or a line break.`;
  return null;
}

/** Validates 1–80 case-insensitively distinct class names. */
export function classesError(classes: readonly string[]): string | null {
  if (!classes.length) return 'Add at least one class.';
  if (classes.length > CLASSES_MAX) return `At most ${CLASSES_MAX} classes.`;
  const seen = new Set<string>();
  for (const c of classes) {
    const err = classNameError(c);
    if (err) return err;
    const key = c.trim().toLowerCase();
    if (seen.has(key)) return `"${c.trim()}" is listed twice.`;
    seen.add(key);
  }
  return null;
}

/** Prevents removing classes once boxes exist (boxes reference classes by index). */
export function classChangeError(prev: readonly string[], next: readonly string[], hasBoxes: boolean): string | null {
  return hasBoxes && next.length < prev.length
    ? 'Labels refer to classes by their place in the list, so classes can be renamed or added, not removed.'
    : null;
}

/** Box revision `"<count>-<fnv1a32>"` matching `folo_api::label_box_revision` for optimistic concurrency (`expect`). */
export function boxRevision(boxes: readonly Box[]): string {
  const bytes = new DataView(new ArrayBuffer(20));
  let h = 0x811c9dc5;
  for (const b of boxes) {
    bytes.setUint32(0, b.class, true);
    bytes.setFloat32(4, b.x1, true);
    bytes.setFloat32(8, b.y1, true);
    bytes.setFloat32(12, b.x2, true);
    bytes.setFloat32(16, b.y2, true);
    for (let i = 0; i < 20; i++) h = Math.imul(h ^ bytes.getUint8(i), 0x01000193) >>> 0;
  }
  return `${boxes.length}-${h.toString(16).padStart(8, '0')}`;
}
