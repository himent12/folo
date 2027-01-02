// Agent labeling validation and box revision rules (docs/API.md), shared by forms and the mock API.
import type { Box, LabelAgentId } from './api/types';

export const LABEL_FEATURE = 'agent_labeling', JOB_NAME_MAX = 100, CLASSES_MAX = 80, CLASS_NAME_MAX = 64, INSTRUCTIONS_MAX = 4000, NOTE_MAX = 2000;
export const AGENT_NAME: Record<LabelAgentId, string> = { claude: 'Claude Code', codex: 'Codex', antigravity: 'Antigravity' };

export function folderPath(raw: string): string {
  const p = raw.trim(), q = p[0];
  return p.length >= 2 && (q === '"' || q === "'") && p.at(-1) === q ? p.slice(1, -1).trim() : p;
}

export const folderPathError = (path: string): string | null =>
  !path || /^([A-Za-z]:[\\/]|[\\/])/.test(path) ? null : 'Give the full path, such as /data/photos or C:/data/photos: a relative one would be read from wherever folo serve was started.';

export function classNameError(name: string): string | null {
  const n = name.trim();
  if (!n) return 'A class needs a name.';
  if (n.length > CLASS_NAME_MAX) return `"${n.slice(0, 24)}…" is longer than ${CLASS_NAME_MAX} characters.`;
  return /[,:\r\n]/.test(n) ? `"${n}" has a comma, a colon or a line break.` : null;
}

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

export function classChangeError(prev: readonly string[], next: readonly string[], hasBoxes: boolean): string | null {
  if (!hasBoxes) return null;
  const positions = new Map(prev.map((name, i) => [name.toLowerCase(), i]));
  const moved = next.some((name, i) => (positions.get(name.trim().toLowerCase()) ?? i) !== i);
  return next.length < prev.length || moved
    ? 'Labels refer to classes by their place in the list, so classes can be renamed or added, not removed or reordered.'
    : null;
}

export function boxRevision(boxes: readonly Box[]): string {
  const dv = new DataView(new ArrayBuffer(20));
  let h = 0x811c9dc5;
  for (const b of boxes) {
    dv.setUint32(0, b.class, true);
    dv.setFloat32(4, b.x1, true); dv.setFloat32(8, b.y1, true); dv.setFloat32(12, b.x2, true); dv.setFloat32(16, b.y2, true);
    for (let i = 0; i < 20; i++) h = Math.imul(h ^ dv.getUint8(i), 0x01000193) >>> 0;
  }
  return `${boxes.length}-${h.toString(16).padStart(8, '0')}`;
}
