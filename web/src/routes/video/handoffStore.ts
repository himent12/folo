// One-shot in-memory handoff stash passing a loaded video File and model ID from Playground to Video Active Learning.
import { hub } from '$lib/api/index';

export interface PendingVideoHandoff {
  file: File;
  modelId: string | null;
}

interface StoredHandoff extends PendingVideoHandoff {
  epoch: number;
  server: string;
}

let pending: StoredHandoff | null = null;

/** Stashes a loaded video File and selected model ID for the next Video Active Learning visit on this connection. */
export function setPendingVideoHandoff(handoff: PendingVideoHandoff | null): void {
  pending = handoff ? { file: handoff.file, modelId: handoff.modelId, epoch: hub.epoch, server: hub.server } : null;
}

/** Consumes and clears the pending handoff if it belongs to the active server connection. */
export function consumePendingVideoHandoff(): PendingVideoHandoff | null {
  const cur = pending;
  pending = null;
  if (!cur) return null;
  if (cur.epoch !== hub.epoch || cur.server !== hub.server) return null;
  return { file: cur.file, modelId: cur.modelId };
}

/** Clears any stashed handoff (primarily for test teardown). */
export function clearPendingVideoHandoff(): void {
  pending = null;
}
