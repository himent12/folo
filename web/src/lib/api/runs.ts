// Invalidates the shell's shared run list (`watched.source`) after run mutations.
import { watched } from '$lib/shell/runList';

/** Invalidates the shared run list snapshot and triggers a fresh background read. */
export const runsChanged = (): void => { void watched.source?.invalidate(); };
