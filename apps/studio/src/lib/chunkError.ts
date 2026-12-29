// Classifies rejected dynamic `import()` errors into retryable fetch/preload drops vs cached evaluation errors.
const FETCH_MSG = /failed to fetch|error loading dynamically imported module|importing a module script failed|load failed|networkerror|chunkloaderror/i;

export function isChunkFetchError(error: unknown): boolean {
  for (let cur: unknown = error, depth = 0; cur instanceof Error && depth < 5; depth++, cur = (cur as { cause?: unknown }).cause) {
    if (cur.name === 'AbortError' || cur.name === 'ChunkLoadError' || /^Unable to preload CSS\b/i.test(cur.message)) return true;
    if (cur.name === 'TypeError' && FETCH_MSG.test(cur.message)) return true;
  }
  return false;
}

export const isChunkEvalError = (error: unknown): boolean => !isChunkFetchError(error);
