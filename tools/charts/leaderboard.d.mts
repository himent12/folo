/** Render the JSON produced by Studio's leaderboard export or folo bench show. */
export function leaderboard(
  input: unknown,
  options: { mode: 'light' | 'dark'; narrow?: boolean },
): { svg: string; scope: string; shown: number; eligible: number; total: number };
