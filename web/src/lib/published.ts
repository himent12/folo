// Published weights (`folo weights pull`) summaries in plain words (keeping `Model.about` provenance for tooltips).
import type { Model } from '$lib/api/types';

export const pretrainedOn = (about: string | null | undefined): string | null =>
  /\bon ([A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*)\b/.exec(about ?? '')?.[1] ?? null;
export function publishedSummary(m: Pick<Model, 'about' | 'classes'>): string {
  const on = pretrainedOn(m.about);
  return `${on ? `Pretrained on ${on}` : 'Pretrained'} (${m.classes.length} ${m.classes.length === 1 ? 'class' : 'classes'}) · good for fine-tuning`;
}
