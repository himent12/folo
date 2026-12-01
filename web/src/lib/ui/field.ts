// Context contract between `Field` and child form controls for `aria-describedby` and `aria-invalid`.
import { getContext, setContext } from 'fw';

export interface FieldContext {
  readonly describedby: string | undefined;
  readonly invalid: boolean;
}

const KEY = Symbol('field');

export const setField = (ctx: FieldContext) => setContext(KEY, ctx);
/** Nearest enclosing Field context (live getters), if any. */
export const getField = (): FieldContext | undefined => getContext<FieldContext | undefined>(KEY);

/** Joins unique non-empty space-separated element ids, or returns `undefined` when empty. */
export function describedBy(...ids: (string | null | undefined | false)[]): string | undefined {
  const out = [...new Set(ids.flatMap((s) => (s ? s.split(/\s+/) : [])).filter(Boolean))];
  return out.length ? out.join(' ') : undefined;
}
