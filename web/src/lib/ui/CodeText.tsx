/** Renders prose with backticked spans formatted in mono without mid-word line breaks. */
import { computed, css, Index } from 'fw';

/** Splits `text` into prose and backticked code segments. */
export function codeParts(text: string): { text: string; code: boolean }[] {
  return text.split('`').map((t, i) => ({ text: t, code: i % 2 === 1 })).filter((p) => p.text);
}

export default function CodeText(props: { text: string }) {
  const parts = computed(() => codeParts(props.text));
  return (
    <Index each={parts.get()}>
      {(p) => (
        <>
          {p().code ? (
            <code class="mono">
              <Index each={p().text.split(' ')}>{(w, j) => <>{j > 0 ? ' ' : null}<span class="w">{w()}</span></>}</Index>
            </code>
          ) : (
            p().text
          )}
        </>
      )}
    </Index>
  );
}

css`
  code { font-family: var(--font-mono); }
  .w { white-space: nowrap; }
`;
