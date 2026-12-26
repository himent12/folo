/** Renders prose with backticked spans in mono, keeping short tokens unbroken while wrapping long tokens cleanly. */
import { computed, css, Index } from 'fw';

const LONG_TOKEN = 24;

export const codeParts = (text: string): { text: string; code: boolean }[] =>
  text.split('`').map((t, i) => ({ text: t, code: i % 2 === 1 })).filter((p) => p.text);

/** Splits a long code token after `,` or `=` so flags and comma-separated URLs wrap at natural boundaries. */
export const codeTokenParts = (word: string): string[] =>
  word.length > LONG_TOKEN ? word.split(/(?<=[,=])/).filter(Boolean) : [word];

export default function CodeText(props: { text: string }) {
  const parts = computed(() => codeParts(props.text));
  return (
    <Index each={parts.get()}>
      {(p) => (
        <>
          {p().code ? (
            <code class="mono">
              <Index each={p().text.split(' ')}>
                {(w, j) => (
                  <>
                    {j > 0 ? ' ' : null}
                    <Index each={codeTokenParts(w())}>
                      {(seg, k) => <>{k > 0 ? <wbr /> : null}<span class="w" class:long={seg().length > LONG_TOKEN}>{seg()}</span></>}
                    </Index>
                  </>
                )}
              </Index>
            </code>
          ) : p().text}
        </>
      )}
    </Index>
  );
}

css`
  code { font-family: var(--font-mono); overflow-wrap: anywhere; }
  .w { white-space: nowrap; }
  .w.long { white-space: normal; overflow-wrap: anywhere; }
`;
