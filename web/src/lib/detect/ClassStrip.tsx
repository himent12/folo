/**
 * Stacked bar of class shares in class colours that opens a compact "Class balance" breakdown popover (top 10 classes
 * largest first, rest summed). One tab stop per strip; never placed inside a link or label.
 */
import ChevronDown from '$icons/chevron-down';
import { computed, css, defaults, For, Index } from 'fw';
import { classInk } from '$lib/design/classInk';
import { num } from '$lib/format';
import InfoButton from '$lib/ui/InfoButton';

export interface ClassStripProps {
  counts: number[];
  classes: readonly string[];
  height?: number;
  named?: boolean;
}

/** The most classes the breakdown lists by name; the rest are one line. */
const BREAKDOWN_MAX = 10;

export default function ClassStrip(props: ClassStripProps) {
  const p = defaults(props, { height: 6, named: false });

  const total = computed(() => p.counts.reduce((a, b) => a + b, 0));
  const share = (c: number) => {
    const pc = (c / total.get()) * 100;
    return pc > 0 && pc < 1 ? '<1%' : `${Math.round(pc)}%`;
  };
  const ranked = computed(() =>
    p.classes
      .map((name, i) => ({ i, name, n: p.counts[i] ?? 0 }))
      .filter((c) => c.n > 0)
      .sort((a, b) => b.n - a.n || a.i - b.i),
  );
  const shown = computed(() => ranked.get().slice(0, BREAKDOWN_MAX));
  const rest = computed(() => ranked.get().slice(BREAKDOWN_MAX));
  const restN = computed(() => rest.get().reduce((a, c) => a + c.n, 0));

  const strip = () => (
    <>
      {p.named ? (
        <span class="cs-head" aria-hidden="true">
          Class balance<ChevronDown class="cs-chev" size={12} strokeWidth={2} />
        </span>
      ) : null}{' '}
      <span class="cs-line" aria-hidden="true">
        <span class="strip" style:height={`${p.height}px`}>
          <Index each={p.counts}>{(c, i) => <>{c() > 0 ? <span style:flex-grow={c()} style:background={classInk(i)}></span> : null}</>}</Index>
        </span>{' '}
        {!p.named ? <ChevronDown class="cs-chev" size={12} strokeWidth={2} /> : null}
      </span>
    </>
  );

  return (
    <span class="cs" onclick={(e) => e.stopPropagation()}>
      <InfoButton label="Class balance" class="cs-btn" trigger={strip}>
        <span class="bd">
          <span class="bd-h">
            Class balance <span class="bd-sub num">{num(total.get())} boxes</span>
          </span>{' '}
          {total.get() ? (
            <span class="bd-rows" role="list">
              <For each={shown.get()} key={(c) => c.i}>
                {(c) => (
                  <span class="bd-row" role="listitem">
                    <span class="sw" style:background={classInk(c().i)} aria-hidden="true"></span>{' '}
                    <span class="bd-name">{c().name}</span>{' '}
                    <span class="bd-n num">{num(c().n)}</span>{' '}
                    <span class="bd-p num">{share(c().n)}</span>
                  </span>
                )}
              </For>{' '}
              {rest.get().length ? (
                <span class="bd-row bd-rest" role="listitem">
                  <span class="sw" aria-hidden="true"></span>{' '}
                  <span class="bd-name">{rest.get().length} more classes</span>{' '}
                  <span class="bd-n num">{num(restN.get())}</span>{' '}
                  <span class="bd-p num">{share(restN.get())}</span>
                </span>
              ) : null}
            </span>
          ) : (
            <span>No boxes yet.</span>
          )}
        </span>
      </InfoButton>
    </span>
  );
}

css`
  .cs { display: block; min-width: 0; }
  .cs :global(.info-btn.cs-btn) {
    display: block;
    width: 100%;
    height: auto;
    padding: var(--space-2) 0;
    margin: calc(var(--space-2) * -1) 0;
    text-decoration: none;
    cursor: pointer;
  }
  .cs-head,
  .cs-line { display: flex; align-items: center; width: 100%; }
  .cs-head {
    gap: 2px;
    margin-bottom: var(--space-1);
    font-size: var(--type-sm-size);
    line-height: 16px;
    color: var(--text-tertiary);
    white-space: nowrap;
  }
  .cs-line { gap: var(--space-1); }
  .cs :global(.cs-chev) {
    flex-shrink: 0;
    color: var(--text-tertiary);
    transition: transform var(--dur-fast) var(--ease-standard);
  }
  .cs :global(.info-btn.cs-btn[aria-expanded='true'] .cs-chev) { transform: rotate(180deg); }
  .cs :global(.info-btn.cs-btn:hover .cs-chev),
  .cs :global(.info-btn.cs-btn:hover .cs-head) { color: var(--text-secondary); }
  .strip {
    flex: 1;
    min-width: 0;
    display: flex;
    gap: 1px;
    width: 100%;
    border-radius: 999px;
    overflow: hidden;
    background: var(--bg-active);
    transition: transform var(--dur-fast) var(--ease-standard);
  }
  :global(.info-btn.cs-btn:hover) .strip,
  :global(.info-btn.cs-btn[aria-expanded='true']) .strip { transform: scaleY(1.5); }
  .strip > span {
    flex-basis: 0;
    min-width: 2px;
    box-shadow: inset 0 0 0 1px var(--chart-swatch-edge);
  }
  .bd { display: grid; gap: var(--space-2); min-width: 200px; }
  .bd-h { color: var(--text-primary); font-weight: var(--weight-medium); }
  .bd-sub { margin-left: var(--space-1); color: var(--text-tertiary); font-weight: var(--weight-regular); }
  .bd-rows { display: grid; grid-template-columns: 8px minmax(0, 1fr) auto 40px; column-gap: var(--space-2); }
  .bd-row { display: contents; }
  .bd-row > span { display: flex; align-items: center; min-height: 24px; }
  .bd-row .sw {
    width: 8px;
    height: 8px;
    min-height: 0;
    align-self: center;
    border-radius: 2px;
    box-shadow: inset 0 0 0 1px var(--chart-swatch-edge);
  }
  .bd-rest .sw { box-shadow: inset 0 0 0 1px var(--line-strong); }
  .bd-name { color: var(--text-primary); overflow-wrap: anywhere; }
  .bd-n, .bd-p { justify-content: flex-end; }
  .bd-p { color: var(--text-tertiary); }
`;
