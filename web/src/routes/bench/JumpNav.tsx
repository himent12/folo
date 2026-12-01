// Sticky section jump strip with scroll-spy, fade-scroll indicators, and focus management.
import ChevronRight from '$icons/chevron-right';
import { css, effect, For, signal } from 'fw';
import { fadeScroll } from '$lib/ui/fadeScroll';
import { SCROLL_KEYS, sectionAt } from '../settings/spy';

export interface JumpNavProps {
  sections: { id: string; label: string }[];
  label: string;
}

export default function JumpNav(props: JumpNavProps) {
  const current = signal<string | undefined>(undefined);
  const el = signal<HTMLElement>();
  let chosen: string | null = null;
  let spy = () => {};

  effect(() => {
    const list = props.sections;
    let raf = 0;
    const update = () => {
      raf = 0;
      if (chosen) { current.set(chosen); return; }
      const line = el.peek()?.getBoundingClientRect().bottom ?? 100;
      const tops = list.flatMap((x) => {
        const s = document.getElementById(x.id);
        return s ? [{ id: x.id, top: s.getBoundingClientRect().top }] : [];
      });
      current.set(sectionAt(tops, line + 24));
    };
    spy = update;
    const onscroll = () => { if (!raf) raf = requestAnimationFrame(update); };
    const release = () => { if (chosen !== null) { chosen = null; onscroll(); } };
    const onkey = (e: KeyboardEvent) => {
      if (SCROLL_KEYS.has(e.key) && !(e.target as HTMLElement | null)?.closest('input, textarea, select, [role=slider], [role=radiogroup], [role=group], [role=grid]')) release();
    };
    const onpointer = (e: PointerEvent) => e.target === document.documentElement && release();
    update();
    window.addEventListener('scroll', onscroll, { passive: true });
    window.addEventListener('resize', onscroll);
    window.addEventListener('wheel', release, { passive: true });
    window.addEventListener('touchmove', release, { passive: true });
    window.addEventListener('keydown', onkey);
    window.addEventListener('pointerdown', onpointer);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('scroll', onscroll);
      window.removeEventListener('resize', onscroll);
      window.removeEventListener('wheel', release);
      window.removeEventListener('touchmove', release);
      window.removeEventListener('keydown', onkey);
      window.removeEventListener('pointerdown', onpointer);
    };
  });

  effect(() => {
    void current.get();
    const nav = el.get();
    const on = nav?.querySelector<HTMLElement>('a.on');
    if (!nav || !on) return;
    const left = on.offsetLeft - nav.offsetLeft;
    if (left - 48 < nav.scrollLeft || left + on.offsetWidth + 48 > nav.scrollLeft + nav.clientWidth)
      nav.scrollTo({ left: Math.max(0, left - (nav.clientWidth - on.offsetWidth) / 2), behavior: 'instant' });
  });

  function goTo(id: string, keyboard: boolean) {
    chosen = id;
    current.set(id);
    const target = document.getElementById(id);
    if (!target) return;
    target.scrollIntoView({ block: 'start' });
    const heading = target.querySelector<HTMLElement>('h2, h3') ?? target;
    if (!heading.hasAttribute('tabindex')) heading.setAttribute('tabindex', '-1');
    heading.focus({ preventScroll: true, ...(keyboard ? {} : { focusVisible: false }) });
    spy();
  }

  return (
    <div class="jump-bar" data-tip-chrome>
      <nav class="jump" aria-label={props.label} data-scrolls use:fadeScroll ref={el}>
        <For each={props.sections} key={(s) => s.id}>
          {(s) => (
            <a
              href={`#${s().id}`}
              class:on={current.get() === s().id}
              aria-current={current.get() === s().id ? 'location' : undefined}
              onclick={(e) => { e.preventDefault(); goTo(s().id, e.detail === 0); }}
            >
              {s().label}
            </a>
          )}
        </For>
      </nav>
      <span class="jump-more" aria-hidden="true"><ChevronRight size={16} strokeWidth={1.75} /></span>
    </div>
  );
}

css`
  .jump-bar { position: sticky; top: var(--size-topbar); z-index: var(--z-sticky); margin: calc(-1 * var(--space-2)) calc(-1 * var(--space-6)) 0; background: var(--bg-app); border-bottom: 1px solid var(--line-subtle); }
  .jump { display: flex; align-items: stretch; gap: var(--space-4); height: 44px; padding: 0 var(--space-6); overflow-x: auto; scrollbar-width: none; }
  .jump::-webkit-scrollbar { display: none; }
  .jump:global([data-fade='end']) { mask-image: linear-gradient(to right, #000 calc(100% - 80px), transparent calc(100% - 32px)); }
  .jump:global([data-fade='start']) { mask-image: linear-gradient(to left, #000 calc(100% - 48px), transparent); }
  .jump:global([data-fade='both']) { mask-image: linear-gradient(to right, transparent, #000 48px, #000 calc(100% - 80px), transparent calc(100% - 32px)); }
  .jump-more { position: absolute; top: 0; right: var(--space-2); bottom: 0; display: none; align-items: center; color: var(--text-tertiary); pointer-events: none; }
  .jump:global([data-fade='end']) + .jump-more, .jump:global([data-fade='both']) + .jump-more { display: flex; }
  .jump a { position: relative; flex-shrink: 0; display: flex; align-items: center; height: 100%; color: var(--text-secondary); font-weight: var(--weight-medium); white-space: nowrap; transition: color var(--dur-fast) var(--ease-standard); }
  .jump a::after { content: ''; position: absolute; left: 0; right: 0; bottom: 0; height: 2px; border-radius: 2px 2px 0 0; background: var(--text-primary); transform: scaleX(0); transition: transform var(--dur-base) var(--ease-out); }
  .jump a.on { color: var(--text-primary); }
  .jump a.on::after { transform: scaleX(1); }
  @media (hover: hover) {
    .jump a:hover { color: var(--text-primary); }
  }
  @media (max-width: 767px) {
    .jump-bar { margin-inline: calc(-1 * var(--space-4)); }
    .jump { padding: 0 var(--space-4); }
  }
  @media (pointer: coarse) {
    .jump { height: 52px; }
  }
`;
