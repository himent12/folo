/** Loading placeholder block, inline text stand-in, or viewfinder-framed image placeholder. */
import { css, defaults } from 'fw';

export interface SkeletonProps {
  w?: string;
  h?: string;
  r?: string;
  /** Inline text placeholder keeping its line height. */
  inline?: boolean;
  /** Image placeholder with subtle viewfinder corners and sweep animation. */
  image?: boolean;
  class?: string;
}

export default function Skeleton(props: SkeletonProps) {
  const p = defaults(props, { w: '100%', h: '12px', r: 'var(--radius-sm)', inline: false, image: false, class: '' });
  return (
    <span class={`sk ${p.class}`} class:inline={p.inline} class:image={p.image} style:width={p.w} style:height={p.h} style:border-radius={p.r} aria-hidden="true"></span>
  );
}

css`
  .sk { display: block; background: linear-gradient(90deg, var(--bg-active) 0%, var(--bg-hover) 50%, var(--bg-active) 100%); background-size: 200% 100%; animation: shimmer 1.4s linear infinite; }
  .inline { display: inline-block; vertical-align: middle; }
  .image { position: relative; overflow: hidden; background: var(--bg-raised); animation: none; }
  :global([data-theme='light']) .image { background: linear-gradient(var(--bg-active), var(--bg-active)) var(--bg-raised); }
  .image::before {
    content: ''; position: absolute; inset: var(--space-2); border: 1.5px solid var(--line-strong); border-radius: 2px;
    mask:
      linear-gradient(#000 0 0) top left / 12px 12px no-repeat,
      linear-gradient(#000 0 0) top right / 12px 12px no-repeat,
      linear-gradient(#000 0 0) bottom left / 12px 12px no-repeat,
      linear-gradient(#000 0 0) bottom right / 12px 12px no-repeat;
  }
  .image::after {
    content: ''; position: absolute; inset: 0;
    background: linear-gradient(100deg, transparent 30%, var(--bg-hover) 50%, transparent 70%);
    background-size: 250% 100%; background-position: 125% 0; animation: sweep 1.6s var(--ease-standard) infinite;
  }
  @media (prefers-reduced-motion: reduce) { .image::after { display: none; } }
  @keyframes shimmer { from { background-position: 100% 0; } to { background-position: -100% 0; } }
  @keyframes sweep { to { background-position: -25% 0; } }
`;
