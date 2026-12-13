// Lucide icons as components (`$icons/<name>` built from framework/icons/lucide.json).

import { renderEffect } from './core';
import { setAttribute } from './attrs';
import { isProxy } from './component';
import { setEvent } from './events';

export type IconNode = [tag: string, attrs: Record<string, string>][];
export interface IconData { name: string; size?: number; node: IconNode; aliases?: string[] }
export interface IconProps {
  size?: number | string; color?: string; strokeWidth?: number | string;
  absoluteStrokeWidth?: boolean; nonScalingStroke?: boolean; class?: string; title?: string; role?: string;
  [attr: `aria-${string}` | `data-${string}`]: unknown;
  [attr: string]: unknown;
}
/** An icon component (lucide or custom). */
export type IconComponent = (props: IconProps) => JSX.Element;

const NS = 'http://www.w3.org/2000/svg';
const OWN = new Set(['color', 'size', 'width', 'height', 'strokeWidth', 'absoluteStrokeWidth', 'nonScalingStroke', 'class', 'children', 'iconNode', 'icon']);
const isA11yKey = (k: string) => k.startsWith('aria-') || k === 'role' || k === 'title';

function hasReactiveProps(p: Record<PropertyKey, unknown>): boolean {
  if (isProxy(p)) return true;
  for (const k of Object.getOwnPropertyNames(p)) if (Object.getOwnPropertyDescriptor(p, k)?.get !== undefined) return true;
  return false;
}

const setEventOrAttr = (svg: SVGElement, k: string, v: unknown) =>
  k[0] === 'o' && k[1] === 'n' && typeof v === 'function' ? setEvent(svg, k.slice(2), v) : setAttribute(svg, k, v);

/** Internal: builds a component for one vendored lucide icon. */
export function createIcon(icon: IconData): IconComponent {
  const box = icon.size ?? 24;
  const classes = [...new Set(['lucide', `lucide-${icon.name}`, ...(icon.aliases ?? []).filter((a) => a.trim() !== '').map((a) => `lucide-${a}`), 'lucide-icon'])].join(' ');
  const baseDefaults: Record<string, unknown> = {
    xmlns: NS, width: 24, height: 24, viewBox: `0 0 ${box} ${box}`, fill: 'none',
    stroke: 'currentColor', 'stroke-width': 2, 'stroke-linecap': 'round', 'stroke-linejoin': 'round', class: classes,
  };
  const defaults: Record<string, unknown> = { ...baseDefaults, 'aria-hidden': 'true' };
  let body: SVGElement | undefined;
  return (props) => {
    if (body === undefined) {
      body = document.createElementNS(NS, 'svg');
      for (const k in defaults) body.setAttribute(k, String(defaults[k]));
      for (const [tag, attrs] of icon.node) {
        const child = document.createElementNS(NS, tag);
        for (const k in attrs) child.setAttribute(k, attrs[k]!);
        body.appendChild(child);
      }
    }
    const p = props as Record<string, unknown>, nonScaling = Boolean(p.nonScalingStroke);
    const svg = body.cloneNode(!nonScaling) as SVGElement;
    if (nonScaling) {
      for (let c = body.firstChild; c !== null; c = c.nextSibling) {
        const clone = c.cloneNode(false) as SVGElement;
        clone.setAttribute('vector-effect', 'non-scaling-stroke');
        svg.appendChild(clone);
      }
    }
    const resolveCore = () => {
      const size = p.size ?? 24, sw = p.strokeWidth ?? 2;
      return {
        width: p.width ?? size, height: p.height ?? size, stroke: p.color || 'currentColor',
        'stroke-width': p.absoluteStrokeWidth ? (Number(sw) * box) / Number(size) : sw,
        class: p.class ? `${classes} ${p.class}` : classes,
      };
    };
    if (!hasReactiveProps(p)) {
      const core = resolveCore();
      for (const k in core) if (core[k as keyof typeof core] !== baseDefaults[k]) setAttribute(svg, k, core[k as keyof typeof core]);
      let a11y = 'children' in p;
      const hasAriaHidden = 'aria-hidden' in p;
      if (hasAriaHidden) svg.removeAttribute('aria-hidden');
      for (const k in p) { if (!OWN.has(k)) { if (isA11yKey(k)) a11y = true; setEventOrAttr(svg, k, p[k]); } }
      if (a11y && !hasAriaHidden) svg.removeAttribute('aria-hidden');
      return svg;
    }
    let prev: Record<string, unknown> = defaults;
    renderEffect(() => {
      const rest: Record<string, unknown> = {};
      let a11y = 'children' in p;
      for (const k in p) if (!OWN.has(k)) { rest[k] = p[k]; if (isA11yKey(k)) a11y = true; }
      const next: Record<string, unknown> = { ...baseDefaults, ...resolveCore(), ...(a11y ? {} : { 'aria-hidden': 'true' }), ...rest };
      const hadExplicitAria = prev === defaults && 'aria-hidden' in rest;
      if (hadExplicitAria) svg.removeAttribute('aria-hidden');
      for (const k in prev) if (!(k in next)) svg.removeAttribute(k);
      for (const k in next) { const v = next[k]; if (v !== prev[k] || (hadExplicitAria && k === 'aria-hidden')) setEventOrAttr(svg, k, v); }
      prev = next;
    });
    return svg;
  };
}
