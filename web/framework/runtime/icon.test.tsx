// @vitest-environment happy-dom
import { describe, expect, it, vi } from 'vitest';
import { deep, flush, getOwner, mergeProps, signal, type Owner } from 'fw';
import { createIcon } from './icon';
import { useRuntimeTest } from './testHelpers.testing';

const env = useRuntimeTest();
const SampleIcon = createIcon({
  name: 'check',
  aliases: ['done'],
  node: [['path', { d: 'M20 6 9 17l-5-5' }], ['circle', { cx: '12', cy: '12', r: '10' }]],
});
const SmallBoxIcon = createIcon({ name: 'dot', size: 16, node: [['circle', { cx: '8', cy: '8', r: '2' }]] });
const attrs = (el: Element, keys: string[]) => Object.fromEntries(keys.map((k) => [k, el.getAttribute(k)]));
const attrNames = (el: Element) => [...el.attributes].map((a) => a.name);

describe('createIcon', () => {
  it('clones baked template attributes and children for static defaults without creating a renderEffect', () => {
    let rootOwner: Owner | null = null;
    let svg!: SVGElement;
    env.root(() => {
      rootOwner = getOwner();
      svg = SampleIcon({}) as SVGElement;
    });

    expect(svg.tagName.toLowerCase()).toBe('svg');
    expect(svg.namespaceURI).toBe('http://www.w3.org/2000/svg');
    expect(
      attrs(svg, ['xmlns', 'width', 'height', 'viewBox', 'fill', 'stroke', 'stroke-width', 'stroke-linecap', 'stroke-linejoin', 'class', 'aria-hidden']),
    ).toEqual({
      xmlns: 'http://www.w3.org/2000/svg',
      width: '24',
      height: '24',
      viewBox: '0 0 24 24',
      fill: 'none',
      stroke: 'currentColor',
      'stroke-width': '2',
      'stroke-linecap': 'round',
      'stroke-linejoin': 'round',
      class: 'lucide lucide-check lucide-done lucide-icon',
      'aria-hidden': 'true',
    });
    expect(svg.children).toHaveLength(2);
    expect(svg.children[0]!.tagName.toLowerCase()).toBe('path');
    expect(svg.children[0]!.getAttribute('d')).toBe('M20 6 9 17l-5-5');
    expect(svg.children[1]!.getAttribute('r')).toBe('10');
    expect(rootOwner!._first).toBeNull();
  });

  it('applies static custom props, overrides, nonScalingStroke, a11y, and events accurately', () => {
    const clicked = vi.fn();
    const { container } = env.mount(() => (
      <div>
        <SampleIcon size={16} color="#f00" strokeWidth={1.5} absoluteStrokeWidth nonScalingStroke class="extra" fill="blue" aria-label="Confirmed" data-id="ok" onclick={clicked} />
        <SampleIcon aria-hidden={false} />
        <SmallBoxIcon size={8} strokeWidth={2} absoluteStrokeWidth />
      </div>
    ));

    const [first, second, third] = container.querySelectorAll('svg');
    expect(attrs(first!, ['width', 'height', 'stroke', 'stroke-width', 'class', 'fill', 'aria-label', 'aria-hidden', 'data-id'])).toEqual({
      width: '16',
      height: '16',
      stroke: '#f00',
      'stroke-width': '2.25',
      class: 'lucide lucide-check lucide-done lucide-icon extra',
      fill: 'blue',
      'aria-label': 'Confirmed',
      'aria-hidden': null,
      'data-id': 'ok',
    });
    expect([...first!.children].map((c) => c.getAttribute('vector-effect'))).toEqual(['non-scaling-stroke', 'non-scaling-stroke']);
    first!.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(clicked).toHaveBeenCalledOnce();

    expect(second!.getAttribute('aria-hidden')).toBe('false');
    expect(second!.children[0]!.hasAttribute('vector-effect')).toBe(false);
    expect(attrs(third!, ['viewBox', 'stroke-width'])).toEqual({ viewBox: '0 0 16 16', 'stroke-width': '4' });
  });

  it('updates reactively when passed getter props or merged PROXY props', () => {
    const size = signal(14);
    const cls = signal<string | undefined>('a');
    const label = signal<string | undefined>(undefined);
    const extra = signal<Record<string, unknown>>({ 'data-step': '1', fill: 'green' });

    const { container } = env.mount(() => (
      <div>
        <SampleIcon size={size.get()} class={cls.get()} aria-label={label.get()} />
        <SampleIcon {...extra.get()} />
      </div>
    ));
    const [reactiveSvg, spreadSvg] = container.querySelectorAll('svg');
    expect(attrs(reactiveSvg!, ['width', 'class', 'aria-hidden'])).toEqual({
      width: '14',
      class: 'lucide lucide-check lucide-done lucide-icon a',
      'aria-hidden': null,
    });

    size.set(20);
    cls.set(undefined);
    label.set('Saved');
    flush();
    expect(attrs(reactiveSvg!, ['width', 'class', 'aria-label'])).toEqual({
      width: '20',
      class: 'lucide lucide-check lucide-done lucide-icon',
      'aria-label': 'Saved',
    });

    expect(attrs(spreadSvg!, ['data-step', 'fill', 'aria-hidden'])).toEqual({ 'data-step': '1', fill: 'green', 'aria-hidden': 'true' });
    extra.set({ role: 'img' });
    flush();
    expect(attrs(spreadSvg!, ['data-step', 'fill', 'role', 'aria-hidden'])).toEqual({ 'data-step': null, fill: 'none', role: 'img', 'aria-hidden': null });
    extra.set({});
    flush();
    expect(attrs(spreadSvg!, ['role', 'aria-hidden'])).toEqual({ role: null, 'aria-hidden': 'true' });

    const sw = signal(1);
    let svg!: SVGElement;
    env.root(() => { svg = SampleIcon(mergeProps({ size: 18 }, () => ({ strokeWidth: sw.get() }))) as SVGElement; });
    expect(svg.getAttribute('stroke-width')).toBe('1');
    sw.set(3);
    flush();
    expect(svg.getAttribute('stroke-width')).toBe('3');
  });

  it('tracks deep() props, preserves explicit aria-hidden order, restores nullish overrides, and cleans up static listeners', () => {
    const dp = deep<Record<string, unknown>>({ size: 16, role: 'img' });
    let deepSvg!: SVGElement;
    env.root(() => { deepSvg = SampleIcon(dp) as SVGElement; });
    expect(attrs(deepSvg, ['width', 'role', 'aria-hidden'])).toEqual({ width: '16', role: 'img', 'aria-hidden': null });
    dp.size = 32;
    dp.fill = 'orange';
    delete dp.role;
    flush();
    expect(attrs(deepSvg, ['width', 'fill', 'role', 'aria-hidden'])).toEqual({ width: '32', fill: 'orange', role: null, 'aria-hidden': 'true' });

    // Explicit aria-hidden ordering matches rest-prop order in both static and reactive paths.
    let staticOrder!: SVGElement;
    let reactiveOrder!: SVGElement;
    env.root(() => {
      staticOrder = SampleIcon({ role: 'img', 'aria-hidden': false }) as SVGElement;
      reactiveOrder = SampleIcon({ get role() { return 'img'; }, 'aria-hidden': 'true' }) as SVGElement;
    });
    expect(attrNames(staticOrder).indexOf('role')).toBeLessThan(attrNames(staticOrder).indexOf('aria-hidden'));
    expect(staticOrder.getAttribute('aria-hidden')).toBe('false');
    expect(attrNames(reactiveOrder).indexOf('role')).toBeLessThan(attrNames(reactiveOrder).indexOf('aria-hidden'));
    expect(reactiveOrder.getAttribute('aria-hidden')).toBe('true');

    // First-render nullish overrides remove baked defaults and restore them when keys drop; static onfocus cleans up.
    const overrides = signal<Record<string, unknown>>({ fill: null, viewBox: undefined, 'stroke-width': null });
    const focused = vi.fn();
    const { container, unmount } = env.mount(() => (
      <div>
        <SampleIcon {...overrides.get()} />
        <SampleIcon fill={undefined} viewBox={null} onfocus={focused} width={12} height={18} size={20} />
      </div>
    ));
    const [reactNull, staticNull] = container.querySelectorAll('svg');
    expect(attrs(reactNull!, ['fill', 'viewBox', 'stroke-width'])).toEqual({ fill: null, viewBox: null, 'stroke-width': null });
    overrides.set({});
    flush();
    expect(attrs(reactNull!, ['fill', 'viewBox', 'stroke-width'])).toEqual({ fill: 'none', viewBox: '0 0 24 24', 'stroke-width': '2' });

    expect(attrs(staticNull!, ['fill', 'viewBox', 'width', 'height'])).toEqual({ fill: null, viewBox: null, width: '12', height: '18' });
    staticNull!.dispatchEvent(new FocusEvent('focus'));
    expect(focused).toHaveBeenCalledTimes(1);
    unmount();
    staticNull!.dispatchEvent(new FocusEvent('focus'));
    expect(focused).toHaveBeenCalledTimes(1);
  });
});
