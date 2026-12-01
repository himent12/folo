// Horizontal scroll edge-fade action (`use:fadeScroll`) managing `data-fade` and conditional keyboard tabIndex.
import { on, rafResize } from './internal';

export function fadeScroll(node: HTMLElement) {
  const update = () => {
    const max = node.scrollWidth - node.clientWidth;
    const start = node.scrollLeft > 1;
    const end = max > 1 && node.scrollLeft < max - 1;
    const next = start || end ? (start && end ? 'both' : start ? 'start' : 'end') : undefined;
    if (next !== node.dataset.fade) {
      if (next) node.dataset.fade = next;
      else delete node.dataset.fade;
    }
    if (max > 1) { if (node.getAttribute('tabindex') !== '0') node.tabIndex = 0; }
    else if (node.hasAttribute('tabindex')) node.removeAttribute('tabindex');
  };
  const ro = rafResize(node, update);
  const off = on(node, 'scroll', update, { passive: true });
  return { update, destroy() { off(); ro.destroy(); } };
}
