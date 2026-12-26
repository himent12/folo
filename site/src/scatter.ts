// The exact, sortable data table is the text equivalent of the plot.
import type { Detector } from '../scripts/detectors.ts';

/** Display name for a detector model (`yolo26n` -> `YOLO26n`). */
export const modelLabel = (model: string) => model.replace('yolo', 'YOLO');

/** Format a detector cost value (GFLOPs uses 3 decimals, others use 2). */
export const formatCost = (value: number, costIndex: number) => value.toFixed(costIndex === 2 ? 3 : 2);

const svgNS = 'http://www.w3.org/2000/svg';
/** Create an SVG node without interpreting its label as markup. */
export function element(name: string, attrs: Record<string, string | number>, label?: string) {
  const node = document.createElementNS(svgNS, name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  if (label) node.textContent = label;
  return node;
}

// Choose human-readable steps. Start the cost axis at zero and pad the score range.
function step(span: number) {
  const power = 10 ** Math.floor(Math.log10(span));
  return [1, 2, 2.5, 5, 10].find((n) => n * power >= span)! * power;
}

interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}
const overlaps = (a: Box, b: Box) => a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;

// Close scores at nearly identical parameter counts can put two names on top of one another.
// Reserve the points first, then try the nearest free label positions, using a leader if needed.
function labelBox(x: number, y: number, w: number, area: Box, taken: Box[]): Box {
  const h = 20;
  for (let d = 0; d < area.h; d += h) {
    for (const offset of d ? [-d, d] : [0]) {
      for (const left of [x + 9, x - 9 - w]) {
        const box = { x: left, y: y - h / 2 + offset, w, h };
        if (box.x < area.x || box.x + w > area.x + area.w || box.y < area.y || box.y + h > area.y + area.h)
          continue;
        if (!taken.some((other) => overlaps(box, other))) return box;
      }
    }
  }
  throw new Error('Insufficient space to label this comparison');
}

let plotId = 0;
const radius = 11;

// Share the overlapping part of two targets at the perpendicular bisector. Clipping
// both the ink and the hit area keeps the nearer point visible and clickable, even
// when two measured positions are less than a pixel apart. Labels stay independent.
function markerLayer(group: SVGElement, points: { x: number; y: number }[], index: number, prefix: string) {
  const point = points[index];
  let layer = group;
  for (const [i, other] of points.entries()) {
    const dx = point.x - other.x;
    const dy = point.y - other.y;
    if (other === point || Math.hypot(dx, dy) >= 2 * radius) continue;
    const id = `${prefix}-clip-${index}-${i}`;
    const clip = element('clipPath', { id });
    const angle = (Math.atan2(dy, dx) * 180) / Math.PI;
    clip.append(
      element('rect', {
        x: 0,
        y: -2 * radius,
        width: 3 * radius,
        height: 4 * radius,
        transform: `translate(${point.x - dx / 2} ${point.y - dy / 2}) rotate(${angle})`,
      }),
    );
    const half = element('g', { 'clip-path': `url(#${id})` });
    layer.append(clip, half);
    layer = half;
  }
  return layer;
}

/** Fit a directly labeled comparison to its container or to a fixed export width. */
export function scatter(
  svg: SVGSVGElement,
  models: Detector[],
  score: number,
  cost: number,
  xLabel: string,
  yLabel: string,
  reference?: string,
  width = Math.max(256, Math.round(svg.getBoundingClientRect().width)),
) {
  const small = width < 460;
  const height = small ? 274 : 310;
  const left = 34,
    top = 32,
    right = width - 15,
    bottom = height - 54;
  const area = { x: left, y: top - 8, w: right - left, h: bottom - top + 15 };
  const maxCost = Math.max(...models.map((m) => m.costs[cost]));
  const scores = models.map((m) => m.scores[score]);
  const lo = Math.min(...scores),
    hi = Math.max(...scores);
  const dy = step(Math.max(1, hi - lo) / 4),
    dx = step(maxCost / (small ? 4 : 5));
  const xMax = dx * Math.ceil(maxCost / dx);
  const yMin = dy * Math.floor((lo - 0.35 * dy) / dy),
    yMax = dy * Math.ceil((hi + 0.35 * dy) / dy);
  const px = (v: number) => left + ((right - left) * v) / xMax;
  const py = (v: number) => bottom - ((bottom - top) * (v - yMin)) / (yMax - yMin);

  const plot = document.createDocumentFragment();
  const grid = (x1: number, y1: number, x2: number, y2: number, dash = false) =>
    plot.append(element('line', { x1, y1, x2, y2, class: dash ? 'plot-guide' : 'plot-rule' }));
  const text = (x: number, y: number, label: string, anchor = 'middle') =>
    plot.append(element('text', { x, y, 'text-anchor': anchor }, label));
  text(0, 14, yLabel + ' ↑', 'start');
  text((left + right) / 2, height - 4, xLabel + ' ↓');
  for (let v = yMin; v <= yMax; v += dy) {
    grid(left, py(v), right, py(v));
    text(left - 8, py(v) + 4, String(v), 'end');
  }
  for (let v = 0; v <= xMax; v += dx) {
    grid(px(v), top, px(v), bottom, true);
    text(px(v), bottom + 20, String(v));
  }

  const points = models.map((m) => ({ m, x: px(m.costs[cost]), y: py(m.scores[score]) }));
  const target = points.find(({ m }) => m.model === reference);
  if (target) {
    // The upper-left quadrant improves on both the selected cost and score.
    plot.append(
      element('line', { x1: left, y1: target.y, x2: right, y2: target.y, class: 'plot-reference' }),
      element('line', { x1: target.x, y1: top, x2: target.x, y2: bottom, class: 'plot-reference' }),
    );
  }
  const taken = points.map(({ x, y }) => ({ x: x - 8, y: y - 8, w: 16, h: 16 }));
  // Scope references to this plot. Standalone downloads use a stable ID.
  svg.id ||= 'detector-plot-' + ++plotId;
  for (const [index, { m, x, y }] of points.entries()) {
    const own = m.folo;
    const group = element('g', { 'data-model': m.model, class: own ? 'plot-folo' : 'plot-yolo' });
    if (reference === m.model) group.classList.add('is-reference');
    const box = labelBox(x, y, own ? 54 : 72, area, taken);
    taken.push(box);
    const mid = box.y + box.h / 2;
    if (Math.abs(y - mid) > 1)
      group.append(element('line', { x1: x, y1: y, x2: x < box.x ? box.x : box.x + box.w, y2: mid }));
    markerLayer(group, points, index, svg.id).append(
      element('circle', { cx: x, cy: y, r: radius, class: 'plot-focus' }),
      own
        ? element('circle', { cx: x, cy: y, r: 6, class: 'plot-mark' })
        : element('rect', { x: x - 5.5, y: y - 5.5, width: 11, height: 11, rx: 1, class: 'plot-mark' }),
    );
    group.append(element('text', { x: box.x + box.w / 2, y: mid + 4, 'text-anchor': 'middle' }, modelLabel(m.model)));
    plot.append(group);
  }
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.replaceChildren(plot);
}
