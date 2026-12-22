// Save the selected axes and settings in a self-contained SVG, independent of screen width.
import type { Detector } from '../scripts/detectors.ts';
import { element, scatter } from './scatter.ts';

/** Keep the timing caveat with the figure when it leaves the page. */
export const timingVariation =
  'Median gaps from edge refinement or head choice fall within the variation between rounds.';

/** Describe the selected head in both the page caption and the exported figure. */
export function headNote(nms: boolean) {
  return nms ? 'YOLO26 uses NMS at IoU 0.70.' : 'YOLO26 uses its default end-to-end head.';
}

/** Draw the current comparison on an 800-pixel canvas with exact values below it. */
export function detectorFigure(
  card: HTMLElement,
  plotRows: Detector[],
  rows: Detector[],
  x: number,
  y: number,
  cost: string,
  score: string,
  decoding: Record<Detector['mode'], string>,
  reference?: string,
) {
  const colors = getComputedStyle(card);
  const color = (key: string) => colors.getPropertyValue('--' + key).trim();
  const ink = color('text-primary'),
    secondary = color('text-secondary'),
    paper = color('bg-panel');
  const title = score + ' vs. ' + cost;
  const variation = x >= 3 ? timingVariation : '';
  const height = variation ? 800 : 775;
  const output = element('svg', {
    width: 800,
    height,
    viewBox: `0 0 800 ${height}`,
    role: 'img',
    'aria-labelledby': 'title desc',
    'font-family': 'Geist, system-ui, sans-serif',
    style: 'font-variant-numeric:tabular-nums;max-width:100%;height:auto',
  });
  const text = (x: number, y: number, label: string, size = 16, fill = ink, weight = 400, anchor = 'start') =>
    output.append(
      element('text', { x, y, fill, 'font-size': size, 'font-weight': weight, 'text-anchor': anchor }, label),
    );
  const line = (y: number) =>
    output.append(element('line', { x1: 36, y1: y, x2: 764, y2: y, stroke: color('line-default') }));
  const display = (r: Detector) => [
    r.model.replace('yolo', 'YOLO'),
    decoding[r.mode],
    r.costs[x].toFixed(x === 2 ? 3 : 2),
    r.scores[y].toFixed(2),
  ];
  // Reuse the displayed, rounded differences even when the rows have been sorted or a reference is active.
  const matchup = Array.from(card.querySelectorAll('.detector-matchup > *'), (node) => node.textContent);
  const legend = 'COCO val2017 accuracy  ·  5,000 images  ·  One 640 × 640 pass  ·  FP32  ·  Confidence 0.001';
  const note =
    [
      'File sizes include packaging. FOLO weights expand in memory.',
      'Parameter counts refer to the fused inference networks.',
      'A multiply-add counts as two operations at 640 × 640.',
    ][x] ?? 'Latency on one i7-14700KF P-core. 512 calls on 64 photos, batch 1, confidence 0.25.';
  const method = 'FOLO uses SEBF and DFL-Rank at IoU 0.78. ' + headNote(plotRows.some((r) => r.mode === 'nms'));
  const training = 'FOLO models-v2 and YOLO26 used different training data and budgets.';
  const description = rows.map((r) => {
    const [name, mode, price, result] = display(r);
    const selected = r.model === reference ? ' (reference)' : '';
    return `${name}${selected}, ${mode}, ${score} ${result} COCO points, ${cost} ${price}.`;
  });
  output.append(
    element('title', { id: 'title' }, title),
    element(
      'desc',
      { id: 'desc' },
      [legend + '.', matchup.join('. ') + '.', ...description, training, method, note, variation].join(' '),
    ),
    element('rect', {
      x: 0.5,
      y: 0.5,
      width: 799,
      height: height - 1,
      rx: 12,
      fill: paper,
      stroke: color('line-default'),
    }),
  );
  text(36, 42, title, 29, ink, 600);
  text(36, 70, legend, 16, secondary);
  text(36, 101, matchup[0], 15, ink, 500);
  text(550, 101, matchup[1], 15, ink, 600, 'end');
  text(764, 101, matchup[2], 15, ink, 600, 'end');

  // Draw at a fixed width and resolve the actual theme, with no external CSS or hover state.
  const plot = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  plot.id = 'detector-export';
  plot.classList.add('detector-plot');
  plot.style.display = 'none';
  scatter(plot, plotRows, y, x, cost, score, reference, 606);
  card.append(plot);
  try {
    for (const node of plot.querySelectorAll<SVGElement>('text,line,circle,rect')) {
      const style = getComputedStyle(node);
      for (const prop of [
        'fill',
        'stroke',
        'stroke-width',
        'stroke-dasharray',
        'opacity',
        'font-size',
        'font-weight',
        'paint-order',
      ]) {
        node.setAttribute(prop, style.getPropertyValue(prop));
      }
    }
  } finally {
    plot.remove();
  }
  const marks = element('g', { transform: 'translate(36 116) scale(1.2)' });
  marks.append(...plot.childNodes);
  output.append(marks);

  text(36, 518, 'Detector', 15, secondary, 500);
  text(246, 518, 'Box selection', 15, secondary, 500);
  text(608, 518, cost + ' ↓', 15, secondary, 500, 'end');
  text(764, 518, score + ' ↑', 15, secondary, 500, 'end');
  line(529);
  rows.forEach((r, i) => {
    const [name, mode, price, result] = display(r);
    const cy = 552 + 30 * i;
    text(
      36,
      cy,
      name + (r.model === reference ? '  ·  reference' : ''),
      16,
      r.folo ? color('chart-text-1') : ink,
      600,
    );
    text(246, cy, mode, 16, secondary);
    text(608, cy, price, 16, ink, 500, 'end');
    text(764, cy, result, 16, ink, 600, 'end');
  });
  line(659);
  text(36, 690, training, 15, secondary);
  text(36, 715, method, 15, secondary);
  text(36, 740, note, 15, secondary);
  if (variation) text(36, 765, variation, 15, secondary);
  return new XMLSerializer().serializeToString(output);
}
