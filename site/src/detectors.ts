// Enhance the download-size picture on the landing page and in the benchmark guide.
import type { Comparison, Detector } from '../scripts/detectors.ts';
import { scatter } from './scatter.ts';
import { detectorFigure, timingVariation } from './figure.ts';
import './styles/detectors.css';

const costs = ['Download (MB)', 'Parameters (M)', 'GFLOPs', 'Median (ms)', 'p90 (ms)'];
const decoding = { rank: 'DFL-Rank', edges: 'DFL-Rank + edges', e2e: 'End-to-end', nms: 'NMS' } as const;
// Area ranges and overlap cutoffs follow pycocotools' COCO bbox evaluation.
const scoreNotes: Record<string, string> = {
  AP: 'AP averages precision over ten box overlap (IoU) thresholds from 0.50 to 0.95.',
  AP50: 'AP50 measures average precision at a box overlap (IoU) of at least 0.50.',
  AP75: 'AP75 measures average precision at a box overlap (IoU) of at least 0.75.',
  'AP small': 'Average precision for objects covering up to 1,024 pixels in the original image.',
  'AP medium': 'Average precision for objects covering 1,024 to 9,216 pixels in the original image.',
  'AP large': 'Average precision for objects covering at least 9,216 pixels in the original image.',
  AR100: 'AR100 measures average recall with up to 100 detections per image and category.',
};
const timingNotes =
  'Latency uses one i7-14700KF performance core. We timed 512 predictions on 64 photos at batch one, ' +
  'from decoded pixels to boxes at confidence 0.25. Accuracy uses confidence 0.001. ' +
  timingVariation;
const costNotes = [
  'File sizes include packaging. Both FOLO downloads expand into floating-point weights in memory.',
  'Parameter counts are for the fused inference networks, in millions.',
  'Counts include convolutions and matrix multiplications at 640 × 640. A multiply-add counts as two operations.',
];

// Report differences in displayed units so subtracting the two cells gives the printed value.
function difference(value: string, reference: string, digits: number) {
  const delta = Number(value) - Number(reference);
  return (delta > 0 ? '+' : delta < 0 ? '−' : '') + Math.abs(delta).toFixed(digits);
}

function downloadCsv(rows: Detector[], metrics: string[]) {
  const data = [
    [
      'Model',
      'Box selection',
      ...metrics.map((name) => name + ' (COCO points)'),
      ...costs.map((s, i) => (i < 3 ? s : 'i7-14700KF P-core 1 thread ' + s)),
      'Fastest round median (ms)',
      'Slowest round median (ms)',
      'Fusion',
      'Box selection IoU',
      'Max detections per image',
      'Input (px)',
      'Precision',
      'Accuracy dataset',
      'Accuracy images',
      'Accuracy confidence',
      'Latency confidence',
      'Latency batch size',
      'Latency images',
      'Timed calls',
    ],
    ...rows.map((r) => [
      r.model,
      decoding[r.mode],
      ...r.scores,
      ...r.costs,
      r.roundMin,
      r.roundMax,
      r.folo ? 'SEBF' : 'None',
      r.folo ? 0.78 : r.mode === 'nms' ? 0.7 : '',
      300,
      '640x640',
      'FP32',
      'COCO val2017',
      5000,
      0.001,
      0.25,
      1,
      64,
      512,
    ]),
  ];
  const csv = data
    .map((row) => row.map((value) => `"${String(value).replaceAll('"', '""')}"`).join(','))
    .join('\r\n');
  saveFile(csv + '\r\n', 'text/csv', 'folo-models-v2.csv');
}

function saveFile(data: string, type: string, name: string) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([data], { type: type + ';charset=utf-8' }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

/** Enhance a static comparison in place and keep it available as the print fallback. */
export function compare(img: HTMLImageElement, offlineUrl?: string) {
  const fallback = img.closest('p');
  if (!fallback || !img.dataset.detectors) return;
  const data: Comparison = JSON.parse(img.dataset.detectors);
  const card = document.createElement('figure');
  card.className = 'detector-chart';
  card.setAttribute('aria-label', 'Compare detector accuracy and cost');
  card.innerHTML = `
    <div class="detector-head">
      <strong>Accuracy and cost</strong>
      <div class="detector-actions">
        <button type="button" class="detector-save detector-svg" aria-label="Download the selected comparison as SVG" title="Save this chart as an SVG">SVG</button>
        <button type="button" class="detector-save detector-csv">CSV</button>
      </div>
    </div>
    <div class="detector-pickers">
      <label>Score ↑<select class="detector-score"></select></label>
      <label>Cost ↓<select class="detector-cost"></select></label>
      <label>YOLO26 head<select class="detector-head-mode">
        <option value="e2e">End-to-end</option>
        <option value="nms">NMS</option>
      </select></label>
      <label class="detector-edges"><input type="checkbox" checked>Refine FOLO v2 edges</label>
    </div>
    <div class="detector-matchup"></div>
    <svg class="detector-plot" aria-hidden="true"></svg>
    <table aria-label="Detector comparison">
      <thead><tr><th scope="col"><button type="button">Detector</button></th><th scope="col"><button type="button"></button></th><th scope="col"><button type="button"></button></th></tr></thead>
      <tbody></tbody>
    </table>
    <div class="detector-hint"></div>
    <span class="visually-hidden" role="status"></span>
    <figcaption>COCO val2017 accuracy · 5,000 images · FP32 · One 640 × 640 pass<br>FOLO models-v2 uses SEBF and DFL-Rank at IoU 0.78. Training data and budgets differed. <span></span></figcaption>`;
  const find = <T extends Element>(selector: string) => card.querySelector<T>(selector)!;
  if (offlineUrl) {
    const offline = document.createElement('a');
    offline.textContent = 'Save an offline copy (HTML)';
    offline.href = offlineUrl;
    offline.download = 'folo-detectors.html';
    find('figcaption').append(' ', offline);
  }
  const svg = find<SVGSVGElement>('.detector-plot');
  const score = find<HTMLSelectElement>('.detector-score'),
    cost = find<HTMLSelectElement>('.detector-cost');
  const head = find<HTMLSelectElement>('.detector-head-mode');
  const edges = find<HTMLInputElement>('input');
  const body = find<HTMLTableSectionElement>('tbody');
  const headers = [...card.querySelectorAll('thead button')];
  const status = find<HTMLElement>('[role="status"]');
  data.metrics.forEach((name) => score.add(new Option(name)));
  costs.forEach((name) => {
    const option = new Option(name);
    if (name.endsWith('(ms)')) option.title = 'One CPU thread · ' + name;
    cost.add(option);
  });
  const save = find<HTMLButtonElement>('.detector-csv');
  save.setAttribute('aria-label', 'Download all metrics for the four displayed detectors as CSV');
  save.title = 'Download all metrics for these settings';
  let rows: Detector[] = [];
  let plotRows: Detector[] = [];
  let column = 2,
    ascending = false;
  let baseline: string | undefined;
  // Sorting the table must not move the plot labels.
  const draw = () => {
    scatter(
      svg,
      plotRows,
      score.selectedIndex,
      cost.selectedIndex,
      cost.value,
      score.value,
      baseline,
    );
    highlight(body.querySelector<HTMLTableRowElement>('.is-highlighted')?.dataset.model);
  };
  function highlight(model?: string) {
    // A layout change can send pointerover to a stationary pointer over the
    // header. Keep the keyboard target when the pointer isn't on a detector.
    const active = model ?? body.querySelector('button:focus-visible')?.closest('tr')?.dataset.model;
    for (const node of card.querySelectorAll<HTMLElement>('[data-model]')) {
      node.classList.toggle('is-highlighted', node.dataset.model === active);
    }
  }

  function showDifferences() {
    const reference = rows.find((row) => row.model === baseline);
    const hint = find<HTMLElement>('.detector-hint');
    hint.textContent = reference
      ? 'Differences from ' + reference.model.replace('yolo', 'YOLO') + ' using the displayed values.'
      : 'Select a point or detector name to compare differences.';
    if (reference) {
      const clear = document.createElement('button');
      clear.type = 'button';
      clear.textContent = 'Clear';
      clear.addEventListener('click', () => {
        const selected = body.querySelector<HTMLButtonElement>('button[aria-pressed="true"]');
        baseline = undefined;
        showDifferences();
        selected?.focus();
      });
      hint.append(' ', clear);
    }
    const x = cost.selectedIndex,
      y = score.selectedIndex;
    const decimals = x === 2 ? 3 : 2;
    for (const [i, tr] of [...body.rows].entries()) {
      const row = rows[i];
      const selected = row === reference;
      tr.classList.toggle('is-reference', selected);
      tr.querySelector('button')!.setAttribute('aria-pressed', String(selected));
      tr.querySelectorAll('small').forEach((el) => el.remove());
      tr.querySelectorAll('td').forEach((cell) => cell.removeAttribute('aria-label'));
      if (!reference || selected) continue;
      [reference.costs[x], reference.scores[y]].forEach((value, j) => {
        const cell = tr.cells[j + 1];
        const digits = j === 0 ? decimals : 2;
        const note = document.createElement('small');
        note.textContent = difference(cell.textContent!, value.toFixed(digits), digits);
        cell.setAttribute(
          'aria-label',
          cell.textContent +
            ', difference from ' +
            reference.model.replace('yolo', 'YOLO') +
            ' ' +
            note.textContent,
        );
        cell.append(note);
      });
    }
    status.textContent = reference
      ? 'Comparing with ' + reference.model.replace('yolo', 'YOLO') + '.'
      : 'Showing absolute values.';
    draw();
  }

  function update() {
    const x = cost.selectedIndex,
      y = score.selectedIndex;
    const foloMode = edges.checked ? 'edges' : 'rank';
    const yoloMode = head.value === 'nms' ? 'nms' : 'e2e';
    plotRows = data.models.filter((r) => r.mode === (r.folo ? foloMode : yoloMode));
    // Compare like sizes regardless of how the reader sorts the table.
    const matchup = find<HTMLElement>('.detector-matchup');
    const label = edges.checked ? 'FOLO v2 + edges' : 'FOLO v2';
    const summary = document.createElement('span');
    summary.textContent = label + ' vs. YOLO26 ' + (yoloMode === 'e2e' ? 'end-to-end' : 'NMS');
    matchup.replaceChildren(summary);
    for (const [size, name] of [['n', 'Nano'], ['s', 'Small']]) {
      const points = (model: string) => plotRows.find((r) => r.model === model)!.scores[y].toFixed(2);
      const delta = difference(points('folo-' + size), points('yolo26' + size), 2);
      const pair = document.createElement('strong');
      pair.textContent = `${name} ${delta} ${score.value}`;
      matchup.append(pair);
    }
    const value = (r: Detector) => (column === 2 ? r.scores[y] : r.costs[x]);
    rows = plotRows.toSorted(
      (a, b) => (ascending ? 1 : -1) * (column === 0 ? a.model.localeCompare(b.model) : value(a) - value(b)),
    );
    const labels = ['Detector', cost.value, score.value];
    headers.forEach((header, i) => {
      header.textContent = labels[i];
      header.parentElement!.removeAttribute('aria-sort');
      if (i === column) header.parentElement!.setAttribute('aria-sort', ascending ? 'ascending' : 'descending');
    });
    body.replaceChildren(
      ...rows.map((r) => {
        const tr = document.createElement('tr');
        tr.dataset.model = r.model;
        const name = document.createElement('th');
        name.scope = 'row';
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = r.model.replace('yolo', 'YOLO');
        button.title = 'Use this detector as the reference';
        button.addEventListener('click', () => {
          baseline = baseline === r.model ? undefined : r.model;
          showDifferences();
        });
        button.addEventListener('focus', () => highlight(r.model));
        button.addEventListener('blur', () => highlight());
        name.append(button);
        const price = document.createElement('td'),
          result = document.createElement('td');
        price.textContent = r.costs[x].toFixed(x === 2 ? 3 : 2);
        result.textContent = r.scores[y].toFixed(2);
        tr.append(name, price, result);
        return tr;
      }),
    );
    showDifferences();
    find('figcaption span').textContent = [
      edges.checked ? 'FOLO edges on.' : 'FOLO edges off.',
      yoloMode === 'nms' ? 'YOLO26 uses NMS at IoU 0.70.' : 'YOLO26 uses its default end-to-end head.',
      scoreNotes[score.value],
      costNotes[x] ?? timingNotes,
    ].join(' ');
    status.textContent = [
      ...Array.from(matchup.children, (node) => node.textContent),
      `${score.value} by ${cost.value}. Sorted by ${labels[column]}, ${ascending ? 'ascending' : 'descending'}.`,
    ].join('. ');
  }
  for (const picker of [score, cost, head, edges]) picker.addEventListener('change', update);
  headers.forEach((header, i) =>
    header.addEventListener('click', () => {
      ascending = column === i ? !ascending : i !== 2;
      column = i;
      update();
    }),
  );
  // The row button is the keyboard-accessible equivalent of each plot mark.
  svg.addEventListener('click', (event) => {
    const model = (event.target as Element).closest<SVGGElement>('[data-model]')?.dataset.model;
    if (model)
      [...body.rows]
        .find((row) => row.dataset.model === model)
        ?.querySelector('button')
        ?.click();
  });
  save.addEventListener('click', () => downloadCsv(rows, data.metrics));
  find<HTMLButtonElement>('.detector-svg').addEventListener('click', () => {
    const svg = detectorFigure(
      card,
      plotRows,
      rows,
      cost.selectedIndex,
      score.selectedIndex,
      cost.value,
      score.value,
      decoding,
      baseline,
    );
    saveFile(svg, 'image/svg+xml', 'folo-models-v2.svg');
  });
  card.addEventListener('pointerover', (event) => {
    const target = event.target as Element;
    highlight(target.closest<HTMLElement>('[data-model]')?.dataset.model);
  });
  card.addEventListener('pointerleave', () => highlight());
  fallback.after(card);
  try {
    update();
    const resize = new ResizeObserver(draw);
    resize.observe(svg);
    fallback.classList.add('detector-fallback');
  } catch (error) {
    card.remove();
    throw error;
  }
}
