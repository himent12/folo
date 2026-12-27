import { image, type MockDatasetSpec } from './datasets';
import { renderImage } from './render';

/** A deterministic image in a demo dataset, rendered at a bounded size. */
export interface Thumbnail { spec: MockDatasetSpec; index: number; thumb: number }
interface Job {
  request: Thumbnail;
  wanted: () => boolean;
  onDrop?: () => void;
  resolve: (result: Blob) => void;
  reject: (reason: unknown) => void;
}

const paint = ({ spec, index, thumb }: Thumbnail) => renderImage(spec, image(spec, index), index, thumb);
const start = () => new Worker(new URL('./thumbnailWorker.ts', import.meta.url), { type: 'module' });

/** Keep demo thumbnail painting off the UI thread and skip tiles that have scrolled away. */
export class ThumbnailPool {
  #queue: Job[] = [];
  #idle: Worker[] = [];
  #busy = 0;
  #timer?: ReturnType<typeof setTimeout>;
  #disabled = false;

  constructor(
    private readonly create: (() => Worker) | null = typeof Worker !== 'undefined' && typeof OffscreenCanvas !== 'undefined' ? start : null,
    private readonly limit = typeof navigator !== 'undefined' && navigator.hardwareConcurrency > 2 ? 2 : 1,
  ) {}

  render(request: Thumbnail, wanted: () => boolean, onDrop?: () => void): Promise<Blob> {
    if (!this.create || this.#disabled) return paint(request);
    return new Promise((resolve, reject) => {
      this.#queue.push({ request, wanted, onDrop, resolve, reject });
      this.#pump();
    });
  }

  #pump() {
    clearTimeout(this.#timer);
    while (this.#busy < this.limit && this.#queue.length) {
      const job = this.#queue.shift()!;
      if (!job.wanted()) {
        job.onDrop?.();
        job.reject(new DOMException('Tile left the grid', 'AbortError'));
        continue;
      }
      this.#busy++;
      this.#run(job.request).then(job.resolve, job.reject).finally(() => {
        this.#busy--;
        this.#pump();
      });
    }
    if (!this.#busy && this.#idle.length) this.#timer = setTimeout(() => this.#stopIdle(), 15_000);
  }

  #stopIdle() {
    for (const worker of this.#idle.splice(0)) worker.terminate();
  }

  async #run(request: Thumbnail): Promise<Blob> {
    if (!this.create || this.#disabled) return paint(request);
    let worker: Worker | undefined;
    try {
      worker = this.#idle.pop() ?? this.create();
      const blob = await renderInWorker(worker, request);
      if (this.#disabled) worker.terminate();
      else this.#idle.push(worker);
      return blob;
    } catch {
      // Worker creation can be blocked or a browser may lack canvas encoding in workers.
      worker?.terminate();
      this.#disabled = true;
      this.#stopIdle();
      return paint(request);
    }
  }
}

async function renderInWorker(worker: Worker, request: Thumbnail) {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await new Promise<Blob>((resolve, reject) => {
      timer = setTimeout(reject, 15_000);
      worker.onmessage = ({ data }) => data instanceof Blob ? resolve(data) : reject();
      worker.onerror = (event) => { event.preventDefault(); reject(); };
      worker.onmessageerror = () => reject();
      worker.postMessage(request);
    });
  } finally {
    clearTimeout(timer);
    worker.onmessage = worker.onerror = worker.onmessageerror = null;
  }
}
