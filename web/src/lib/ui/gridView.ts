// Persisted image-grid display preferences (`boxes` overlay toggle and thumbnail `density`).
import { signal } from 'fw';
import { readStorage, writeStorage } from './internal';

type Density = 's' | 'm' | 'l';
const BOXES = 'folo.datasets.boxes';
const DENSITY = 'folo.datasets.density';

class GridView {
  #boxes = signal(readStorage(BOXES) !== 'off');
  #density = signal<Density>(((d) => (d === 's' || d === 'l' ? d : 'm'))(readStorage(DENSITY)));

  get boxes() { return this.#boxes.get(); }
  set boxes(on: boolean) { this.#boxes.set(on); writeStorage(BOXES, on ? 'on' : 'off'); }
  get density() { return this.#density.get(); }
  set density(d: Density) { this.#density.set(d); writeStorage(DENSITY, d); }
}

export const gridView = new GridView();
