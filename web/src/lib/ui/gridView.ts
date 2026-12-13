// Persisted image-grid display preferences (`boxes` overlay toggle and thumbnail `density`).
import { signal } from 'fw';
import { readStorage, writeStorage } from './internal';

type Density = 's' | 'm' | 'l';
const BOXES = 'folo.datasets.boxes', DENSITY = 'folo.datasets.density';
const boxes = signal(readStorage(BOXES) !== 'off');
const density = signal<Density>(((d) => (d === 's' || d === 'l' ? d : 'm'))(readStorage(DENSITY)));

export const gridView = {
  get boxes() { return boxes.get(); },
  set boxes(on: boolean) { boxes.set(on); writeStorage(BOXES, on ? 'on' : 'off'); },
  get density() { return density.get(); },
  set density(d: Density) { density.set(d); writeStorage(DENSITY, d); },
};
