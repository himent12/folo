// One request per worker at a time. Only the encoded JPEG crosses back to the UI.
import { image } from './datasets';
import { renderImage } from './render';
import type { Thumbnail } from './thumbnails';

self.onmessage = async ({ data: { spec, index, thumb } }: MessageEvent<Thumbnail>) => {
  try {
    self.postMessage(await renderImage(spec, image(spec, index), index, thumb));
  } catch {
    self.postMessage(null);
  }
};
