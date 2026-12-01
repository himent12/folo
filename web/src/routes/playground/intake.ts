// Image file intake for Playground: validates JPEG/PNG/BMP/WebP by magic bytes and converts other browser-decodable formats to PNG.
export const FORMATS = 'JPEG, PNG, BMP or WebP';
export type Taken = { file: Blob; name: string; width: number; height: number; converted: boolean } | { error: string };

/** True when `head` (a file's first bytes) starts a JPEG, PNG, BMP or WebP file. Exported for tests. */
export function serverReads(head: Uint8Array): boolean {
  const at = (i: number, ...b: number[]) => b.every((x, k) => head[i + k] === x);
  return at(0, 0xff, 0xd8, 0xff) || at(0, 0x89, 0x50, 0x4e, 0x47) || at(0, 0x42, 0x4d) || (at(0, 0x52, 0x49, 0x46, 0x46) && at(8, 0x57, 0x45, 0x42, 0x50));
}

async function toPng(bmp: ImageBitmap): Promise<Blob> {
  const canvas = document.createElement('canvas');
  canvas.width = bmp.width;
  canvas.height = bmp.height;
  canvas.getContext('2d')!.drawImage(bmp, 0, 0);
  return new Promise((resolve, reject) => canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('PNG encoding failed'))), 'image/png'));
}

/** Reads `file` for the Playground: its size, and the bytes to send (a PNG when the server cannot read the original). */
export async function takeImage(file: Blob, name: string): Promise<Taken> {
  if (file.type && !file.type.startsWith('image/')) return { error: `${name} is not an image. Use a ${FORMATS} file.` };
  let bmp: ImageBitmap;
  try {
    bmp = await createImageBitmap(file);
  } catch {
    const head = new Uint8Array(await file.slice(0, 12).arrayBuffer().catch(() => new ArrayBuffer(0)));
    return {
      error: serverReads(head)
        ? `${name} could not be decoded: the file may be truncated or damaged.`
        : `${name} could not be opened as an image. Use a ${FORMATS} file.`,
    };
  }
  try {
    const head = new Uint8Array(await file.slice(0, 12).arrayBuffer());
    const { width, height } = bmp;
    if (serverReads(head)) return { file, name, width, height, converted: false };
    return { file: await toPng(bmp), name, width, height, converted: true };
  } catch {
    return { error: `${name} could not be converted for the server. Use a ${FORMATS} file.` };
  } finally {
    bmp.close();
  }
}

/** The image files of a drop in order (keeps the first non-image when no image is present so the error is shown). */
export function droppedImages(files: FileList | readonly File[] | undefined): File[] {
  const all = [...(files ?? [])];
  const images = all.filter((f) => !f.type || f.type.startsWith('image/'));
  return images.length ? images : all.slice(0, 1);
}
