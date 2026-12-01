// Image, video, and webcam source lifecycle for Playground: URL resolution, file/drag/paste intake, and object-URL cleanup.
import { effect, onCleanup, signal, untrack, type Signal } from 'fw';
import { hub } from '$lib/api/index';
import type { Prediction } from '$lib/api/types';
import type { BrowserEngine } from '$lib/inference/browser';
import { toast } from '$lib/ui/toast';
import { droppedImages, takeImage } from './intake';
import { isVideoFile } from './media';
import { sourceImageKey, type Source } from './source';

export type Seg = 'file' | 'dataset' | 'video' | 'webcam';

export interface UseSourceInput {
  engine: BrowserEngine;
  hasModels: () => boolean;
  onResetState: () => void;
  onClearExtra: () => void;
  onDropVideo: (file: File) => void;
  onOpenVideo: () => void;
  onStartWebcam: () => void;
  onSwitchAwayFromMedia: () => void;
  onClearBatch?: () => void;
  onLoadBatch?: (files: File[]) => void;
  onResetForBatchFrame?: (cached: Prediction | null, frameKey: string | null) => void;
  openFilePicker: () => void;
  pickerOpen: Signal<boolean>;
}

export function usePlaygroundSource(input: UseSourceInput) {
  const source = signal<Source | null>(null);
  const src = signal<string | null>(null);
  const seg = signal<Seg>('file');
  const dragging = signal(false);
  const imageError = signal(false);
  const imageRetry = signal(0);

  effect(() => {
    const s = source.get();
    const retry = imageRetry.get();
    untrack(() => imageError.set(false));
    if (!s) return src.set(null);
    if (s.kind === 'file') return src.set(s.url);
    let live = true;
    src.set(null);
    hub.api.imageUrl(s.ds.id, s.img.id).then(
      (u) => { if (live) src.set(retry > 0 && !/^(blob|data):/.test(u) ? `${u}${u.includes('?') ? '&' : '?'}retry=${retry}` : u); },
      () => { if (live) imageError.set(true); },
    );
    return () => { live = false; };
  });

  let decodeSeq = 0;
  let destroyed = false;
  const choose = () => { const seq = ++decodeSeq; return () => seq === decodeSeq && !destroyed; };
  const revokeOwned = (s: Source | null) => { if (s?.kind === 'file' && !s.sharedUrl) URL.revokeObjectURL(s.url); };

  function replaceSource(next: Source | null, nextSeg: Seg, opts: { leaveMedia?: boolean; clearExtra?: boolean } = {}) {
    decodeSeq++;
    toast.clear('image');
    input.onClearBatch?.();
    if (opts.leaveMedia) input.onSwitchAwayFromMedia();
    revokeOwned(source.peek());
    input.engine.clearImageCache();
    source.set(next);
    imageRetry.set(0);
    seg.set(nextSeg);
    input.onResetState();
    if (opts.clearExtra) input.onClearExtra();
  }

  const setSource = (s: Source) => replaceSource(s, s.kind, { leaveMedia: true });
  const prepareMediaSource = (segKind: 'video' | 'webcam') => replaceSource(null, segKind);
  const clear = () => replaceSource(null, 'file', { leaveMedia: true, clearExtra: true });

  function setBatchFrame(s: Extract<Source, { kind: 'file' }>, cached: Prediction | null, bumpChoice = true) {
    if (bumpChoice) decodeSeq++;
    toast.clear('image');
    revokeOwned(source.peek());
    source.set(s);
    imageRetry.set(0);
    seg.set('file');
    input.onResetForBatchFrame?.(cached, cached ? sourceImageKey(s) : null);
  }

  function setLiveFrame(blob: Blob, name: string, width: number, height: number, segKind: 'video' | 'webcam') {
    toast.clear('image');
    revokeOwned(source.peek());
    source.set({ kind: 'file', file: blob, name, url: URL.createObjectURL(blob), width, height });
    imageRetry.set(0);
    seg.set(segKind);
  }

  async function setFile(file: File | Blob, name = file instanceof File ? file.name : 'pasted image') {
    if (file instanceof File && isVideoFile(file)) return input.onDropVideo(file);
    const live = choose();
    const t = await takeImage(file, name);
    if (!live()) return;
    if ('error' in t) return void toast.error(new Error(t.error), 'Unsupported image', { key: 'image' });
    setSource({ kind: 'file', file: t.file, name, url: URL.createObjectURL(t.file), width: t.width, height: t.height });
  }

  function setFiles(files: readonly File[]) {
    if (!files.length) return;
    if (files.length === 1) return void setFile(files[0]!);
    const imageCandidates = files.filter((f) => !isVideoFile(f) && (!f.type || f.type.startsWith('image/')));
    if (!imageCandidates.length) {
      const videoFile = files.find(isVideoFile);
      if (videoFile) return input.onDropVideo(videoFile);
      const [first] = droppedImages(files);
      if (first) void setFile(first);
      return;
    }
    if (imageCandidates.length >= 2 && input.onLoadBatch) return input.onLoadBatch(imageCandidates);
    void setFile(imageCandidates[0]!);
  }

  onCleanup(() => { destroyed = true; decodeSeq++; revokeOwned(source.peek()); });

  return {
    source,
    src,
    seg,
    dragging,
    imageError,
    retryImage: () => imageRetry.set((n) => n + 1),
    choose,
    setSource,
    setBatchFrame,
    prepareMediaSource,
    setLiveFrame,
    setFile,
    setFiles,
    clear,
    onSeg: (v: Seg, activeMedia: 'none' | 'video' | 'webcam' = 'none') => {
      if (v === 'webcam') { seg.set('webcam'); return input.onStartWebcam(); }
      if (v === 'file') input.openFilePicker();
      else if (v === 'dataset') input.pickerOpen.set(true);
      else input.onOpenVideo();
      seg.set(activeMedia !== 'none' ? activeMedia : (source.peek()?.kind ?? 'file'));
    },
    onpaste: (e: ClipboardEvent) => {
      if (document.querySelector('dialog[open]') || !input.hasModels()) return;
      const item = [...(e.clipboardData?.items ?? [])].find((i) => i.kind === 'file' && i.type.startsWith('image/'));
      const file = item?.getAsFile() ?? [...(e.clipboardData?.files ?? [])].find((f) => f.type.startsWith('image/'));
      if (!file) return;
      e.preventDefault();
      void setFile(file, 'pasted image');
    },
    ondrop: (e: DragEvent) => { e.preventDefault(); dragging.set(false); setFiles([...(e.dataTransfer?.files ?? [])]); },
    ondragover: (e: DragEvent) => {
      if (!e.dataTransfer?.types.includes('Files')) return;
      e.preventDefault();
      e.dataTransfer.dropEffect = 'copy';
      dragging.set(true);
    },
    ondragleave: (e: DragEvent) => {
      const next = e.relatedTarget as Node | null;
      if (!next || !(e.currentTarget as HTMLElement).contains(next)) dragging.set(false);
    },
    isDestroyed: () => destroyed,
  };
}
