// Dataset or labeling-job image resolved through the API with skeleton loading, boxes after load, and auto/manual retry.
import ImageOff from '$icons/image-off';
import { computed, css, effect, onCleanup, signal, splitProps, untrack } from 'fw';
import { hub } from '$lib/api/index';
import Skeleton from '$lib/ui/Skeleton';
import DetectionView, { type DetectionViewProps, type ViewBox } from './DetectionView';

export interface DatasetImageProps extends Omit<DetectionViewProps, 'src' | 'trails' | 'truthOnly' | 'keepPrevious' | 'onload'> {
  /** Changes after decode and whenever this image is replaced, retried or fails. */
  onready?: (id: string, ready: boolean) => void;
  /** Move keyboard focus before the standalone retry button is removed. */
  onretryfocus?: () => void;
  datasetId?: string; jobId?: string; imageId: string; rev?: number; thumb?: number;
}

const NO_BOXES: ViewBox[] = [];

export default function DatasetImage(props: DatasetImageProps) {
  const [, rest] = splitProps(props, ['datasetId', 'jobId', 'imageId', 'rev', 'thumb', 'boxes', 'truth', 'onready', 'onretryfocus']);
  const src = signal<string | null>(null), phase = signal<'loading' | 'ready' | 'error'>('loading'), attempt = signal(0), el = signal<HTMLElement>();
  const host = computed(() => el.get()?.parentElement?.closest<HTMLElement>('button, a[href]') ?? null);
  const nested = computed(() => !!host.get());

  effect(() => {
    const h = host.get();
    if (!h || phase.get() !== 'error') return;
    h.addEventListener('click', retry, { capture: true });
    const label = h.getAttribute('aria-label');
    if (label !== null) h.setAttribute('aria-label', `${label}: image unavailable, activate to retry`);
    return () => { h.removeEventListener('click', retry, { capture: true }); if (label !== null) h.setAttribute('aria-label', label); };
  });

  let since = 0, back = untrack(() => hub.back), rechecked = false, gone = false;
  onCleanup(() => (gone = true));
  function setPhase(next: 'loading' | 'ready' | 'error') {
    phase.set(next);
    if (props.onready) untrack(() => props.onready?.(props.imageId, next === 'ready'));
  }
  const failed = () => { if (untrack(() => hub.back) !== since) attempt.set((a) => a + 1); else setPhase('error'); };

  effect(() => {
    void attempt.get();
    let live = true;
    since = untrack(() => hub.back);
    src.set(null); setPhase('loading');
    const { jobId, imageId, thumb, rev } = props;
    (jobId ? hub.api.labelImageUrl(jobId, imageId, thumb) : hub.api.imageUrl(props.datasetId ?? '', imageId, thumb)).then(
      (u: string) => { if (live) src.set(rev && !/^(blob|data):/.test(u) ? `${u}${u.includes('?') ? '&' : '?'}rev=${rev}` : u); },
      () => { if (live) failed(); },
    );
    return () => { live = false; };
  });

  effect(() => {
    const now = hub.back;
    if (now === back) return;
    back = now;
    if (untrack(() => phase.get()) === 'error') attempt.set((a) => a + 1);
  });

  function imageFailed() {
    const at = untrack(() => attempt.get()), once = !rechecked;
    rechecked = true;
    void hub.suspect().then((up) => { if (up && once && !gone && untrack(() => attempt.get()) === at && untrack(() => phase.get()) === 'error') attempt.set((a) => a + 1); });
    failed();
  }

  function retry(e: Event) {
    e.stopPropagation(); e.preventDefault();
    if (!nested.peek() && e.currentTarget === document.activeElement) props.onretryfocus?.();
    rechecked = false;
    attempt.set((a) => a + 1);
  }

  return (
    <div class="dsimg" ref={el} aria-busy={phase.get() === 'loading'}>
      <DetectionView
        src={phase.get() === 'error' ? null : src.get()}
        boxes={phase.get() === 'ready' ? (props.boxes ?? NO_BOXES) : NO_BOXES}
        truth={phase.get() === 'ready' ? (props.truth ?? NO_BOXES) : NO_BOXES}
        onload={(ok) => { if (ok) ((rechecked = false), setPhase('ready')); else imageFailed(); }}
        {...(rest as Omit<DetectionViewProps, 'src'>)}
      />
      {phase.get() === 'loading' ? <span class="cover"><Skeleton w="100%" h="100%" r="0" image /></span>
        : phase.get() === 'error' ? (
          <span class="cover failed">
            <ImageOff size={16} strokeWidth={1.75} aria-hidden="true" />
            <span class="msg">Image unavailable</span>
            {nested.get() ? <span class="retry">Retry</span> : <button type="button" class="retry" onclickcapture={retry} onkeydowncapture={(e) => e.stopPropagation()}>Retry</button>}
          </span>
        ) : null}
    </div>
  );
}

css`
  .dsimg { position: relative; width: 100%; height: 100%; }
  .cover { position: absolute; inset: 0; display: flex; }
  .cover > :global(.sk) { flex: 1; }
  .failed { flex-direction: column; align-items: center; justify-content: center; gap: var(--space-1); padding: var(--space-2); background: var(--bg-inset); color: var(--text-tertiary); text-align: center; }
  .msg { font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .retry { display: inline-flex; align-items: center; height: var(--control-sm); padding: 0 var(--space-2); border-radius: var(--radius-sm); font-size: var(--type-sm-size); font-weight: var(--weight-medium); color: var(--text-primary); text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; cursor: pointer; }
  .retry:hover { background: var(--bg-hover); text-decoration-color: currentColor; }
  @media (pointer: coarse) { button.retry { min-height: 44px; } }
`;
