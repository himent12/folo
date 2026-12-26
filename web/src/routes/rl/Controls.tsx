// Controls shared by RL Studio steps, the run monitor and saved policies.
import Download from '$icons/download';
import Sparkles from '$icons/sparkles';
import { computed, css, Index, signal } from 'fw';
import { hub } from '$lib/api/index';
import type { Resource } from '$lib/api/resource';
import { classColor } from '$lib/design/tokens';
import { href } from '$lib/router';
import Button from '$lib/ui/Button';
import Gate from '$lib/ui/Gate';
import Skeleton from '$lib/ui/Skeleton';
import type { IconType } from '$lib/ui/types';

export function ContinuePolicy(props: { id: string; onContinue?: (id: string) => void }) {
  return (
    <Button
      size="sm"
      variant="primary"
      icon={Sparkles}
      href={href(`/rl?base=${encodeURIComponent(`omni-rl:${props.id}`)}`)}
      onclick={props.onContinue ? (e) => { e.preventDefault(); props.onContinue!(props.id); } : undefined}
    >
      Continue RL
    </Button>
  );
}

export function DownloadPolicy(props: { id: string; name?: string }) {
  const download = {
    size: 'sm' as const,
    icon: Download,
    get disabled() { return hub.mode === 'mock'; },
    get href() { return hub.mode === 'mock' ? undefined : hub.api.rlPolicyWeightsUrl(props.id); },
  };
  // Button uses the absence of children to size its icon-only variant.
  return props.name !== undefined ? (
    <Button {...download} variant="ghost" aria-label={`Download ${props.name} weights`}
      title={hub.mode === 'mock' ? 'Binary weights download requires a live server.' : 'Download .folo'} />
  ) : (
    <Button {...download} variant="secondary"
      title={hub.mode === 'mock' ? 'Binary policy download requires a live server.' : 'Download trained policy.folo'}>
      Download policy.folo
    </Button>
  );
}

/** Keep one submission in flight per form. A retired generation can still populate the gallery. */
export function formRequest() {
  const busy = signal(false);
  const error = signal<unknown>(null);
  async function submit<T>(request: () => Promise<T>, success: (result: T) => void, current = () => true) {
    if (busy.peek()) return;
    busy.set(true);
    error.set(null);
    try {
      success(await request());
    } catch (err) {
      if (current()) error.set(err);
    } finally {
      if (current()) busy.set(false);
    }
  }
  return { busy, error, submit };
}

export function SubmitAction(props: {
  icon: IconType;
  reason: string | null;
  busy: boolean;
  submit: () => void;
  label: string;
}) {
  return (
    <div class="submit">
      <Gate reason={props.reason}>
        {(why) => (
          <Button variant="primary" icon={props.icon} loading={props.busy} disabled={!!why()}
            aria-describedby={why()} onclick={props.submit}>
            {props.label}
          </Button>
        )}
      </Gate>
      {props.reason ? <span class="gate-why">{props.reason}</span> : null}
    </div>
  );
}

/** Filter the current card list without discarding a selection outside the active filter. */
export function cardList<T, Filter extends string>(source: Resource<T[]>, group: (item: T) => string) {
  const filter = signal<Filter | 'all'>('all');
  const items = computed(() => source.data ?? []);
  const visible = computed(() => {
    const selected = filter.get();
    return selected === 'all' ? items.get() : items.get().filter((item) => group(item) === selected);
  });
  return { filter, items, visible, retry: () => source.refresh() };
}

export function CardSkeletons(props: { height: string }) {
  return <>{Array.from({ length: 3 }, () => <Skeleton h={props.height} r="var(--radius-md)" />)}</>;
}

export function CardClasses(props: { classes: string[]; label: string; showMore?: boolean }) {
  return (
    <>
      {props.classes.length ? (
        <ul class="chips" aria-label={props.label}>
          <Index each={props.classes.slice(0, 5)}>
            {(name, i) => (
              <li class="chip">
                <span class="sw" style:background={classColor(i)}></span>
                <span>{name()}</span>
              </li>
            )}
          </Index>
          {props.showMore && props.classes.length > 5 ? <li class="chip more">{`+${props.classes.length - 5}`}</li> : null}
        </ul>
      ) : null}
    </>
  );
}

css`
  .submit { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-3); }
  .gate-why { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .chips { display: flex; flex-wrap: wrap; gap: var(--space-1); }
  .chip { display: inline-flex; align-items: center; gap: 4px; min-height: 20px; overflow-wrap: anywhere; padding: 0 var(--space-1-5); border-radius: var(--radius-sm); background: var(--bg-active); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .chip.more { color: var(--text-tertiary); }
  .sw { width: 6px; height: 6px; border-radius: 2px; flex-shrink: 0; }
`;
