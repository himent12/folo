// Error screens for route chunk load failures (Retry, or Reload on eval error / updated Studio),
// demo module eval failures (DemoError), and synchronous screen render crashes (ScreenCrash).
import RotateCw from '$icons/rotate-cw';
import { computed, effect, signal, type Component } from 'fw';
import { isChunkEvalError } from '$lib/chunkError';
import { router, section, type RouteName } from '$lib/router';
import { setCrumbs } from '$lib/shell/crumbs';
import { mainNav, settingsNav } from '$lib/shell/nav';
import Page from '$lib/shell/Page';
import Button from '$lib/ui/Button';
import ErrorState from '$lib/ui/ErrorState';
import type { ScreenName, Screens } from './routes';

const ALL_NAV = [...mainNav, settingsNav];
const toError = (e: unknown) => (e instanceof Error ? e : new Error(String(e)));

function useSectionNav(getName: () => RouteName = () => router.route.name) {
  const nav = computed(() => ALL_NAV.find((n) => n.id === section(getName())));
  effect(() => {
    const n = nav.get();
    setCrumbs(n ? { label: n.label, path: n.path } : { label: 'Error' });
  });
  return nav;
}

const ReloadButton: Component<Record<string, never>> = () => (
  <Button size="sm" variant="primary" icon={RotateCw} onclick={() => location.reload()}>
    Reload
  </Button>
);

/** Removes `?mock` and `?scenario` from a Studio URL while keeping the path, other query params, and hash route. */
export function leaveDemoUrl(currentHref: string): string {
  const to = new URL(currentHref);
  to.searchParams.delete('mock');
  to.searchParams.delete('scenario');
  return to.href;
}

/** Shown when the built-in demo (`?mock=1`) chunk threw while evaluating (reload or leave demo mode). */
export function DemoError(props: { error: unknown }) {
  const nav = useSectionNav();
  return (
    <Page title={nav.get()?.label ?? 'FOLO Studio'}>
      <ErrorState
        error={toError(props.error)}
        title="Could not load demo data"
        hint="The built-in demo module failed to start. Reload the page to try again, or leave demo data to connect to a server."
        actions={
          <>
            <ReloadButton />
            <Button size="sm" onclick={() => location.assign(leaveDemoUrl(location.href))}>
              Leave demo data
            </Button>
          </>
        }
      />
    </Page>
  );
}

/** Shown when a route's screen threw synchronously while being created. */
export function ScreenCrash(props: { error: unknown }) {
  const nav = useSectionNav();
  return (
    <Page title={nav.get()?.label ?? 'FOLO Studio'}>
      <ErrorState
        error={toError(props.error)}
        title="This page could not be shown"
        hint="Reload the page. If it happens again, the error below says what went wrong."
        actions={<ReloadButton />}
      />
    </Page>
  );
}

/** The entry script of a built Studio's index.html (`<script type="module" … src="/assets/index-….js">`), or null. */
export function entryScript(html: string): string | null {
  const tag = /<script\b[^>]*\btype="module"[^>]*>/.exec(html)?.[0];
  return tag ? (/\bsrc="([^"]+)"/.exec(tag)?.[1] ?? null) : null;
}

/** Whether the server now serves another build of Studio than this page's (index.html names a different entry script). */
export async function studioReplaced(): Promise<boolean> {
  const mine = document.querySelector('script[type="module"][src]')?.getAttribute('src') ?? null;
  if (!mine) return false;
  try {
    const res = await fetch(location.pathname, { cache: 'no-store' });
    const theirs = res.ok ? entryScript(await res.text()) : null;
    return theirs !== null && theirs !== mine;
  } catch {
    return false;
  }
}

export default function ScreenError(props: { screens: Screens }) {
  const name = computed(() => router.route.name as ScreenName);
  const nav = useSectionNav(() => name.get());
  const failure = computed(() => props.screens.failure(name.get()));
  const evalFailed = computed(() => {
    const f = failure.get();
    return f ? isChunkEvalError(f.error) : false;
  });
  const replaced = signal(false);

  effect(() => {
    if (!failure.get() || replaced.peek()) return;
    void studioReplaced().then((v) => v && replaced.set(true));
  });

  return (
    <Page title={nav.get()?.label ?? 'FOLO Studio'}>
      {replaced.get() ? (
        <ErrorState
          error={new Error('This page runs an older version of Studio than the one the server now serves.')}
          title="Studio was updated"
          hint="Reload the page to use the new version."
          actions={<ReloadButton />}
        />
      ) : evalFailed.get() ? (
        <ErrorState
          error={failure.get()?.error}
          title="This screen could not be loaded"
          hint="The screen's module failed to start. Reload the page to try again."
          actions={<ReloadButton />}
        />
      ) : (
        <ErrorState
          error={failure.get()?.error}
          title="Could not load this screen"
          hint="Check the connection to the FOLO server, then retry."
          retry={() => void props.screens.preload(name.get()).catch(() => {})}
        />
      )}
    </Page>
  );
}
