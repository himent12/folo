/** Feature detection for server-side agent labeling (`agent_labeling` / 501) and its `Unsupported` empty state. */
import ArrowLeft from '$icons/arrow-left';
import Tags from '$icons/tags';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { hasFeature } from '$lib/api/queue';
import type { SystemInfo } from '$lib/api/types';
import { LABEL_FEATURE } from '$lib/label';
import { href } from '$lib/router';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import Panel from '$lib/ui/Panel';

export const cannotLabel = (system: SystemInfo | undefined, error?: unknown): boolean =>
  (error instanceof ApiError && error.status === 501 && error.code === 'not_implemented') || (!!system && !hasFeature(system, LABEL_FEATURE));

export const labelUnavailable = (system: SystemInfo | undefined, error?: unknown): boolean =>
  hub.lacks(LABEL_FEATURE) || cannotLabel(system, error);

export function Unsupported() {
  return (
    <Panel pad="none">
      <EmptyState
        icon={Tags}
        title="This server cannot label images"
        description="Labeling asks Claude Code, Codex or Antigravity on the server's machine, so it needs a current `folo serve` started without `--mock`."
        actions={() => <Button icon={ArrowLeft} href={href('/datasets')}>All datasets</Button>}
      />
    </Panel>
  );
}
