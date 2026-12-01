// Feature detection for server-side agent labeling (`agent_labeling` or 501 not_implemented).
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { hasFeature } from '$lib/api/queue';
import type { SystemInfo } from '$lib/api/types';
import { LABEL_FEATURE } from '$lib/label';

export const cannotLabel = (system: SystemInfo | undefined, error?: unknown): boolean =>
  (error instanceof ApiError && error.status === 501 && error.code === 'not_implemented') || (!!system && !hasFeature(system, LABEL_FEATURE));

export const labelUnavailable = (system: SystemInfo | undefined, error?: unknown): boolean =>
  hub.lacks(LABEL_FEATURE) || cannotLabel(system, error);
