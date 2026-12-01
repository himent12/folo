// Detects whether the connected server supports vision benchmarks (`vision_bench` feature or 501).
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { hasFeature } from '$lib/api/queue';
import type { SystemInfo } from '$lib/api/types';
import { BENCH_FEATURE } from '$lib/bench/rules';

export const cannotBench = (system: SystemInfo | undefined, error?: unknown): boolean =>
  (error instanceof ApiError && error.status === 501 && error.code === 'not_implemented') || (!!system && !hasFeature(system, BENCH_FEATURE));

export const benchUnavailable = (system: SystemInfo | undefined, error?: unknown): boolean =>
  hub.lacks(BENCH_FEATURE) || cannotBench(system, error);
