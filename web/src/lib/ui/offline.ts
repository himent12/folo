// Server connection error predicates and offline disabled reason (`ui/Gate`, `ui/ErrorState`).
import { ApiError } from '$lib/api/client';

export const isOffline = (error: unknown): boolean => error instanceof ApiError && error.code === 'network';
export const isConnectRefused = (error: unknown): boolean => error instanceof ApiError && error.code === 'connect_refused';
export const isDisconnected = (error: unknown): boolean => isOffline(error) || isConnectRefused(error);
export const OFFLINE_REASON = 'Server offline';
