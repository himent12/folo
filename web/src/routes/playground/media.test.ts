import { describe, expect, it, vi } from 'vitest';
import {
  clampMediaTime,
  createFpsTracker,
  createFrameThrottle,
  DEFAULT_FRAME_STEP_SEC,
  describeCameraError,
  formatMediaTime,
  frameIndexAt,
  isVideoFile,
  stepFrameTime,
  stopMediaStream,
  totalFramesFor,
  videoFrameName,
} from './media';

describe('Playground media helpers', () => {
  it('detects local video files, clamps/steps/formats timestamps, and maps frame indices', () => {
    for (const [f, ok] of [
      [{ name: 'clip.mp4', type: 'video/mp4' }, true],
      [{ name: 'clip.webm', type: '' }, true],
      [{ name: 'clip.MOV', type: '' }, true],
      [{ name: 'photo.jpg', type: 'image/jpeg' }, false],
      [{ name: 'weights.folo', type: '' }, false],
    ] as const) {
      expect(isVideoFile(f)).toBe(ok);
    }

    expect([clampMediaTime(-2, 10), clampMediaTime(15, 10), clampMediaTime(NaN, 10), clampMediaTime(3, NaN)]).toEqual([0, 10, 0, 0]);

    const next = stepFrameTime(1.0, 1, 10, DEFAULT_FRAME_STEP_SEC);
    expect(next).toBeGreaterThan(1.033);
    expect(next).toBeLessThan(1.04);
    expect(stepFrameTime(0.01, -1, 10, DEFAULT_FRAME_STEP_SEC)).toBe(0);
    expect(frameIndexAt(0.033, DEFAULT_FRAME_STEP_SEC, 300)).toBe(2);
    const from33ms = stepFrameTime(0.033, 1, 10, DEFAULT_FRAME_STEP_SEC);
    expect(from33ms).toBeGreaterThan(0.067);
    expect(from33ms).toBeLessThan(0.075);
    expect(stepFrameTime(0.033, -1, 10, DEFAULT_FRAME_STEP_SEC)).toBe(0);
    expect(stepFrameTime(9.99, 1, 10, DEFAULT_FRAME_STEP_SEC)).toBe(9.99);

    const f1 = stepFrameTime(0, 1, 1.1, 0.1);
    expect(f1).toBeCloseTo(0.102, 3);
    expect(stepFrameTime(f1, 1, 1.1, 0.1)).toBeCloseTo(0.202, 3);
    expect(stepFrameTime(0.165, -1, 1.1, 0.1)).toBe(0);
    expect(stepFrameTime(1.1, -1, 1.1, 0.1)).toBeCloseTo(0.902, 3);

    expect([0, 65.34, -5, NaN].map(formatMediaTime)).toEqual(['0:00.0', '1:05.3', '0:00.0', '0:00.0']);
    expect([frameIndexAt(0, 0.1), frameIndexAt(0.25, 0.1), frameIndexAt(1.1, 0.1, 11)]).toEqual([1, 3, 11]);
    expect([totalFramesFor(3, 0.1), totalFramesFor(1.1, 0.1), totalFramesFor(0)]).toEqual([30, 11, 0]);
    expect(videoFrameName('traffic.mp4', 4.25)).toBe('traffic@4.25s.jpg');
    expect(videoFrameName('clip', -1)).toBe('clip@0.00s.jpg');
  });

  it('coalesces rapid scrub events and enforces single-flight frame dispatch without stale queues', () => {
    vi.useFakeTimers();
    try {
      let now = 1000;
      const fired: number[] = [];
      const throttle = createFrameThrottle({
        minIntervalMs: 120,
        now: () => now,
        onTrigger: () => {
          fired.push(now);
          throttle.beginFlight();
        },
      });

      throttle.schedule(false);
      expect(fired).toEqual([1000]);
      expect(throttle.inFlight()).toBe(true);

      for (let i = 0; i < 10; i++) {
        now += 10;
        throttle.schedule(false);
      }
      expect(fired).toEqual([1000]);

      now = 1050;
      throttle.endFlight();
      expect(fired).toEqual([1000]);

      now = 1120;
      vi.advanceTimersByTime(70);
      expect(fired).toEqual([1000, 1120]);

      throttle.schedule(false);
      throttle.cancel();
      expect(throttle.inFlight()).toBe(false);
      now = 1500;
      vi.advanceTimersByTime(500);
      expect(fired).toEqual([1000, 1120]);
    } finally {
      vi.useRealTimers();
    }
  });

  it('tracks rolling FPS without inflating the first frame, stops MediaStream tracks, and maps camera errors', () => {
    const tracker = createFpsTracker(4);
    expect(tracker.snapshot()).toEqual({ fps: 0, latencyMs: 0 });
    expect(tracker.record(6, 1000)).toEqual({ fps: 0, latencyMs: 6 });
    expect(tracker.record(6, 1050)).toEqual({ fps: 20, latencyMs: 6 });
    tracker.reset();
    expect(tracker.record(6, 1000)).toEqual({ fps: 0, latencyMs: 6 });
    expect(tracker.record(6, 1000)).toEqual({ fps: 0, latencyMs: 6 });
    tracker.reset();
    expect(tracker.record(50, 1000)).toEqual({ fps: 0, latencyMs: 50 });
    expect(tracker.record(40, 1100)).toEqual({ fps: 10, latencyMs: 45 });
    expect(tracker.record(60, 1200)).toEqual({ fps: 10, latencyMs: 50 });
    tracker.reset();
    expect(tracker.snapshot()).toEqual({ fps: 0, latencyMs: 0 });

    const stopA = vi.fn();
    const stopB = vi.fn(() => {
      throw new Error('already ended');
    });
    stopMediaStream({ getTracks: () => [{ stop: stopA }, { stop: stopB }] } as unknown as MediaStream);
    expect(stopA).toHaveBeenCalledTimes(1);
    expect(stopB).toHaveBeenCalledTimes(1);
    expect(() => stopMediaStream(null)).not.toThrow();

    expect(describeCameraError(null)).toContain('unavailable');
    for (const [name, msg] of [
      ['NotAllowedError', 'permission was denied'],
      ['NotFoundError', 'No camera was found'],
      ['NotReadableError', 'already in use'],
    ] as const) {
      expect(describeCameraError(Object.assign(new Error(name), { name }))).toContain(msg);
    }
  });
});
