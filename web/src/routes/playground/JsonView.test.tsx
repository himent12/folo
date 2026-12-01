// @vitest-environment happy-dom
import { flush, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import JsonView from './JsonView';
import { btn, cleanupPlayground, mockClipboard, mockDownloads, mountView } from './testHelpers';

afterEach(() => {
  vi.useRealTimers();
  cleanupPlayground();
});

function mountJson(value: unknown, props: { label?: string; filename?: string } = {}) {
  const val = signal(value);
  const { container: host } = mountView(() => <JsonView value={val.get()} label={props.label} filename={props.filename} />);
  return { host, val };
}

describe('JsonView', () => {
  it('renders syntax-highlighted lines via DocumentFragment and updates on value change', () => {
    const { host, val } = mountJson(
      { ok: true, count: 3, name: 'cat', detections: [{ class: 'cat', score: 0.9 }, { class: 'dog', score: 0.8 }] },
      { label: 'Prediction as JSON' },
    );
    expect(host.querySelector('pre')!.getAttribute('aria-label')).toBe('Prediction as JSON');
    expect(host.querySelectorAll('code .ln').length).toBeGreaterThan(1);
    expect(host.querySelector('code .key')?.textContent).toBe('"ok"');
    expect(host.querySelector('code .lit')?.textContent).toBe('true');
    expect(host.querySelector('code .num')?.textContent).toBe('3');
    expect(host.querySelector('code .str')?.textContent).toBe('"cat"');

    val.set({ empty: null });
    flush();
    expect(host.querySelector('code .key')?.textContent).toBe('"empty"');
    expect(host.querySelector('code .lit')?.textContent).toBe('null');
    expect(host.querySelector('code .str')).toBeNull();
  });

  it('copies formatted JSON and resets the confirmation timer on rapid re-clicks', async () => {
    vi.useFakeTimers();
    const writeText = mockClipboard();
    const { host } = mountJson({ a: 1 });
    const copyBtn = btn(host, 'Copy');
    copyBtn.click();
    await Promise.resolve();
    flush();
    expect(writeText).toHaveBeenCalledTimes(1);
    expect(writeText.mock.calls[0]![0]).toContain('"a": 1');
    expect(copyBtn.textContent).toContain('Copied');

    vi.advanceTimersByTime(1200);
    copyBtn.click();
    await Promise.resolve();
    vi.advanceTimersByTime(600);
    flush();
    expect(copyBtn.textContent).toContain('Copied');

    vi.advanceTimersByTime(1100);
    flush();
    expect(copyBtn.textContent).toContain('Copy');
    expect(copyBtn.textContent).not.toContain('Copied');
  });

  it('downloads formatted JSON as a Blob with the configured filename and revokes the object URL', () => {
    vi.useFakeTimers();
    const dl = mockDownloads('blob:mock-json-');
    const { host } = mountJson({ detections: [{ class: 'dog', score: 0.91 }] }, { filename: 'sample.json' });
    host.querySelector<HTMLButtonElement>('button[aria-label="Download JSON"]')!.click();

    expect(dl.createUrl).toHaveBeenCalledOnce();
    expect(dl.blobs[0]).toBeInstanceOf(Blob);
    expect(dl.blobs[0]!.type).toBe('application/json');
    expect(dl.downloads[0]).toMatchObject({ href: expect.stringContaining('blob:mock-json-1'), filename: 'sample.json' });
    expect(dl.revokeUrl).not.toHaveBeenCalled();

    vi.advanceTimersByTime(1000);
    expect(dl.revokeUrl).toHaveBeenCalledWith('blob:mock-json-1');
  });

  it('updates horizontal and vertical overflow edge flags on scroll and content changes', () => {
    const { host, val } = mountJson({ wide: 'x'.repeat(200) });
    const pre = host.querySelector('pre')!;
    let m = { scrollLeft: 0, scrollWidth: 500, clientWidth: 200, scrollTop: 0, scrollHeight: 600, clientHeight: 200 };
    for (const k of Object.keys(m) as (keyof typeof m)[]) {
      Object.defineProperty(pre, k, { get: () => m[k], configurable: true });
    }
    const edges = () => ['moreX', 'moreXStart', 'moreY'].map((k) => k in pre.dataset);

    val.set({ wide: 'y'.repeat(200) });
    flush();
    expect(edges()).toEqual([true, false, true]);

    m = { ...m, scrollLeft: 40, scrollTop: 400 };
    pre.dispatchEvent(new Event('scroll'));
    expect(edges()).toEqual([true, true, false]);

    m = { ...m, scrollLeft: 300 };
    pre.dispatchEvent(new Event('scroll'));
    expect(edges()).toEqual([false, true, false]);

    m = { scrollLeft: 0, scrollWidth: 180, clientWidth: 200, scrollTop: 0, scrollHeight: 100, clientHeight: 200 };
    val.set({ ok: 1 });
    flush();
    expect(edges()).toEqual([false, false, false]);
  });
});
