// First-run and connection help share a local, annotated example. It never talks to the inference API.
import FlaskConical from '$icons/flask-conical';
import Plus from '$icons/plus';
import { css, signal } from 'fw';
import { hasFeature } from '$lib/api/queue';
import type { SystemInfo } from '$lib/api/types';
import DetectionView from '$lib/detect/DetectionView';
import { LABEL_FEATURE } from '$lib/label';
import { href } from '$lib/router';
import Button from '$lib/ui/Button';
import ErrorState from '$lib/ui/ErrorState';
import { isDisconnected } from '$lib/ui/offline';
import Panel from '$lib/ui/Panel';
import Switch from '$lib/ui/Switch';
import example from '../../../../design/fasteners.json';
import fasteners from '../../../../design/fasteners.webp';

function Guide(props: { children: JSX.Element }) {
  const show = signal(true), loaded = signal(false), failed = signal(false);
  return (
    <div class="guide">
      <div class="layout" class:alone={failed.get()}>
        <div class="copy">{props.children}</div>
        {!failed.get() ? (
          <figure aria-busy={!loaded.get()}>
            <div class="photo">
              {!loaded.get() ? <span class="placeholder">Loading example…</span> : null}
              <DetectionView
                src={fasteners} width={example.width} height={example.height} alt="A bolt, nut and washer on a work surface"
                boxes={loaded.get() && show.get() ? example.boxes : []} classes={example.classes} scores={false}
                onload={(ok) => { loaded.set(ok); failed.set(!ok); }}
              />
            </div>
            <figcaption class:pending={!loaded.get()}>
              <span>Example annotations</span>
              <Switch label="Show boxes" disabled={!loaded.get()} bind:checked={show} />
            </figcaption>
          </figure>
        ) : null}
      </div>
    </div>
  );
}

/** Start with a real dataset or a generated one, keeping later steps visible in context. */
export function Onboard(props: { system: SystemInfo | undefined; systemError: unknown; published: boolean }) {
  return (
    <Guide>
      <section class="onboard" aria-labelledby="onboard-title">
        <h2 id="onboard-title">Train your first detector</h2>
        <ol>
          <li>
            <h3>Add a dataset</h3>
            <p>Choose a YOLO or COCO folder, or start with a sample of labeled shapes.</p>
            <div class="ob-actions">
              <Button size="lg" variant="primary" icon={Plus} href={href('/datasets?add=folder')}>Add dataset</Button>{' '}
              <Button size="lg" href={href('/datasets?add=synthetic')}>Generate sample set</Button>
            </div>
            {hasFeature(props.system, LABEL_FEATURE) ? (
              <p class="ob-alt">Have images without labels? <a href={href('/datasets/label')}>Label them with an agent</a></p>
            ) : !props.system && !props.systemError ? (
              <p class="ob-alt held" aria-hidden="true">Have images without labels? Label them with an agent</p>
            ) : null}
          </li>
          <li><h3>Train a model</h3><p>Pick a model size and watch validation scores update as it learns.</p></li>
          <li>
            <h3>Inspect predictions</h3>
            <p>Try a new image in the {props.published ? <a href={href('/playground')}>Playground</a> : 'Playground'} and adjust the confidence threshold.</p>
          </li>
        </ol>
      </section>
    </Guide>
  );
}

/** Only offer the demo as an explicit, reversible choice when the server is unavailable. */
export function Reconnect(props: { error: unknown; retry: () => void }) {
  const demo = new URL(location.href);
  demo.searchParams.set('mock', '1');
  demo.searchParams.delete('scenario');
  return (
    <>
      {isDisconnected(props.error) ? (
        <Guide>
          <ErrorState error={props.error} retry={props.retry} featured />
          <section class="demo">
            <h3>Explore Studio</h3>
            <p>Browse sample datasets, training runs and models without connecting a server.</p>
            <Button href={demo.href} size="lg" icon={FlaskConical}>Use demo data</Button>
          </section>
        </Guide>
      ) : (
        <Panel title="Training"><ErrorState error={props.error} retry={props.retry} title="Could not load the overview" compact /></Panel>
      )}
    </>
  );
}

css`
  .guide { container-type: inline-size; background: var(--bg-panel); border: 1px solid var(--line-panel); border-radius: var(--radius-xl); }
  .layout { display: grid; gap: var(--space-6); align-items: center; padding: var(--space-6); }
  .copy, figure { min-width: 0; }
  .copy { display: grid; gap: var(--space-6); }
  .demo { padding-top: var(--space-5); border-top: 1px solid var(--line-default); }
  .demo p { margin-bottom: var(--space-3); }
  h2 { font-size: var(--type-2xl-size); line-height: var(--type-2xl-line); letter-spacing: var(--type-2xl-tracking); }
  ol { counter-reset: step; margin-top: var(--space-6); }
  li { counter-increment: step; position: relative; padding: var(--space-1) 0 0 var(--space-12); }
  li:not(:last-child) { padding-bottom: var(--space-5); }
  li:not(:last-child)::after { content: ''; position: absolute; top: 40px; bottom: 8px; left: 16px; border-left: 1px solid var(--line-default); }
  li::before { content: counter(step); display: grid; place-items: center; position: absolute; left: 0; top: 0; width: 32px; height: 32px; border-radius: 50%; border: 1px solid var(--line-default); font-weight: var(--weight-semibold); color: var(--text-secondary); }
  li:first-child::before { background: var(--accent-muted); color: var(--accent-text); border-color: transparent; }
  h3 { font-size: var(--type-md-size); line-height: var(--type-md-line); }
  p { margin-top: var(--space-1); max-width: 54ch; color: var(--text-secondary); }
  .ob-actions { display: flex; flex-wrap: wrap; gap: var(--space-2); margin-top: var(--space-4); }
  .ob-alt { margin-top: var(--space-2); font-size: var(--type-sm-size); }
  .ob-alt.held { visibility: hidden; }
  p a { color: var(--text-primary); text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  p a:hover { text-decoration-color: var(--accent-line); }
  figure { margin: 0; }
  .placeholder { position: absolute; inset: 0; display: grid; place-items: center; color: var(--text-secondary); }
  figcaption.pending { visibility: hidden; }
  .photo { position: relative; aspect-ratio: 3 / 2; overflow: hidden; border-radius: var(--radius-lg); background: var(--bg-inset); }
  figcaption { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); flex-wrap: wrap; margin-top: var(--space-3); color: var(--text-secondary); font-size: var(--type-sm-size); }
  @container (min-width: 800px) {
    .layout:not(.alone) { grid-template-columns: minmax(364px, 1fr) minmax(0, 1.1fr); gap: var(--space-8); padding: var(--space-8); }
  }
  @container (max-width: 480px) {
    .layout { padding: var(--space-4); }
    h2 { font-size: var(--type-xl-size); line-height: var(--type-xl-line); }
    .ob-actions :global(.btn) { flex: 1; --h: 44px; }
  }
`;
