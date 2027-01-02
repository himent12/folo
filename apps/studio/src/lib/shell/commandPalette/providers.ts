// Pure item providers assembling command palette entries from page commands, navigation, actions, and server entities.
import Activity from '$icons/activity';
import Box from '$icons/box';
import GitCompare from '$icons/git-compare-arrows';
import Globe from '$icons/globe';
import Images from '$icons/images';
import Keyboard from '$icons/keyboard';
import PanelLeft from '$icons/panel-left';
import Plus from '$icons/plus';
import Repeat from '$icons/repeat';
import ScanSearch from '$icons/scan-search';
import SettingsIcon from '$icons/settings';
import Sparkles from '$icons/sparkles';
import SunMoon from '$icons/sun-moon';
import Tags from '$icons/tags';
import Target from '$icons/target';
import type { Bench, BenchLoop, Dataset, LabelJob, Model, Run, RunStatus } from '$lib/api/types';
import { count } from '$lib/format';
import { failureCause } from '$lib/oom';
import { prefs } from '$lib/prefs';
import { router } from '$lib/router';
import { scoreContext, scoreText } from '$lib/scoreSummary';
import { statusWord } from '$lib/ui/StatusBadge';
import { mainNav, settingsNav } from '../nav';
import type { PageCommand } from '../pageCommands';
import { sidebar } from '../sidebarState';
import type { Item } from './scoring';

/** Command palette "Theme: <name>" commands for built-in and custom themes across dark and light modes. */
export function themeCommands(): Item[] {
  const active = prefs.activeTheme.id;
  return (['dark', 'light'] as const).flatMap((mode) =>
    prefs.themesFor(mode).map((t) => ({
      id: `theme-${t.id}`, group: 'Actions', label: `Theme: ${t.name}`,
      match: [t.name, `${t.name} theme`, `${mode} theme`],
      hint: [mode === 'dark' ? 'Dark' : 'Light', ...(t.custom ? ['custom'] : []), ...(t.id === active ? ['in use'] : [])],
      scoped: true, icon: SunMoon, run: () => void prefs.useTheme(t.id),
    })),
  );
}

const ACTIVE: RunStatus[] = ['running', 'stopping', 'queued'];
const SETTINGS_SECTIONS: [id: string, label: string, match: string[]][] = [
  ['connection', 'Connection', ['Server URL', 'Server address', 'folo serve']],
  ['cloud', 'Cloud', ['Cloud compute', 'Connect a cloud', 'RunPod', 'Rented GPU']],
  ['appearance', 'Appearance', ['Theme', 'Dark theme', 'Light theme']],
  ['units', 'Units', ['Memory units', 'GiB', 'GB']],
  ['shortcuts', 'Keyboard shortcuts', ['Single-key shortcuts']],
  ['system', 'System', ['GPU', 'Device', 'Driver', 'Throughput']],
  ['about', 'About', ['Version']],
];

interface PaletteItemSources {
  pageCommands: readonly PageCommand[]; runs: readonly Run[]; datasets: readonly Dataset[]; models: readonly Model[];
  benches: readonly Bench[]; benchesOk: boolean; labelJobs: readonly LabelJob[]; loops: readonly BenchLoop[];
  cloud: boolean; lacksLabel: boolean; touchOnly: boolean; onshortcuts: () => void;
}

/** Builds the complete list of rankable palette items from current shell & entity state. */
export function buildPaletteItems(src: PaletteItemSources): Item[] {
  const go = (path: string) => () => router.go(path);
  const goNew = (routeName: 'label-jobs' | 'benchmarks', basePath: string) => () => {
    const q = router.route.name === routeName && router.location.name === routeName ? new URLSearchParams(router.route.query) : new URLSearchParams();
    q.set('new', '1');
    router.go(`${basePath}?${q.toString()}`);
  };
  const runById = new Map(src.runs.map((x) => [x.id, x]));
  const dsById = new Map(src.datasets.map((x) => [x.id, x]));
  const benchName = new Map(src.benches.map((x) => [x.id, x.name]));

  return [
    ...src.pageCommands.map((c): Item => ({ id: `page-${c.id}`, group: 'This page', label: c.label, match: c.match, keys: c.keys, icon: c.icon, run: c.run })),
    ...[...mainNav, settingsNav].map((n): Item => ({ id: `nav-${n.id}`, group: 'Go to', label: n.label, keys: n.keys, icon: n.icon,
      match: n.id === 'label-jobs' ? ['Label images', 'Labeling jobs', 'Agent labeling', 'Claude Code', 'Codex', 'Antigravity'] : undefined, run: go(n.path) })),
    { id: 'new-run', group: 'Actions', label: 'New training run', keys: 'N', icon: Plus, run: go('/runs/new') },
    { id: 'compare', group: 'Actions', label: 'Compare runs', icon: GitCompare, run: go('/runs/compare') },
    { id: 'compare-models', group: 'Actions', label: 'Compare models', match: ['Trained models', 'Per-class AP'], icon: GitCompare, run: go('/models/compare') },
    ...(src.lacksLabel ? [] : [{ id: 'label-new', group: 'Actions', label: 'New labeling job', icon: Plus, run: goNew('label-jobs', '/datasets/label') }]),
    ...(src.benchesOk ? [{ id: 'bench-new', group: 'Actions', label: 'New benchmark', match: ['Benchmark a model', 'Vision benchmark'], icon: Plus, run: goNew('benchmarks', '/benchmarks') }] : []),
    { id: 'world-playground', group: 'Actions', label: 'Open World Playground', match: ['World Models', 'Counterfactual', 'Rollout', 'Interactive world'], icon: Globe, run: go('/world?tab=playground') },
    { id: 'rl-studio', group: 'Actions', label: 'Open RL Studio', match: ['Reinforcement learning', 'RL environments', 'Policy', 'Codex', 'Antigravity', 'Claude Code'], icon: Sparkles, run: go('/rl') },
    { id: 'world-rl', group: 'Actions', label: 'Open RL Lab', match: ['Reinforcement learning', 'Train a policy', 'Omni', 'Policy replay'], icon: Globe, run: go('/world?tab=rl') },
    { id: 'theme', group: 'Actions', label: `Switch theme (now ${prefs.theme})`, match: ['Toggle theme', 'Dark theme', 'Light theme'], icon: SunMoon, run: () => prefs.cycleTheme() },
    ...themeCommands(),
    ...(src.touchOnly || !sidebar.visible ? [] : [
      { id: 'sidebar', group: 'Actions', label: sidebar.collapsed ? 'Expand sidebar' : 'Collapse sidebar', keys: '[', icon: PanelLeft, run: () => sidebar.toggle() },
    ]),
    ...(src.touchOnly ? [] : [
      { id: 'shortcuts', group: 'Actions', label: 'Keyboard shortcuts', keys: '?', icon: Keyboard, run: () => src.onshortcuts() },
    ]),
    ...SETTINGS_SECTIONS.filter(([id]) => !(src.touchOnly && id === 'shortcuts') && (id !== 'cloud' || src.cloud)).map(([id, label, match]): Item => ({
      id: `settings-${id}`, group: 'Settings', label, match, scoped: true, icon: SettingsIcon,
      run: () => {
        const path = `/settings?section=${id}`;
        if (router.route.name === 'settings' && router.location.name === 'settings' && router.route.query.get('section') === id) {
          if (location.hash !== `#${path}`) router.go(path, { replace: true });
          return void window.dispatchEvent(new CustomEvent('folo:settings-section', { detail: id }));
        }
        router.go(path);
      },
    })),
    ...src.datasets.map((x): Item => ({ id: `act-train-${x.id}`, group: 'Actions', label: `New run on ${x.name}`, hint: 'Train a detector on this dataset', describes: true, match: [x.name, `Train ${x.name}`], scoped: true, icon: Plus, run: go(`/runs/new?dataset=${encodeURIComponent(x.id)}`) })),
    ...src.models.map((x): Item => ({ id: `act-try-${x.id}`, group: 'Actions', label: `Open ${x.name} in Playground`, hint: 'Run it on an image', describes: true, match: [x.name, `Playground ${x.name}`, `Try ${x.name}`], scoped: true, icon: ScanSearch, run: go(`/playground?model=${encodeURIComponent(x.id)}`) })),
    ...src.runs.map((x): Item => ({ id: `run-${x.id}`, entityId: x.id, group: 'Runs', label: x.name, hint: [failureCause(x) ? 'Failed, out of GPU memory' : statusWord(x), { ident: x.config.arch }, `epoch ${x.epoch}/${x.epochs}`], icon: Activity, status: x.status, scoped: !ACTIVE.includes(x.status), run: go(`/runs/${x.id}`) })),
    ...src.datasets.map((x): Item => ({ id: `ds-${x.id}`, entityId: x.id, group: 'Datasets', label: x.name, hint: [count(x.classes.length, 'class'), count(x.splits.train + x.splits.val + x.splits.test, 'image')], icon: Images, scoped: true, run: go(`/datasets/${x.id}`) })),
    ...src.models.map((x): Item => ({ id: `model-${x.id}`, entityId: x.id, group: 'Models', label: x.name, hint: [{ ident: x.arch }, x.metrics ? scoreText(x.metrics.map50_95, scoreContext(x, runById, dsById)) : 'not scored'], icon: Box, scoped: true, run: go(`/models/${x.id}`) })),
    ...src.benches.map((x): Item => ({ id: `bench-${x.id}`, entityId: x.id, group: 'Benchmarks', label: x.name, hint: [count(x.images, 'image'), count(x.entries, 'entry', 'entries'), ...(x.best ? [`best ${x.best.score.toFixed(1)}`] : [])], icon: Target, scoped: true, run: go(`/benchmarks/${x.id}`) })),
    ...src.labelJobs.map((x): Item => ({ id: `label-${x.id}`, entityId: x.id, group: 'Labeling jobs', label: x.name, match: x.classes, hint: [x.status === 'idle' ? `${x.counts.labeled.toLocaleString('en-US')} of ${count(x.counts.images, 'image')} labeled` : 'Labeling', count(x.classes.length, 'class')], icon: Tags, scoped: true, run: go(`/datasets/label/${x.id}`) })),
    ...src.loops.map((x): Item => ({ id: `loop-${x.id}`, entityId: x.id, group: 'Loops', label: x.name, hint: [`${x.status.charAt(0).toUpperCase()}${x.status.slice(1)}`, `on ${benchName.get(x.bench_id) ?? 'a benchmark'}`], icon: Repeat, scoped: true, run: go(`/benchmarks/${x.bench_id}/loops/${x.id}`) })),
  ];
}
