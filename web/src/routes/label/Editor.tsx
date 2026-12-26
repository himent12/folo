/** Full-size labeling editor dialog: box drawing/editing, 200-step undo/redo, 1–9 class keys, copy-prev/duplicate, review, and agent re-ask. */
import Check from '$icons/check';
import ChevronLeft from '$icons/chevron-left';
import ChevronRight from '$icons/chevron-right';
import Copy from '$icons/copy';
import Plus from '$icons/plus';
import Redo from '$icons/redo-2';
import Sparkles from '$icons/sparkles';
import Trash from '$icons/trash-2';
import Undo from '$icons/undo-2';
import { computed, createUniqueId, css, effect, flush, Index, MediaQuery, onCleanup, onWindow, signal, untrack } from 'fw';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import type { LiveLabelJob } from '$lib/api/liveLabel';
import type { Box, LabelImage, LabelJob } from '$lib/api/types';
import { classColor, media } from '$lib/design/tokens';
import { num } from '$lib/format';
import { isTyping } from '$lib/keys';
import { boxRevision, NOTE_MAX } from '$lib/label';
import { router } from '$lib/router';
import { dialogKey } from '$lib/shell/pageCommands';
import { TOUCH_ONLY } from '$lib/shell/shortcuts';
import Button from '$lib/ui/Button';
import Dialog from '$lib/ui/Dialog';
import { DialogStatus } from '$lib/ui/feedback';
import Field from '$lib/ui/Field.tsx';
import Gate from '$lib/ui/Gate';
import Input from '$lib/ui/Input';
import Kbd from '$lib/ui/Kbd';
import Select from '$lib/ui/Select';
import { tooltip } from '$lib/ui/tooltip';
import { SCROLL_KEYS } from '../firstStep';
import type { AgentChoice } from './agentChoice';
import EditCanvas, {
  adaptBoxesToImage, boxDimensions, copyPrevTooltip, duplicateBox, EditorHints, fit, History, historyTooltip,
  newBox, nextToReview, nextUnlabeled, nudge, previousLabeledImage, sameBox, sameBoxes, stretch, tidy,
} from './EditCanvas';
import { ProvenancePanel } from './Provenance';
import { askOutcome, imageState, isEmptyModelProposal, isUnreviewedModelProposal, leaveDescription, reviewActionLabel } from './words';

const ARROWS: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
const changedElsewhere = (e: unknown) => e instanceof ApiError && e.code === 'label_boxes_changed';

export default function Editor(props: {
  live: LiveLabelJob; job: LabelJob; images: readonly LabelImage[];
  imageId: string | null; choice: AgentChoice; onnavigate: (id: string | null) => void;
}) {
  const uid = createUniqueId(), status = new DialogStatus(), removeStatus = new DialogStatus();
  const open = signal(false), navStatus = signal(''), base = signal<Box[]>([]), draft = signal<Box[]>([]);
  const saving = signal(false), reviewing = signal(false), drawing = signal(false), elsewhere = signal(false);
  const selected = signal<number | null>(null), hovered = signal<number | null>(null), lastClass = signal(0), rev = signal(0);
  const readyImage = signal<string | null>(null), body = signal<HTMLElement>();
  const note = signal(''), asking = signal(false), asked = signal<{ image: string; started: string } | null>(null);
  const leaving = signal<{ to: string | null; proceed?: () => void } | null>(null), leaveSaving = signal(false);
  const removing = signal<{ jobId: string; id: string; file: string } | null>(null), removeBusy = signal(false);
  const touchInput = new MediaQuery('(any-pointer: coarse)', false), touch = new MediaQuery(TOUCH_ONLY, false);
  const history = new History<Box[]>();
  let prevNavId: string | null = null, shownId: string | null = null, copyNoticeId: number | null = null, disposed = false;

  onCleanup(() => { disposed = true; });
  effect(() => { open.set(props.imageId !== null); });

  const img = computed(() => (props.imageId === null ? undefined : props.live.images.find((i) => i.id === props.imageId)));
  const idx = computed(() => (img.get() ? props.images.findIndex((i) => i.id === img.get()!.id) : -1));
  const dirty = computed(() => !sameBoxes(draft.get(), base.get()));
  const picked = computed(() => (selected.get() === null ? undefined : draft.get()[selected.get()!]));
  const undoCount = computed(() => (rev.get(), history.past.length));
  const redoCount = computed(() => (rev.get(), history.future.length));
  const drawClass = computed(() => Math.min(lastClass.get(), Math.max(0, props.job.classes.length - 1)));
  const activeClass = computed(() => picked.get()?.class ?? drawClass.get());
  const prevLabeled = computed(() => (img.get() ? previousLabeledImage(props.live.images, props.images, img.get()!.id) : null));
  const agentBusy = computed(() => img.get()?.status === 'labeling');
  const locked = computed(() => agentBusy.get() ? 'The agent is labeling this image. You can edit it once it is done.' : img.get()?.id !== readyImage.get() ? 'Load the image to edit or review it.' : null);
  const savable = computed(() => dirty.get() || (!!img.get() && img.get()!.status !== 'labeled'));
  const reviewable = computed(() => !!img.get() && img.get()!.status === 'labeled' && !img.get()!.reviewed && !dirty.get() && !locked.get());
  const isLocked = () => !!locked.get(), canCopyPrev = () => !isLocked() && prevLabeled.get() !== null;
  const className = (c: number) => props.job.classes[c] ?? `class ${c + 1}`;
  const isCurrent = (jobId: string, epoch: number, id?: string) => !disposed && props.job.id === jobId && hub.epoch === epoch && (id === undefined || shownId === id);
  const atImage = (jobId: string, id: string) => router.location.name === 'label-job' && router.location.params.id === jobId && router.location.query.get('image') === id;
  const bump = () => rev.set(rev.peek() + 1), forget = () => { history.clear(); bump(); };

  effect(() => {
    const id = props.imageId, prev = prevNavId;
    prevNavId = id;
    if (id === null) return void navStatus.set('');
    if (prev === null || prev === id) return;
    navStatus.set(untrack(() => {
      const cur = props.live.images.find((i) => i.id === id);
      if (!cur) return '';
      const i = props.images.findIndex((x) => x.id === cur.id);
      return `${cur.file}, ${i >= 0 ? `${num(i + 1)} of ${num(props.images.length)}` : 'Not in this filter'}`;
    }));
  });
  effect(() => { if (!dirty.get()) untrack(() => elsewhere.set(false)); });

  const resetDraft = (boxes: Box[], close: boolean) => {
    base.set(boxes); draft.set(boxes); selected.set(null); hovered.set(null); drawing.set(false);
    note.set(''); asked.set(null); status.clear(); elsewhere.set(false);
    if (close) { leaving.set(null); removing.set(null); removeStatus.clear(); }
    untrack(forget);
  };
  const showCopyNotice = (title: string, detail?: string) => { status.info(title, detail); copyNoticeId = untrack(() => status.notice?.id ?? null); };
  const clearCopyNotice = () => { if (copyNoticeId !== null && untrack(() => status.notice?.id ?? null) === copyNoticeId) status.clear(); copyNoticeId = null; };

  effect(() => {
    const id = props.imageId, cur = img.get();
    if (id === null) { hovered.set(null); if (shownId !== null) { shownId = null; resetDraft([], true); } return; }
    if (!cur) return void hovered.set(null);
    const rem = removing.peek();
    if (rem && (rem.id !== cur.id || rem.jobId !== props.job.id)) { removing.set(null); removeStatus.clear(); }
    if (cur.id !== shownId) { shownId = cur.id; resetDraft(cur.boxes, false); }
    else if (!sameBoxes(cur.boxes, base.get())) {
      if (sameBoxes(draft.get(), base.get())) { base.set(cur.boxes); draft.set(cur.boxes); selected.set(null); hovered.set(null); untrack(clearCopyNotice); untrack(forget); }
      else if (!saving.get()) {
        base.set(cur.boxes);
        if (!sameBoxes(draft.peek(), cur.boxes)) untrack(() => { elsewhere.set(true); status.show('info', 'Changed elsewhere while you edited', 'Its labels were saved from another tab or window. Save replaces them with yours; Discard shows them.'); });
      }
    }
  });

  const focusCanvas = (reveal = false) => { const c = body.peek()?.querySelector<HTMLElement>('.canvas-box'); c?.focus({ preventScroll: true }); if (reveal) c?.scrollIntoView?.({ block: 'nearest' }); };
  const revealCanvas = (when: 'clipped' | 'hidden' = 'clipped') => {
    const root = body.peek(), sheet = root?.closest<HTMLElement>('.body'), canvas = root?.querySelector<HTMLElement>('.canvas-box');
    if (!sheet || !canvas) return;
    const frame = canvas.getBoundingClientRect(), port = sheet.getBoundingClientRect();
    const cur = img.peek();
    // A wide image can be completely hidden while the bottom of its canvas is still in view.
    const margin = when === 'hidden' && cur ? fit(cur.width, cur.height, frame.width, frame.height).oy : 0;
    const top = frame.top + margin, bottom = frame.bottom - margin;
    if (when === 'hidden' && bottom > port.top && top < port.bottom) return;
    if (top < port.top || bottom > port.bottom) sheet.scrollTop += top - port.top - 8;
  };
  let revealOnLoad: (() => void) | null = null;
  // Input can arrive before the save returns as well as during decode. Ignore scroll events
  // caused by the sheet changing height, and focus that predates the navigation command.
  let revealVersion = 0;
  const cancelReveal = () => { revealVersion++; revealOnLoad = null; };
  onCleanup(cancelReveal);
  effect(() => { if (!open.get()) cancelReveal(); });
  onWindow('pointerdown', cancelReveal, true);
  onWindow('touchmove', cancelReveal, { passive: true, capture: true });
  onWindow('wheel', cancelReveal, { passive: true, capture: true });
  onWindow('keydown', (e) => { if (SCROLL_KEYS.has(e.key)) cancelReveal(); }, true);
  onWindow('focusin', (e) => {
    if (e.target instanceof Element && e.target.closest('input, textarea, select, button, a')) cancelReveal();
  }, true);

  function navigateImage(to: string | null, when: 'clipped' | 'hidden', version = revealVersion) {
    revealOnLoad = null;
    const from = props.imageId, jobId = props.job.id, epoch = hub.epoch;
    props.onnavigate(to);
    // Only this editor action can request a reveal, never a later deep link to the same image.
    if (!to || to === from || !atImage(jobId, to)) return;
    const target = router.location;
    revealOnLoad = () => {
      if (router.location !== target || !isCurrent(jobId, epoch, to) || !open.peek() || !matchMedia(media.phone).matches) return;
      if (version !== revealVersion) return;
      revealCanvas(when);
    };
  }

  // A save or approval belongs to one visit, even if the user returns to the same image.
  function planAdvance(id: string, action: 'save' | 'review') {
    const source = router.location, jobId = props.job.id, epoch = hub.epoch, next = nextToReview(props.images, id);
    const version = revealVersion;
    return () => {
      if (router.location !== source || !isCurrent(jobId, epoch, id) || !open.peek() || !atImage(jobId, id)) return;
      if (next) navigateImage(next, 'clipped', version);
      else if (action === 'review') status.success('Reviewed', 'Every labeled image here is reviewed.');
    };
  }
  const imageReady = (id: string, ready: boolean) => {
    if (props.imageId !== id) return;
    readyImage.set(ready ? id : null);
    if (!ready) drawing.set(false);
    else if (revealOnLoad) {
      // Measure after the loading message above the canvas has gone.
      queueMicrotask(revealOnLoad);
      revealOnLoad = null;
    }
  };
  const edit = (next: Box[], kind: string | null = null) => { if (!sameBoxes(next, draft.peek())) { clearCopyNotice(); history.record(draft.peek(), kind); draft.set(next); bump(); } };
  const undo = (redo = false) => {
    if (locked.peek()) return;
    const to = redo ? history.redo(draft.peek()) : history.undo(draft.peek());
    if (to) { clearCopyNotice(); selected.set(null); draft.set(to); bump(); }
  };
  const setClass = (c: number) => {
    if (locked.peek() || c < 0 || c >= props.job.classes.length) return;
    lastClass.set(c);
    const s = selected.peek();
    if (s !== null) edit(draft.peek().map((b, i) => (i === s ? { ...b, class: c } : b)));
  };
  const removeBox = () => {
    const s = selected.peek();
    if (s === null || locked.peek()) return;
    const root = body.peek(), active = document.activeElement;
    const restoreFocus = active instanceof Node && !!(root?.querySelector('.boxes')?.contains(active) || root?.querySelector('.sel')?.contains(active));
    edit(draft.peek().filter((_, i) => i !== s)); selected.set(null);
    if (restoreFocus) {
      queueMicrotask(() => {
        if (disposed || !open.peek()) return;
        const cur = body.peek(), btns = [...(cur?.querySelectorAll<HTMLButtonElement>('.boxes button') ?? [])], addBtn = cur?.querySelector<HTMLButtonElement>('[data-add-box]');
        (btns[Math.min(s, btns.length - 1)] ?? (addBtn && !addBtn.disabled ? addBtn : null) ?? cur?.closest('dialog'))?.focus();
      });
    }
  };

  effect(() => {
    const s = selected.get();
    if (s === null) return;
    queueMicrotask(() => {
      if (disposed || !open.peek()) return;
      if (touchInput.current) revealCanvas();
      const list = body.peek()?.querySelector<HTMLElement>('.boxes'), btn = list?.querySelectorAll<HTMLButtonElement>('button')[s];
      if (!list || !btn) return;
      const lr = list.getBoundingClientRect(), br = btn.getBoundingClientRect();
      if (lr.height > 0 && br.height > 0) list.scrollTop += br.top < lr.top ? br.top - lr.top : br.bottom > lr.bottom ? br.bottom - lr.bottom : 0;
    });
  });

  const addBox = () => {
    const cur = img.peek();
    if (!cur || locked.peek()) return;
    edit([...draft.peek(), newBox(cur.width, cur.height, drawClass.peek())]);
    if (touchInput.current) drawing.set(true);
    selected.set(draft.peek().length - 1); focusCanvas();
  };
  const duplicateSelectedBox = () => {
    const b = picked.peek(), cur = img.peek();
    if (b && cur && !locked.peek()) { edit([...draft.peek(), duplicateBox(b, cur.width, cur.height)]); selected.set(draft.peek().length - 1); }
  };
  const copyPreviousBoxes = () => {
    const cur = img.peek();
    if (!cur || locked.peek()) return;
    const prev = prevLabeled.peek();
    if (!prev) return showCopyNotice('No previous labeled image', 'No earlier image in this job has boxes to copy.');
    const adapted = adaptBoxesToImage(prev.boxes, prev.width, prev.height, cur.width, cur.height, props.job.classes.length);
    if (!adapted.length) return showCopyNotice('No boxes fit this image', `Every box from ${prev.file} was too small or out of range for this image.`);
    const existing = draft.peek(), toAdd = adapted.filter((box) => !existing.some((x) => sameBox(x, box)));
    if (!toAdd.length) return showCopyNotice('Already copied', `Every box from ${prev.file} is already on this image.`);
    edit([...existing, ...toAdd]); selected.set(null);
    showCopyNotice(`Copied ${toAdd.length} ${toAdd.length === 1 ? 'box' : 'boxes'} from ${prev.file}`, 'Undo anytime, or Save when ready.');
  };
  const arrow = (e: KeyboardEvent): boolean => {
    const d = ARROWS[e.key], b = picked.peek(), cur = img.peek();
    if (!d || !b || !cur || locked.peek()) return false;
    const by = e.shiftKey ? 10 : 1, s = selected.peek();
    const next = (e.altKey ? stretch : nudge)(b, d[0] * by, d[1] * by, cur.width, cur.height);
    edit(draft.peek().map((x, i) => (i === s ? next : x)), `${e.altKey ? 'size' : 'move'} ${s}`);
    return true;
  };
  const discard = () => { if (!locked.peek() && !saving.peek()) { edit(base.peek()); selected.set(null); } };

  async function saveFromButton(event: MouseEvent) {
    const trigger = event.currentTarget, restore = trigger === document.activeElement, id = shownId, jobId = props.job.id, epoch = hub.epoch;
    if (id === null || !await save() || !restore || !open.peek() || !isCurrent(jobId, epoch, id)) return;
    if (document.activeElement === document.body || document.activeElement === trigger) focusCanvas(true);
  }
  async function save(): Promise<boolean> {
    const cur = img.peek();
    if (!cur || locked.peek() || saving.peek() || reviewing.peek()) return false;
    const id = cur.id, jobId = props.job.id, epoch = hub.epoch, sent = draft.peek(), mark = props.live.mark();
    history.seal(); saving.set(true); status.clear();
    try {
      const saved = await hub.api.updateLabelImage(jobId, id, sent.map(tidy), boxRevision(cur.boxes));
      if (!isCurrent(jobId, epoch)) return false;
      props.live.put([saved], mark);
      if (shownId === id) { base.set(saved.boxes); elsewhere.set(false); if (draft.peek() === sent) draft.set(saved.boxes); status.success('Saved', imageState(saved)); }
      return true;
    } catch (e) {
      if (!isCurrent(jobId, epoch, id)) return false;
      if (!changedElsewhere(e)) status.error(e, 'Could not save the boxes');
      else status.show('info', 'Changed elsewhere while you edited', 'Its labels were saved from another tab or window first, so yours were not. Save replaces them with yours; Discard shows them.');
      return false;
    } finally { if (!disposed) saving.set(false); }
  }
  async function reload(id: string, jobId: string, epoch: number) {
    const at = props.live.mark();
    const now = await hub.api.labelImages(jobId, { ids: [id] }).then((p) => p.images.find((i) => i.id === id), () => undefined);
    if (!isCurrent(jobId, epoch)) return;
    if (now) props.live.put([now], at);
    if (shownId !== id) return;
    const why = 'Its labels were changed from another tab or window before your mark got there, so nothing was marked.';
    if (now) status.show('info', 'Changed elsewhere', `${why} Check the labels shown now.`);
    else status.show('error', 'Changed elsewhere', `${why} The new labels could not be loaded, so the ones shown may be out of date.`);
  }
  async function review(reviewed: boolean) {
    const cur = img.peek();
    if (!cur || locked.peek() || reviewing.peek() || saving.peek()) return;
    const jobId = props.job.id, epoch = hub.epoch, advance = reviewed ? planAdvance(cur.id, 'review') : null, mark = props.live.mark();
    reviewing.set(true); status.clear();
    try {
      const saved = await hub.api.reviewLabelImage(jobId, cur.id, reviewed, boxRevision(cur.boxes));
      if (isCurrent(jobId, epoch)) props.live.put([saved], mark);
      advance?.();
    } catch (e) {
      if (!changedElsewhere(e)) { if (isCurrent(jobId, epoch, cur.id)) status.error(e, 'Could not mark the image'); }
      else if (isCurrent(jobId, epoch)) await reload(cur.id, jobId, epoch);
    } finally { if (!disposed) reviewing.set(false); }
  }
  async function saveAndNext() {
    const cur = img.peek();
    if (!cur) return;
    const advance = planAdvance(cur.id, 'save');
    if (await save()) advance();
  }

  const unsaved = () => !!img.peek() && dirty.peek();
  const go = (to: string) => (unsaved() ? leaving.set({ to }) : navigateImage(to, 'hidden'));
  async function answer(keep: 'save' | 'discard') {
    const ask = leaving.peek(), version = revealVersion;
    if (!ask || leaveSaving.peek()) return;
    if (keep === 'save') {
      if (locked.peek()) return;
      const jobId = props.job.id, epoch = hub.epoch, id = shownId ?? '';
      leaveSaving.set(true);
      let ok = false;
      try { ok = await save(); } finally { if (!disposed) leaveSaving.set(false); }
      if (!ok || leaving.peek() !== ask || !isCurrent(jobId, epoch, id)) { if (!disposed && leaving.peek() === ask) leaving.set(null); return; }
    }
    leaving.set(null); draft.set(base.peek());
    if (ask.proceed) return ask.proceed();
    if (!ask.to || version !== revealVersion) return props.onnavigate(ask.to);
    // Let the dialog restore focus to its opener before watching for new input on the next image.
    flush();
    navigateImage(ask.to, 'hidden');
  }

  effect(() => router.guard((to, proceed) => !unsaved() || (to.path === router.route.path && to.query.get('image') === props.imageId) ? true : (leaving.set({ to: null, proceed }), false)));
  onWindow('beforeunload', (e) => { if (unsaved()) e.preventDefault(); });

  // Saving the last matching box can move the open image out of the gallery.
  // Offer the first remaining match going forward, or the last going back.
  const neighbor = (d: number) => {
    const pos = idx.get(), images = props.images;
    return images[pos < 0 ? (d > 0 ? 0 : images.length - 1) : pos + d];
  };
  const step = (d: number) => { const next = neighbor(d); if (next) go(next.id); };
  const jumpUnlabeled = () => {
    const cur = img.peek();
    if (!cur) return;
    const next = nextUnlabeled(props.images, cur.id);
    if (next) return go(next);
    status.info('No more unlabeled images', props.images.some((x) => x.id !== cur.id && x.status === 'labeling') ? 'Remaining unlabeled images are being labeled by the agent.' : 'Every other image in this filter is labeled.');
  };

  function onkeydown(e: KeyboardEvent) {
    if (!open.peek() || leaving.peek() || removing.peek()) return;
    const dialog = body.peek()?.closest('dialog');
    const dropped = !!dialog?.open && e.target === document.body && [...document.querySelectorAll('dialog[open]')].every((d) => d === dialog);
    const inEditor = dropped || (!!dialog?.open && e.target instanceof Node && dialog.contains(e.target));
    const lower = e.key.toLowerCase();
    if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && lower === 's' && inEditor && !e.defaultPrevented) {
      e.preventDefault(); if (!e.repeat && savable.peek() && !locked.peek()) void save(); return;
    }
    if ((e.ctrlKey || e.metaKey) && !e.altKey && (lower === 'z' || (lower === 'y' && !e.shiftKey)) && inEditor && !isTyping(e) && !e.defaultPrevented) {
      e.preventDefault(); undo(lower === 'y' || e.shiftKey); return;
    }
    if (dropped ? e.defaultPrevented || e.metaKey || e.ctrlKey : !dialogKey(e, dialog)) return;
    if (dropped) dialog!.focus();
    const k = e.key;
    if (k === 'Escape' && drawing.peek()) drawing.set(false);
    else if (k === 'Escape') { if (selected.peek() === null) return; selected.set(null); }
    else if (k in ARROWS) { if (!arrow(e)) return; }
    else if (e.altKey) return;
    else if (lower === 'j') step(1);
    else if (lower === 'k') step(-1);
    else if (lower === 'u') jumpUnlabeled();
    else if (lower === 'd') { if (!e.repeat) duplicateSelectedBox(); }
    else if (lower === 'p') { if (!e.repeat) copyPreviousBoxes(); }
    else if (/^[1-9]$/.test(k)) setClass(Number(k) - 1);
    else if (k === 'Enter') {
      if (e.target instanceof Element && e.target.closest('button, a, select, input, textarea')) return;
      if (reviewable.peek()) void review(true);
      else if (dirty.peek() && !locked.peek()) void saveAndNext();
      else return;
    } else if (k === 'Delete' || k === 'Backspace') removeBox();
    else return;
    e.preventDefault();
  }
  onWindow('keydown', (e) => {
    if (!e.repeat || e.key !== 'Enter' || !open.peek() || isTyping(e)) return;
    const dialog = body.peek()?.closest('dialog');
    if (dialog?.open && (e.target === document.body || (e.target instanceof Node && dialog.contains(e.target)))) { e.preventDefault(); e.stopPropagation(); }
  }, { capture: true });
  onWindow('keydown', onkeydown);
  onWindow('keyup', (e) => e.key in ARROWS && history.seal());

  effect(() => {
    const a = asked.get(), run = props.job.run, cur = img.get();
    if (!a || !run || run.started !== a.started || run.outcome === null || cur?.id !== a.image) return;
    const out = askOutcome(run, cur);
    if (out) { asked.set(null); status.show(out.tone, out.title, out.detail); }
  });
  const askWhy = computed(() =>
    props.job.status !== 'idle' ? 'The agent is busy with a run; ask once it is done'
      : !props.choice.agent ? 'No agent is installed on the server’s machine'
      : locked.get() ? locked.get()
      : dirty.get() ? 'Save or discard your changes first'
      : note.get().length > NOTE_MAX ? 'Shorten the note first' : null,
  );
  async function ask() {
    const req = props.choice.request(), cur = img.peek();
    if (!cur || !req || asking.peek() || locked.peek()) return;
    const jobId = props.job.id, epoch = hub.epoch, agentName = props.choice.agent?.name ?? 'The agent';
    asking.set(true); status.clear();
    try {
      const job = await props.live.act(() => hub.api.startLabeling(jobId, { ...req, image_ids: [cur.id], note: note.peek().trim() }));
      if (!isCurrent(jobId, epoch, cur.id) || !open.peek()) return;
      status.info(`${agentName} is labeling this image again`, 'Its new boxes show here when it is done.');
      if (job.run) asked.set({ image: cur.id, started: job.run.started });
    } catch (e) { if (isCurrent(jobId, epoch, cur.id) && open.peek()) status.error(e, 'Could not ask the agent'); }
    finally { if (!disposed) asking.set(false); }
  }

  const openRemove = () => { const cur = img.peek(); if (cur) { removeStatus.clear(); removing.set({ jobId: props.job.id, id: cur.id, file: cur.file }); } };
  async function remove() {
    const target = removing.peek();
    if (!target || removeBusy.peek()) return;
    removeBusy.set(true);
    const i = idx.peek(), next = props.images[i + 1] ?? props.images[i - 1];
    try {
      await hub.api.deleteLabelImage(target.jobId, target.id);
      if (disposed) return;
      if (props.job.id === target.jobId) props.live.drop(target.id);
      if (shownId === target.id && props.job.id === target.jobId && open.peek() && atImage(target.jobId, target.id)) {
        draft.set(base.peek()); removing.set(null); props.onnavigate(next && next.id !== target.id ? next.id : null);
      }
    } catch (e) {
      if (!disposed && shownId === target.id && props.job.id === target.jobId && removing.peek()?.id === target.id) removeStatus.error(e, 'Could not remove the image');
    } finally { if (!disposed) removeBusy.set(false); }
  }

  const histBtn = (kind: 'undo' | 'redo', label: string, icon: typeof Undo, countFn: () => number, fn: () => void) => (
    <span class:off={!countFn() || isLocked()} use:tooltip={historyTooltip(kind, countFn(), isLocked())}>
      <Button variant="ghost" size="sm" icon={icon} aria-label={label} disabled={!countFn() || isLocked()} onclick={fn} />
    </span>
  );

  return (
    <>
      <Dialog
        bind:open={open} title={img.get()?.file ?? 'Image'}
        description={dirty.get() ? `${num(draft.get().length)} ${draft.get().length === 1 ? 'box' : 'boxes'} · unsaved draft` : img.get() ? imageState(img.get()!) : undefined}
        size="lg" class="label-editor" status={status}
        onbeforeclose={() => (!unsaved() ? true : (leaving.set({ to: null }), false))}
        onclose={() => props.imageId !== null && !leaving.peek() && props.onnavigate(null)}
        footer={() => (
          <>
            {dirty.get() ? (
              <p class="state" class:brief={touch.current} data-gate-why>Unsaved changes{locked.get() || touch.current ? null : <>. <Kbd keys="Enter" subtle /> on the canvas saves them and opens the next image to review.</>}</p>
            ) : savable.get() && !locked.get() ? (
              <p class="state">Save keeps it as labeled by hand, {draft.get().length ? 'with these boxes' : 'with no boxes: a background image'}.</p>
            ) : reviewable.get() ? (
              isEmptyModelProposal(img.get()) ? (
                <p class="state">No boxes proposed. {touch.current ? 'Confirm empty frame' : <Kbd keys="Enter" subtle />} confirms it has no objects, or draw missed boxes.</p>
              ) : isUnreviewedModelProposal(img.get()) ? (
                <p class="state">Proposals right? {touch.current ? 'Approve proposals' : <Kbd keys="Enter" subtle />} marks them reviewed and opens the next image to review.</p>
              ) : (
                <p class="state">Labels right? {touch.current ? 'Looks right' : <Kbd keys="Enter" subtle />} marks them reviewed and opens the next image to review.</p>
              )
            ) : img.get()?.reviewed && !locked.get() ? (
              <p class="state" class:brief={touch.current}>{touch.current ? 'Reviewed' : 'Reviewed. Edit and save to change the labels.'}</p>
            ) : !locked.get() ? <p class="state" data-gate-why>No changes yet</p> : null}
            {dirty.get() || !touch.current ? <Button variant="ghost" disabled={!dirty.get() || isLocked() || saving.get()} onclick={discard}>Discard</Button> : null}
            {img.get()?.reviewed && !dirty.get() && !locked.get() ? <Button variant="ghost" loading={reviewing.get()} onclick={() => review(false)}>Mark not reviewed</Button> : null}
            {reviewable.get() ? (
              <Button variant="primary" icon={Check} loading={reviewing.get()} onclick={() => review(true)}>{reviewActionLabel(img.get())}</Button>
            ) : touch.current && img.get()?.reviewed && !dirty.get() ? null : (
              <Gate reason={locked.get() ?? (savable.get() ? null : 'No changes yet')}>
                {(why) => <Button variant="primary" loading={saving.get()} disabled={!!why()} aria-describedby={why()} onclick={saveFromButton}>Save</Button>}
              </Gate>
            )}
          </>
        )}
      >
        {img.get() ? (
          <div class="ed" ref={body}>
            <div class="stage">
              <div class="nav">
                <span use:tooltip={{ text: 'Previous', keys: 'K', side: 'bottom' }}><Button variant="ghost" size="sm" icon={ChevronLeft} aria-label="Previous image" disabled={!neighbor(-1)} onclick={() => step(-1)} /></span>
                <span class="pos num">{idx.get() >= 0 ? `${num(idx.get() + 1)} of ${num(props.images.length)}` : 'Not in this filter'}</span>
                <span class="sr-only" aria-live="polite" data-nav-status>{navStatus.get()}</span>
                <span use:tooltip={{ text: 'Next', keys: 'J', side: 'bottom' }}><Button variant="ghost" size="sm" icon={ChevronRight} aria-label="Next image" disabled={!neighbor(1)} onclick={() => step(1)} /></span>
                {touchInput.current ? <Button size="sm" variant="ghost" class="next-unlabeled" onclick={jumpUnlabeled}>Next unlabeled</Button> : null}
                {locked.get() ? <p class="lock" role="status">{agentBusy.get() ? <span class="dot" aria-hidden="true"></span> : null}{locked.get()}</p>
                  : touch.current ? null : <p class="tip">Drag to draw, move or resize a box. Arrows move the selected box, Alt+arrows resize it.</p>}
              </div>
              <div class="canvas-box" role="group" aria-label="Edit boxes" tabindex={-1} style={{ '--image-ratio': `${img.get()!.width} / ${img.get()!.height}` }}>
                <EditCanvas onready={imageReady} onloadfailure={cancelReveal} onretryfocus={focusCanvas} touchEdit={touchInput.current ? drawing.get() : undefined} jobId={props.job.id} img={img.get()!} classes={props.job.classes} boxes={draft.get()} bind:selected={selected} hovered={hovered.get()} cls={drawClass.get()} disabled={isLocked()} onchange={edit} />
              </div>
              {touchInput.current && !isLocked() ? (
                <div class="touch-edit">
                  <Button size="sm" variant={drawing.get() ? 'primary' : 'secondary'} data-touch-draw aria-pressed={drawing.get()} onclick={() => drawing.set(!drawing.peek())}>{drawing.get() ? 'Done' : 'Draw'}</Button>
                  <p class="draw-tip" role="status">{drawing.get() ? 'Drag to draw, move or resize. Tap Done to scroll.' : 'Tap a box to select it. Swipe to scroll.'}</p>
                </div>
              ) : null}
              <EditorHints classes={props.job.classes} activeClass={activeClass.get()} hasSelection={selected.get() !== null} disabled={isLocked()} touch={touch.current} onselectclass={setClass} />
            </div>

            <aside class="side">
              {img.get()!.provenance ? <ProvenancePanel provenance={img.get()!.provenance!} boxCount={draft.get().length} /> : null}
              <section>
                <div class="head">
                  <h3>Boxes <span class="meta num">{draft.get().length}</span></h3>
                  <span class="tools">
                    {histBtn('undo', 'Undo', Undo, () => undoCount.get(), () => undo())}
                    {histBtn('redo', 'Redo', Redo, () => redoCount.get(), () => undo(true))}
                    <Button variant="ghost" size="sm" icon={Plus} disabled={isLocked()} data-add-box onclick={addBox}>Add box</Button>
                  </span>
                </div>
                <div class="seq-row">
                  <span class="seq-wrap" class:off={!canCopyPrev()} use:tooltip={copyPrevTooltip(prevLabeled.get(), isLocked())}>
                    <Button variant="secondary" size="sm" icon={Copy} disabled={!canCopyPrev()} data-copy-prev aria-label={prevLabeled.get() ? `Copy prev (${prevLabeled.get()!.boxes.length}) · Copy boxes from ${prevLabeled.get()!.file}` : 'Copy prev · Copy previous frame boxes'} onclick={copyPreviousBoxes}>
                      Copy prev{prevLabeled.get() ? ` (${prevLabeled.get()!.boxes.length})` : ''}
                    </Button>
                  </span>
                </div>
                {undoCount.get() > 0 || redoCount.get() > 0 ? <p class="hist-depth num">History: {undoCount.get()} undo · {redoCount.get()} redo</p> : null}
                {picked.get() ? (
                  <div class="sel" role="group" aria-label={`Box ${selected.get()! + 1} of ${draft.get().length}`}>
                    <Field label="Class" for={`${uid}-class`} hint={touch.current ? undefined : 'Keys 1–9 set it too.'}>
                      <Select id={`${uid}-class`} value={String(picked.get()!.class)} options={props.job.classes.map((c, i) => ({ value: String(i), label: `${i + 1} · ${c}` }))} disabled={isLocked()} onchange={(v) => setClass(Number(v))} />
                    </Field>
                    <div class="sel-actions">
                      <span class="seq-wrap" class:off={isLocked()} use:tooltip={{ text: 'Duplicate box', keys: 'D' }}>
                        <Button size="sm" aria-label="Duplicate box" icon={Copy} disabled={isLocked()} data-duplicate-box onclick={duplicateSelectedBox}><span class="box-action">Duplicate</span></Button>
                      </span>
                      <Button size="sm" aria-label="Delete box" icon={Trash} disabled={isLocked()} onclick={removeBox}><span class="box-action">Delete box</span></Button>
                    </div>
                  </div>
                ) : null}
                {draft.get().length ? (
                  <ul class="boxes scroll-shade" onpointerleave={() => hovered.set(null)}>
                    <Index each={draft.get()}>
                      {(b, i) => (
                        <li>
                          <button type="button" class:on={selected.get() === i} aria-current={selected.get() === i ? 'true' : undefined} aria-label={`${className(b().class)} ${boxDimensions(b())} pixels`} onpointerenter={(e) => e.pointerType !== 'touch' && hovered.set(i)} onclick={() => selected.set(selected.peek() === i ? null : i)}>
                            <span class="sw" style:background={classColor(b().class)}></span><span class="cn truncate">{className(b().class)}</span>{' '}<span class="sz num">{boxDimensions(b())}</span>
                          </button>
                        </li>
                      )}
                    </Index>
                  </ul>
                ) : isEmptyModelProposal(img.get()) && !dirty.get() ? (
                  <p class="none">No boxes proposed. Confirm empty frame if nothing is here, or draw missed boxes on the image.</p>
                ) : <p class="none">Saving without boxes marks this as a background image.</p>}
              </section>

              <section>
                <Field label="Ask the agent again" for={`${uid}-note`} hint="New boxes replace the labels on this image only.">
                  <Input id={`${uid}-note`} bind:value={note} placeholder="What should it do differently?" autocomplete="off" />
                </Field>
                <Gate reason={askWhy.get()}>{(why) => <Button icon={Sparkles} loading={asking.get()} disabled={!!why()} aria-describedby={why()} onclick={ask}>Ask {props.choice.agent?.name ?? 'the agent'}</Button>}</Gate>
                {askWhy.get() && askWhy.get() !== locked.get() ? <p class="why" data-gate-why>{askWhy.get()}</p> : null}
              </section>

              <section class="foot"><Button variant="danger" icon={Trash} disabled={agentBusy.get()} onclick={openRemove}>Remove image</Button></section>
            </aside>
          </div>
        ) : null}
      </Dialog>

      <Dialog
        open={!!leaving.get()} title="Save your changes?" description={leaveDescription(img.get()?.file, agentBusy.get(), elsewhere.get(), img.get()?.id !== readyImage.get())}
        size="sm" onclose={() => leaving.set(null)}
        footer={() => (<><Button disabled={leaveSaving.get()} onclick={() => answer('discard')}>Discard changes</Button><Button variant="primary" loading={saving.get()} disabled={isLocked()} onclick={() => answer('save')}>Save</Button></>)}
      />

      <Dialog
        open={!!removing.get()} title={`Remove ${removing.get()?.file ?? 'this image'}?`}
        description="Its labels go with it. An uploaded file is deleted; an image added from a folder stays on disk."
        size="sm" status={removeStatus} onbeforeclose={() => !removeBusy.peek()} onclose={() => removing.set(null)}
        footer={() => (<><Button disabled={removeBusy.get()} onclick={() => removing.set(null)}>Keep it</Button><Button variant="destructive" icon={Trash} loading={removeBusy.get()} onclick={remove}>Remove image</Button></>)}
      />
    </>
  );
}

css`
  @media (min-width: 768px) { :global(dialog.lg.label-editor) { width: min(1160px, calc(100vw - 48px)); max-height: calc(100dvh - 48px); } }
  .ed { display: grid; grid-template-columns: minmax(0, 1fr) 280px; gap: var(--space-4); }
  .stage { display: grid; grid-template-columns: minmax(0, 1fr); align-self: start; align-content: start; gap: var(--space-2); min-width: 0; }
  .canvas-box { height: min(576px, calc(100dvh - 324px)); min-height: 240px; }
  .canvas-box:focus-visible { outline: var(--size-focus-ring) solid var(--focus); outline-offset: var(--size-focus-offset); border-radius: var(--radius-md); }
  @media (min-width: 768px) { .stage { padding-bottom: var(--space-2); } }
  .touch-edit { display: flex; align-items: center; gap: var(--space-3); }
  .touch-edit :global(.btn) { min-width: 64px; min-height: 44px; }
  .draw-tip, .pos, .sz { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .nav { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-1); min-height: var(--control-sm); }
  .pos { min-width: 72px; text-align: center; }
  .tip, .lock { margin-left: var(--space-2); font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .lock { display: inline-flex; align-items: center; gap: var(--space-2); color: var(--text-secondary); }
  .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--accent-solid); flex-shrink: 0; }
  .side { display: grid; align-content: start; gap: var(--space-4); min-width: 0; }
  .side section { display: grid; gap: var(--space-2); }
  .side section + section { padding-top: var(--space-4); border-top: 1px solid var(--line-subtle); }
  h3 { font-size: var(--type-md-size); font-weight: var(--weight-semibold); }
  .head { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); }
  .tools { display: flex; align-items: center; gap: var(--space-1); }
  .tools > span, .seq-wrap { display: inline-flex; }
  .tools > span.off, .seq-wrap.off { cursor: not-allowed; }
  .tools > span.off > :global(:disabled), .seq-wrap.off > :global(:disabled) { pointer-events: none; }
  .seq-row { display: flex; align-items: center; gap: var(--space-2); }
  .hist-depth { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .meta { margin-left: var(--space-1); color: var(--text-tertiary); font-weight: var(--weight-regular); }
  .boxes { max-height: 224px; overflow-y: auto; background: var(--bg-panel); border: 1px solid var(--line-panel); border-radius: var(--radius-md); }
  .boxes button:focus-visible { outline-offset: -2px; }
  .boxes button { display: grid; grid-template-columns: 8px minmax(0, 1fr) auto; align-items: center; gap: var(--space-2); width: 100%; height: 28px; padding: 0 var(--space-2); border-radius: var(--radius-sm); text-align: left; }
  .boxes button.on { background: var(--bg-selected); box-shadow: inset 3px 0 var(--accent-line); border-radius: 0; font-weight: var(--weight-medium); }
  .sw { width: 8px; height: 8px; border-radius: 2px; }
  .why, .state, .none { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .sel { display: grid; gap: var(--space-2); padding: var(--space-3); border: 1px solid var(--line-default); border-radius: var(--radius-md); background: var(--bg-inset); }
  .sel :global(.field) { width: 100%; }
  .sel-actions { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); }
  .foot { justify-items: start; }
  .state { margin-right: auto; align-self: center; }
  @media (hover: hover) { .boxes button:hover:not(.on) { background: var(--bg-hover); } }
  @media (any-pointer: coarse) {
    .boxes button, .nav :global(.btn), .head :global(.btn), .sel-actions :global(.btn), .seq-row :global(.btn), :global(dialog.label-editor footer .btn) { --h: 44px; min-height: 44px; }
    .nav :global(.btn), .tools :global(.btn) { min-width: 44px; }
  }
  @media (max-width: 767px) {
    .ed { grid-template-columns: minmax(0, 1fr); gap: var(--space-2); }
    .side { gap: var(--space-2); }
    .canvas-box { width: 100%; height: auto; aspect-ratio: var(--image-ratio); min-height: min(220px, 32dvh); max-height: min(56dvh, 420px); }
    .nav { justify-content: center; gap: var(--space-1); }
    .pos { min-width: 0; }
    .nav :global(.next-unlabeled) { margin-left: auto; }
    .sel { order: -1; grid-template-columns: minmax(0, 1fr) auto; align-items: end; padding: var(--space-2); }
    .sel :global(.field) { grid-template-columns: auto minmax(0, 1fr); align-items: center; }
    .sel :global(.msg) { grid-column: 1 / -1; }
    .sel-actions { align-self: start; flex-wrap: nowrap; gap: var(--space-1); }
    .sel-actions :global(.btn) { width: 44px; padding-inline: 0; gap: 0; }
    .box-action, .tip { display: none; }
    .nav :global(.btn) { min-width: 44px; min-height: 44px; }
    .lock { margin-left: 0; }
    .state { flex-basis: 100%; }
    .state.brief { flex: 0 0 auto; }
    .tools :global(.btn) { scroll-margin-block-end: var(--space-3); }
    :global(dialog.label-editor footer) { padding-block: var(--space-2) calc(var(--space-2) + env(safe-area-inset-bottom)); }
  }
`;
