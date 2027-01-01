// Type-checks the documented JS API against the generated declarations (docs/WASM.md):
//   sh scripts/build-wasm.sh && apps/studio/node_modules/.bin/tsc -p crates/folo-wasm/demo/tsconfig.json
import init, {
  FoloClassifier,
  FoloDepth,
  FoloDetector,
  FoloObbDetector,
  FoloOmni,
  FoloPoseEstimator,
  FoloSegmenter,
  FoloSemSeg,
  FoloTracker,
  FoloWorld,
  hasWebGpu,
  inspectModelTask,
  version,
  type FoloBackend,
  type FoloClassMask,
  type FoloClassScore,
  type FoloClassShare,
  type FoloClassifierInfo,
  type FoloDepthInfo,
  type FoloDepthMap,
  type FoloDepthOptions,
  type FoloDepthPaintOptions,
  type FoloDepthResult,
  type FoloClassifyOptions,
  type FoloClassifyResult,
  type FoloDetectResult,
  type FoloDetectorInfo,
  type FoloEffectiveInference,
  type FoloFrameFitMode,
  type FoloInferencePreset,
  type FoloInferenceProfileReport,
  type FoloInferenceTask,
  type FoloNmsKind,
  type FoloOmniDetectOptions,
  type FoloPresetProfileEntry,
  type FoloProfileOptions,
  type FoloScoreRule,
  type FoloOmniAnticipateOptions,
  type FoloOmniAnticipateResult,
  type FoloOmniAnticipatedStep,
  type FoloOmniDetectResult,
  type FoloOmniInfo,
  type FoloOmniLoadOptions,
  type FoloOmniPlanAndStepResult,
  type FoloOmniPlanObjective,
  type FoloOmniPlanOptions,
  type FoloOmniPolicyInfo,
  type FoloOmniResetResult,
  type FoloOmniRlFeatureMode,
  type FoloOmniStepOptions,
  type FoloOmniStepResult,
  type FoloOmniTemporalOptions,
  type FoloOmniTemporalResult,
  type FoloKeypoint,
  type FoloMaskRle,
  type FoloModelTask,
  type FoloObbBox,
  type FoloObbDetectorInfo,
  type FoloObbOptions,
  type FoloObbResult,
  type FoloPaintOptions,
  type FoloPoseEstimatorInfo,
  type FoloPoseOptions,
  type FoloPoseResult,
  type FoloSegmentOptions,
  type FoloSegmentResult,
  type FoloSegmenterInfo,
  type FoloSemSegInfo,
  type FoloSemSegOptions,
  type FoloSemSegResult,
  type FoloTaskLoadOptions,
  type FoloTileDetectOptions,
  type FoloTrackConfig,
  type FoloTrackOptions,
  type FoloTrackedBox,
  type FoloTrackerInfo,
  type FoloTtaDetectOptions,
  type WorldActionValue,
  type WorldInfo,
  type WorldLoadOptions,
  type WorldNoiseMode,
  type WorldPlanAndStepJsResult,
  type WorldPlanOptions,
  type WorldPlanResult,
  type WorldPlanStrategy,
  type WorldStepJsResult,
  type WorldStepOptions,
} from "../../../apps/studio/public/folo-wasm/folo_wasm.js";

export async function check(bytes: Uint8Array, buffer: ArrayBuffer, img: ImageData, rgba: Uint8ClampedArray): Promise<number> {
  await init();
  const a: FoloDetector = await FoloDetector.load(bytes);
  const b = await FoloDetector.load(buffer, { backend: "cpu", modelId: "m_1", imgsz: 320, precision: "f16" });
  const c = await FoloDetector.load(bytes, { backend: "cpu", precision: "int8" });
  const preset: FoloInferencePreset = "balanced";
  const scoreRule: FoloScoreRule = "dfl-rank";
  const nmsKind: FoloNmsKind = { kind: "soft_gaussian", sigma: 0.4 };
  const r1: FoloDetectResult = await a.detect(img);
  const r2 = await b.detect(rgba, 64, 48, {
    preset,
    conf: 0.5,
    iou: 0.6,
    maxDet: 10,
    rect: true,
    fusion: "sebf",
    fusionIou: 0.75,
    score: scoreRule,
    nmsKind,
    iouAlpha: 0.0,
    iouRankBlend: 0.5,
    refineEdges: false,
    perClassConf: { 0: 0.35, 2: 0.6 },
    confInclusive: true,
    classes: ["car", 7],
    agnosticNms: true,
  });
  const r3 = await c.detect(img, undefined, undefined, { preset: "accurate", conf: 0.3, perClassConf: { 1: 0.4 } });
  const eff: FoloEffectiveInference | undefined = r1.effective;
  const nmsSigma: number | undefined = eff?.nms_sigma;
  const profTask: FoloInferenceTask = "predict";
  const profOpts: FoloProfileOptions = { budgetMs: 33.3, overridePreset: "fast", task: profTask, warmup: 1, repeats: 2 };
  const prof1: FoloInferenceProfileReport = await a.profile(profOpts);
  const prof2: FoloInferenceProfileReport = await a.profile(img, undefined, undefined, { budgetMs: 50 });
  const prof3: FoloInferenceProfileReport = await b.profile(rgba, 64, 48, { repeats: 1 });
  const prof4: FoloInferenceProfileReport = await a.profile(null, undefined, undefined, { repeats: 1 });
  // Negative type checks: profile() rejects numeric dimensions without an image and raw buffers without dimensions.
  // @ts-expect-error width/height require an image argument
  const _badProfileNull = a.profile(null, 64, 48);
  // @ts-expect-error width/height require an image argument
  const _badProfileUndef = a.profile(undefined, 64, 48);
  // @ts-expect-error raw RGBA buffer requires explicit width and height
  const _badProfileRawNoDims = a.profile(new Uint8Array(4));
  // @ts-expect-error raw RGBA buffer requires both width and height
  const _badProfileRawOneDim = a.profile(new Uint8Array(4), 1);
  void [_badProfileNull, _badProfileUndef, _badProfileRawNoDims, _badProfileRawOneDim, prof4];
  const profEntry: FoloPresetProfileEntry | undefined = prof1.presets[0];
  const tileOpts: FoloTileDetectOptions = {
    tileSize: 320,
    overlap: 0.2,
    fullImage: true,
    tileBatch: 4,
    mergeMetric: "ios",
    mergeThreshold: 0.5,
    mergeFusion: "vote",
    classAgnostic: false,
    conf: 0.25,
    iou: 0.7,
    maxDet: 100,
    perClassConf: { 0: 0.2, 1: 0.5 },
    confInclusive: true,
  };
  const r4: FoloDetectResult = await a.detectTiled(img, undefined, undefined, tileOpts);
  const r5: FoloDetectResult = await b.detectTiled(rgba, 64, 48, {
    tileWidth: 32,
    tileHeight: 32,
    mergeIou: 0.5,
    fullImagePass: false,
  });
  const ttaOpts: FoloTtaDetectOptions = {
    hflip: true,
    scales: [0.83, 1.0, 1.17],
    mergeIou: 0.6,
    mergeFusion: "sebf",
    classAgnostic: false,
    conf: 0.25,
    iou: 0.7,
    maxDet: 100,
    perClassConf: { 0: 0.3 },
    confInclusive: true,
  };
  const r6: FoloDetectResult = await a.detectTta(img, undefined, undefined, ttaOpts);
  const r7: FoloDetectResult = await b.detectTta(rgba, 64, 48);
  const info: FoloDetectorInfo = a.info();
  const backend: "webgpu" | "cpu" = r1.backend;
  const precision: "f32" | "f16" | "int8" = info.precision;
  const why: string | null = info.precisionFallback;
  const family: "folo" | "folo2" = info.family;
  const headMode: "o2m" | "o2o" = info.headMode;
  const hasO2o: boolean = info.hasO2o;
  const hasIouHead: boolean = info.hasIouHead;
  const checkpointProfile: string = info.checkpointProfile;

  const trackOpts: FoloTrackOptions = {
    highThresh: 0.5,
    lowThresh: 0.1,
    newTrackThresh: 0.6,
    matchIou: 0.2,
    secondMatchIou: 0.5,
    tentativeMatchIou: 0.3,
    trackBuffer: 30,
    minHits: 1,
    classAware: true,
    classes: info.classes,
  };
  const tracker = new FoloTracker(trackOpts);
  const defaultTracker = new FoloTracker();
  const botSort = new FoloTracker({ kind: "botsort", gmc: "sparse_block_flow", fuseScore: true, withReid: true });
  const ocSort = new FoloTracker({ kind: "ocsort", deltaT: 3, inertia: 0.2, useLowScores: true });
  // @ts-expect-error no such tracker
  const _badKind: FoloTrackOptions = { kind: "sort" };
  if (botSort.info().usesFrames) botSort.update(r1.boxes, img);
  botSort.update(r1.boxes, rgba, 64, 48);
  tracker.skipFrames(4);
  // @ts-expect-error a count, not a time as text
  tracker.skipFrames("4");
  const tracks: FoloTrackedBox[] = tracker.update(r1.boxes);
  const cfg: FoloTrackConfig = tracker.config();
  const tinfo: FoloTrackerInfo = tracker.info();
  const firstTrackId: number = tracks[0]?.track_id ?? 0;
  tracker.reset();
  tracker.free();
  defaultTracker.free();

  const task: FoloModelTask = inspectModelTask(bytes);
  const taskOpts: FoloTaskLoadOptions = { backend: "auto", modelId: "m_2", imgsz: 640, precision: "f16" };
  // @ts-expect-error int8 is for detection models
  const _badPrecision: FoloTaskLoadOptions = { precision: "int8" };
  const seg: FoloSegmenter = await FoloSegmenter.load(bytes, taskOpts);
  const segInfo: FoloSegmenterInfo = seg.info();
  const segOpts: FoloSegmentOptions = { conf: 0.4, classes: ["person", 2], masks: "rle", maskThreshold: 0.5, maskSize: 1024 };
  const seg1: FoloSegmentResult = await seg.predict(img);
  const seg2 = await seg.predict(rgba, 64, 48, segOpts);
  const outline: number[] | undefined = seg1.boxes[0]?.polygons?.[0];
  const rle: FoloMaskRle | undefined = seg2.boxes[0]?.rle;
  // @ts-expect-error presets are for detection
  const _badPreset = seg.predict(img, undefined, undefined, { preset: "fast" });
  const pose: FoloPoseEstimator = await FoloPoseEstimator.load(buffer);
  const poseInfo: FoloPoseEstimatorInfo = pose.info();
  const poseOpts: FoloPoseOptions = { iou: 0.6, maxDet: 20, perClassConf: { 0: 0.5 }, agnosticNms: true, rect: false };
  const people: FoloPoseResult = await pose.predict(img, undefined, undefined, poseOpts);
  const keypoint: FoloKeypoint | undefined = people.boxes[0]?.keypoints[0];
  const obb: FoloObbDetector = await FoloObbDetector.load(bytes, taskOpts);
  const obbInfo: FoloObbDetectorInfo = obb.info();
  const obbOpts: FoloObbOptions = { conf: 0.3, iou: 0.45, maxDet: 50, classes: ["ship"], agnosticNms: true, rect: true };
  const turned: FoloObbResult = await obb.predict(rgba, 64, 48, obbOpts);
  const ship: FoloObbBox | undefined = turned.boxes[0];
  const corner: [number, number] | undefined = ship?.corners[3];
  // @ts-expect-error masks are for segmentation
  const _badMasks = obb.predict(img, undefined, undefined, { masks: "rle" });
  const classifier: FoloClassifier = await FoloClassifier.load(buffer, { backend: "cpu", imgsz: 224 });
  const classifierInfo: FoloClassifierInfo = classifier.info();
  const classifyOpts: FoloClassifyOptions = { topK: 3 };
  const whole: FoloClassifyResult = await classifier.predict(img, undefined, undefined, classifyOpts);
  const winner: FoloClassScore | undefined = whole.top[0];
  // @ts-expect-error a classifier returns no boxes
  void whole.boxes;
  const semseg: FoloSemSeg = await FoloSemSeg.load(bytes, taskOpts);
  const semsegInfo: FoloSemSegInfo = semseg.info();
  const semsegOpts: FoloSemSegOptions = { rect: false, maskSize: 512 };
  const street: FoloSemSegResult = await semseg.predict(rgba, 64, 48, semsegOpts);
  const largest: FoloClassShare | undefined = street.classes[0];
  const mask: FoloClassMask = street.mask;
  const classAt: number | undefined = mask.data[3 * mask.width + 5];
  const paint: FoloPaintOptions = { opacity: 0.6, colors: semsegInfo.colors, classes: ["road", 3] };
  const ctx = new OffscreenCanvas(img.width, img.height).getContext("2d")!;
  ctx.putImageData(new ImageData(semseg.overlayRgba(mask, img), img.width), 0, 0);
  ctx.putImageData(new ImageData(semseg.overlayRgba(mask, rgba, 64, 48, paint), 64, 48), 0, 0);
  ctx.putImageData(new ImageData(semseg.colorize(mask, paint), mask.width), 0, 0);
  // @ts-expect-error a mask needs its size
  const _badMask = () => semseg.colorize(mask.data);
  void [_badMask, semsegInfo.task, largest?.fraction, largest?.pixels, classAt];
  const estimator: FoloDepth = await FoloDepth.load(bytes, taskOpts);
  const depthInfo: FoloDepthInfo = estimator.info();
  const depthOpts: FoloDepthOptions = { rect: false, mapSize: 512 };
  const room: FoloDepthResult = await estimator.predict(rgba, 64, 48, depthOpts);
  const depth: FoloDepthMap = room.depth;
  const metres: number | undefined = depth.data[3 * depth.width + 5];
  const depthPaint: FoloDepthPaintOptions = { colormap: "inferno", range: depthInfo.depthRange, opacity: 0.6 };
  ctx.putImageData(new ImageData(estimator.colorize(depth), depth.width), 0, 0);
  ctx.putImageData(new ImageData(estimator.overlayRgba(depth, img, undefined, undefined, depthPaint), img.width), 0, 0);
  const measured = { width: 2, height: 1, data: Float32Array.of(1, 2.5) };
  ctx.putImageData(new ImageData(estimator.colorize(measured, depthPaint), 2), 0, 0);
  // @ts-expect-error depths are floats
  const _badDepth = () => estimator.colorize({ ...measured, data: new Uint8Array(2) });
  // @ts-expect-error no such colours
  const _badColormap: FoloDepthPaintOptions = { colormap: "jet" };
  void [_badDepth, _badColormap, depthInfo.task, metres, depth.minDepth, depth.maxDepth, depth.meanDepth, room.backend];
  void [_badMasks, obbInfo.task, ship?.angle, corner?.[0], classifierInfo.classes, winner?.name, winner?.score];
  ocSort.update(turned.boxes);
  ocSort.update(seg1.boxes);
  botSort.update(people.boxes, img);
  void [task, _badKind, _badPrecision, _badPreset, segInfo.numProtos, poseInfo.kptShape[0], outline, rle?.size[1]];
  void [keypoint?.[2], seg1.backend, people.timing.total_ms, seg.backend];
  for (const model of [seg, pose, obb, classifier, semseg, estimator, botSort, ocSort]) model.free();

  const worldOpts: WorldLoadOptions = {
    backend: "auto",
    precision: "auto",
    solver: "midpoint",
    denoiseSteps: 2,
    seed: 42,
  };
  const world: FoloWorld = await FoloWorld.load(bytes, worldOpts);
  const world2: FoloWorld = await FoloWorld.load(buffer);
  const world3: FoloWorld = await FoloWorld.loadWithVae(bytes, buffer, worldOpts);
  const world4: FoloWorld = await FoloWorld.load(bytes, { ...worldOpts, vaeBytes: buffer });
  const worldBackend: FoloBackend = world.backend();
  const worldInfo: WorldInfo = world.info();
  const isLatent: boolean = worldInfo.latentSpace;
  const memCh: number = worldInfo.memoryChannels;
  const envInit: Uint8Array = world.resetEnv("arena", 42);
  world.resetRgba(rgba, 64, 48);
  world.resetRgba(rgba, 64, 48, 7);
  world.resetRgba([rgba, envInit], 64, 48, 9);
  const stepOpts: WorldStepOptions = { solver: "heun", denoiseSteps: 2, cfgScale: 1.5 };
  world.setSampleConfig(stepOpts);
  const snap: number = world.fork();
  const ws1: WorldStepJsResult = await world.step(1, stepOpts);
  const ws2: WorldStepJsResult = await world.step([0.25, -0.5]);
  const ws3: WorldStepJsResult = await world.step(new Float32Array([0.1, 0.2]));
  const planStrategy: WorldPlanStrategy = "beam";
  const noiseMode: WorldNoiseMode = "shared";
  const planOpts: WorldPlanOptions = {
    strategy: planStrategy,
    horizon: 3,
    branches: 8,
    beamWidth: 2,
    iterations: 2,
    elites: 2,
    temperature: 1.0,
    discount: 0.99,
    terminalPenalty: 0.5,
    survivalWeighting: true,
    warmStart: true,
    actionRepeat: 1,
    initStd: 0.5,
    minStd: 0.05,
    momentum: 0.25,
    noiseMode,
    seed: 7,
    solver: "euler",
    denoiseSteps: 1,
    cfgScale: 1.0,
  };
  const planRes: WorldPlanResult = await world.plan(planOpts);
  const planAct: WorldActionValue = planRes.action;
  const planStep: WorldPlanAndStepJsResult = await world.planAndStep({ strategy: "cem", horizon: 2 }, stepOpts);
  world.resetPlanner();
  world.restore(snap);
  world.dropSnapshot(snap);
  world.free();
  world2.free();
  world3.free();
  world4.free();

  const omniOpts: FoloOmniLoadOptions = {
    backend: "auto",
    precision: "auto",
    solver: "euler",
    denoiseSteps: 2,
    seed: 42,
    maxSnapshots: 16,
  };
  const omni: FoloOmni = await FoloOmni.load(bytes, omniOpts);
  const omniLatent: FoloOmni = await FoloOmni.load(buffer, { ...omniOpts, vaeBytes: buffer });
  const omniBackend: FoloBackend = omni.backend();
  const omniInfo: FoloOmniInfo = omni.info();
  const omniSupportsPlanning: boolean = omniInfo.supportsPlanning;
  const fitMode: FoloFrameFitMode = "letterbox";
  const omniDetOpts: FoloOmniDetectOptions = { conf: 0.25, fitMode };
  const omniDet: FoloOmniDetectResult = await omni.detect(img, undefined, undefined, omniDetOpts);
  const omniInit: FoloOmniResetResult = omni.resetEnv("arena", 42);
  const omniResetImg: FoloOmniResetResult = omni.resetRgba(rgba, 64, 48, 7);
  const omniStepOpts: FoloOmniStepOptions = { solver: "euler", denoiseSteps: 1, conf: 0.25, decodeAnticipated: true };
  const omniSnap: number = omni.fork();
  const omniStep: FoloOmniStepResult = await omni.step(1, omniStepOpts);
  const omniTempOpts: FoloOmniTemporalOptions = { conf: 0.25, usePredictiveFusion: true, fitMode };
  const omniTemp: FoloOmniTemporalResult = await omni.detectNext(rgba, 64, 48, 1, omniTempOpts);
  const omniPassiveOpts: FoloOmniAnticipateOptions = { conf: 0.25, solver: "euler", denoiseSteps: 1 };
  const omniPassive: FoloOmniAnticipateResult = await omni.anticipatePassive(3, omniPassiveOpts);
  const omniPassiveStep: FoloOmniAnticipatedStep | undefined = omniPassive.steps[0];
  const omniObjectives: FoloOmniPlanObjective[] = [
    { kind: "neural_reward", weight: 1.0 },
    { kind: "neuralReward", weight: 0.5 },
    { kind: "approach", actor_class: "player", target_class: "goal", weight: 1.0 },
    { kind: "approach", actorClass: "player", targetClass: "goal", weight: 1.0 },
    { kind: "avoid", actorClass: "player", hazardClass: "hazard", minDistNorm: 0.2, penalty: 2.0 },
    { kind: "avoid", actor_class: "player", hazard_class: "hazard", min_dist_norm: 0.2, penalty: 2.0 },
    { kind: "align_axis", actor_class: "player", target_class: "goal", axis: "x", weight: 1.0 },
    { kind: "alignAxis", actorClass: "player", targetClass: "goal", axis: "y", weight: 1.0 },
    { kind: "keep_visible", class_name: "goal", bonus: 0.5 },
    { kind: "keepVisible", className: "goal", bonus: 0.5 },
  ];
  // Negative type checks: required fields must not be omitted on objective variants.
  // @ts-expect-error approach requires actorClass/targetClass (or actor_class/target_class)
  const _badApproach: FoloOmniPlanObjective = { kind: "approach" };
  // @ts-expect-error avoid requires hazardClass and minDistNorm
  const _badAvoid: FoloOmniPlanObjective = { kind: "avoid", actorClass: "player", penalty: 1.0 };
  // @ts-expect-error align_axis requires axis
  const _badAlign: FoloOmniPlanObjective = { kind: "align_axis", actorClass: "player", targetClass: "goal" };
  // @ts-expect-error keep_visible requires className or class_name
  const _badKeep: FoloOmniPlanObjective = { kind: "keep_visible", bonus: 1.0 };
  void [_badApproach, _badAvoid, _badAlign, _badKeep];
  const omniPolicyInfo: FoloOmniPolicyInfo = omni.loadPolicyFromBytes(bytes);
  const omniPolicyMode: FoloOmniRlFeatureMode = omniPolicyInfo.featureMode;
  const omniUsesRelations: boolean = omniPolicyMode === "object_relations";
  const omniHasPolicy: boolean = omni.hasPolicy();
  const omniPolicyAct1: WorldActionValue = omni.selectPolicyAction();
  const omniPolicyAct2: WorldActionValue = omni.selectPolicyAction(false, 42);
  const omniPlanOpts: FoloOmniPlanOptions = {
    strategy: "beam",
    horizon: 2,
    beamWidth: 2,
    objectives: omniObjectives,
    valueWeight: 1.0,
    policyPriorFraction: 0.25,
    policyPriorWeight: 0.15,
    fastFuturePrior: true,
    fastFutureRlFeatures: true,
  };
  const omniPlanStep: FoloOmniPlanAndStepResult = await omni.planAndStep(omniPlanOpts);
  omni.clearPolicy();
  omni.setSampleConfig(stepOpts);
  omni.resetPlanner();
  omni.restore(omniSnap);
  omni.dropSnapshot(omniSnap);
  omni.free();
  omniLatent.free();

  a.free();
  b.free();
  c.free();
  return r1.boxes.length + r2.timing.total_ms + r3.image.width + r4.boxes.length + r5.boxes.length
    + r6.boxes.length + r7.boxes.length + info.classes.length + backend.length
    + precision.length + (why ?? "").length + family.length + headMode.length
    + (hasO2o ? 1 : 0) + (hasIouHead ? 1 : 0) + checkpointProfile.length + (eff?.imgsz ?? 0) + (nmsSigma ?? 0)
    + prof1.presets.length + prof2.recommended.length + prof3.selected.length + (profEntry?.median_ms ?? 0)
    + firstTrackId + cfg.trackBuffer + tinfo.frameId
    + worldBackend.length + worldInfo.params + (isLatent ? 1 : 0) + memCh + envInit.length
    + ws1.rgba.length + ws2.step + (ws3.realRgba?.length ?? 0) + planRes.branchesEvaluated
    + (typeof planAct === "number" ? planAct : planAct.length) + planStep.plan.planningMs
    + planStep.step.rgba.length + omniBackend.length + omniInfo.params + (omniSupportsPlanning ? 1 : 0)
    + omniDet.boxes.length + omniInit.rgba.length + omniResetImg.rgba.length
    + omniStep.anticipatedDetections.length + omniTemp.detections.length
    + (omniPassiveStep?.detections.length ?? 0) + omniPlanStep.plan.planningMs
    + omniPolicyInfo.twohotBins + omniPolicyMode.length + (omniHasPolicy ? 1 : 0) + Number(omniUsesRelations)
    + (typeof omniPolicyAct1 === "number" ? omniPolicyAct1 : omniPolicyAct1.length)
    + (typeof omniPolicyAct2 === "number" ? omniPolicyAct2 : omniPolicyAct2.length)
    + (hasWebGpu() ? 1 : 0) + version().length
    + (a.backend === "cpu" ? 0 : 1);
}
