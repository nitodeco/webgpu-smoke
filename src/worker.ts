import {
  createAutoResolutionController,
  INITIAL_AUTO_RESOLUTION,
  type AutoResolutionController,
} from "./autoResolution";
import {
  getCameraBasis,
  getDirection,
  type CameraBasis,
  type Orbit,
  type Vector,
} from "./gpu/camera";
import { createRenderer, type Renderer } from "./gpu/renderer";
import { createResampler, type Resampler } from "./gpu/resample";
import { createSimulation, type GridSize, type Simulation } from "./gpu/simulation";
import {
  createPlaceholderSceneTextures,
  loadSceneTextures,
  type SceneTextures,
} from "./gpu/textures";
import { createGpuTimer, type GpuTimer } from "./gpu/timer";
import {
  clampCenterToDomain,
  clampObstacleToDomain,
  DEFAULT_BOX_HALF_EXTENTS,
  DEFAULT_OBSTACLE_MATERIAL,
  DEFAULT_OBSTACLE_SIZE,
  getCameraRay,
  intersectPlane,
  MAX_OBSTACLES,
  pickObstacle,
  type Obstacle,
  type ObstacleWithVelocity,
  type Ray,
} from "./obstacles";
import type { MainMessage, WorkerMessage } from "./protocol";
import {
  createSceneObstacles,
  DEFAULT_SCENE_ID,
  getSceneById,
  getSceneEmitterParams,
  type SceneId,
} from "./scenes";
import { AUTO_RESOLUTION, type Resolution, type Settings } from "./settings";

type Engine = {
  device: GPUDevice;
  context: GPUCanvasContext;
  format: GPUTextureFormat;
  maybeTimer: GpuTimer | undefined;
  resampler: Resampler;
  sceneTextures: SceneTextures;
  simulation: Simulation;
  renderer: Renderer;
};

type DragState =
  | { mode: "orbit" }
  | {
      mode: "obstacle";
      obstacleId: number;
      isVertical: boolean;
      planePoint: Vector;
      planeNormal: Vector;
      grabOffset: Vector;
    };

type PendingResize = {
  resolution: number;
  isPreservingState: boolean;
};

type RetiredResources = {
  simulation: Simulation;
  renderer: Renderer;
  sourceStateIndex: 0 | 1;
  isPreservingState: boolean;
};

type WorkerState = {
  maybeEngine: Engine | undefined;
  maybeCanvas: OffscreenCanvas | undefined;
  maybeSettings: Settings | undefined;
  orbit: Orbit;
  cameraTargetHeight: number;
  displaySize: [number, number];
  stateIndex: 0 | 1;
  frame: number;
  timeInSeconds: number;
  lastTimestampInMs: number;
  statsWindowStartInMs: number;
  statsFrameCount: number;
  maybeGpuTimeInMs: number | undefined;
  framesInFlight: number;
  activeSceneId: SceneId;
  obstacles: Obstacle[];
  nextObstacleId: number;
  maybeSelectedObstacleId: number | undefined;
  previousCenterByObstacleId: Map<number, Vector>;
  maybeDrag: DragState | undefined;
  currentResolution: number;
  maybePendingResize: PendingResize | undefined;
  engineGeneration: number;
  autoResolution: AutoResolutionController;
};

type MessageByType = { [Message in MainMessage as Message["type"]]: Message };

type Handlers = { [Type in keyof MessageByType]: (message: MessageByType[Type]) => void };

const DOMAIN_WIDTH_IN_UNITS = 4;
const HEIGHT_TO_WIDTH_RATIO = 1.5;
const VORTICITY_REFERENCE_CELLS_PER_UNIT = 64;
const MAX_STEP_IN_SECONDS = 1 / 30;
const TARGET_FRAME_IN_SECONDS = 1 / 60;
const MAX_SUBSTEPS = 4;
const TARGET_TRAVEL_IN_CELLS = 2.2;
const CONFINEMENT_SCALE = 0.6;
const MIN_THERMAL_LIFT = 0.25;
const STATS_INTERVAL_IN_MS = 500;
const MS_PER_SECOND = 1_000;
const MAX_FRAMES_IN_FLIGHT = 2;
const FIELD_OF_VIEW_IN_RADIANS = Math.PI / 4;
const ORBIT_RADIANS_PER_PIXEL = 0.005;
const ZOOM_PER_WHEEL_UNIT = 0.001;
const MIN_DISTANCE = 1;
const MAX_DISTANCE = 12;
const MAX_ELEVATION_IN_RADIANS = 1.5;
const DEFAULT_CAMERA_TARGET_HEIGHT = 0.45;
const FLOOR_HEIGHT = -1 / 2;
const CAMERA_FLOOR_CLEARANCE = 0.05;
const MAX_CAMERA_TARGET_HEIGHT = FLOOR_HEIGHT + DOMAIN_WIDTH_IN_UNITS * HEIGHT_TO_WIDTH_RATIO;
const NOISE_PERIOD_IN_FRAMES = 64;
const DEGREES_TO_RADIANS = Math.PI / 180;
const MAX_OBSTACLE_SPEED_IN_UNITS_PER_SECOND = 3;
const MIN_HORIZONTAL_LENGTH = 1e-4;
const HORIZONTAL_PLANE_NORMAL: Vector = [0, 1, 0];
const FALLBACK_VERTICAL_PLANE_NORMAL: Vector = [0, 0, 1];
const ZERO_VECTOR: Vector = [0, 0, 0];
const NEW_OBSTACLE_HEIGHT = 0.04;
const NEW_OBSTACLE_OFFSET_RADIUS = 0.14;
const GOLDEN_ANGLE_IN_RADIANS = 2.399_963;
const WIND_GUST_PRIMARY_AMPLITUDE = 0.28;
const WIND_GUST_SECONDARY_AMPLITUDE = 0.17;
const WIND_GUST_PRIMARY_FREQUENCY = 0.73;
const WIND_GUST_SECONDARY_FREQUENCY = 1.61;
const WIND_GUST_SECONDARY_PHASE = 1.2;
const WIND_GUST_ANGLE_IN_RADIANS = 0.21;
const WIND_GUST_ANGLE_PRIMARY_WEIGHT = 0.6;
const WIND_GUST_ANGLE_SECONDARY_WEIGHT = 0.4;
const WIND_GUST_ANGLE_PRIMARY_FREQUENCY = 0.47;
const WIND_GUST_ANGLE_PRIMARY_PHASE = 0.5;
const WIND_GUST_ANGLE_SECONDARY_FREQUENCY = 1.13;
const WIND_GUST_ANGLE_SECONDARY_PHASE = 2.1;

const state: WorkerState = {
  maybeEngine: undefined,
  maybeCanvas: undefined,
  maybeSettings: undefined,
  orbit: { azimuth: 0.7, elevation: 0.16, distance: 3.6 },
  cameraTargetHeight: DEFAULT_CAMERA_TARGET_HEIGHT,
  displaySize: [1, 1],
  stateIndex: 0,
  frame: 0,
  timeInSeconds: 0,
  lastTimestampInMs: 0,
  statsWindowStartInMs: 0,
  statsFrameCount: 0,
  maybeGpuTimeInMs: undefined,
  framesInFlight: 0,
  activeSceneId: DEFAULT_SCENE_ID,
  obstacles: [],
  nextObstacleId: 1,
  maybeSelectedObstacleId: undefined,
  previousCenterByObstacleId: new Map(),
  maybeDrag: undefined,
  currentResolution: INITIAL_AUTO_RESOLUTION,
  maybePendingResize: undefined,
  engineGeneration: 0,
  autoResolution: createAutoResolutionController(),
};

const post = (message: WorkerMessage) => {
  self.postMessage(message);
};

const postObstacles = () => {
  post({
    type: "obstacles",
    obstacles: state.obstacles,
    maybeSelectedId: state.maybeSelectedObstacleId,
  });
};

const getCellsPerUnit = ([width]: GridSize): number => width / DOMAIN_WIDTH_IN_UNITS;

const getBoxExtent = (size: GridSize): Vector => {
  const [width, height, depth] = size;
  const cellsPerUnit = getCellsPerUnit(size);

  return [width / cellsPerUnit / 2, height / cellsPerUnit / 2, depth / cellsPerUnit / 2];
};

const getBoxCenterY = ([, halfHeight]: Vector): number => FLOOR_HEIGHT + halfHeight;

const clampVelocity = ([vx, vy, vz]: Vector): Vector => {
  const speed = Math.hypot(vx, vy, vz);

  if (speed <= MAX_OBSTACLE_SPEED_IN_UNITS_PER_SECOND || speed === 0) {
    return [vx, vy, vz];
  }

  const scaleFactor = MAX_OBSTACLE_SPEED_IN_UNITS_PER_SECOND / speed;

  return [vx * scaleFactor, vy * scaleFactor, vz * scaleFactor];
};

const createObstacleDrag = (
  obstacle: Obstacle,
  ray: Ray,
  camera: CameraBasis,
  isVertical: boolean,
): DragState => {
  const [fx, , fz] = camera.forward;
  const horizontalLength = Math.hypot(fx, fz);
  const verticalPlaneNormal: Vector =
    horizontalLength > MIN_HORIZONTAL_LENGTH
      ? [fx / horizontalLength, 0, fz / horizontalLength]
      : FALLBACK_VERTICAL_PLANE_NORMAL;
  const planeNormal = isVertical ? verticalPlaneNormal : HORIZONTAL_PLANE_NORMAL;
  const maybeHit = intersectPlane(ray, obstacle.center, planeNormal);
  const [cx, cy, cz] = obstacle.center;
  const [hitX, hitY, hitZ] = maybeHit ?? obstacle.center;
  const grabOffset: Vector = isVertical ? [0, cy - hitY, 0] : [cx - hitX, 0, cz - hitZ];

  return {
    mode: "obstacle",
    obstacleId: obstacle.id,
    isVertical,
    planePoint: obstacle.center,
    planeNormal,
    grabOffset,
  };
};

const getPointerRay = (ndcX: number, ndcY: number) => {
  const [displayWidth, displayHeight] = state.displaySize;
  const aspect = displayWidth / Math.max(displayHeight, 1);
  const camera = getCameraBasis(state.orbit, [0, state.cameraTargetHeight, 0]);
  const ray = getCameraRay(camera, ndcX, ndcY, aspect, Math.tan(FIELD_OF_VIEW_IN_RADIANS / 2));

  return { camera, ray };
};

const computeObstaclesWithVelocity = (
  dtInSeconds: number,
  isStepping: boolean,
): ObstacleWithVelocity[] => {
  const activeIds = new Set(state.obstacles.map((obstacle) => obstacle.id));

  for (const existingId of state.previousCenterByObstacleId.keys()) {
    if (!activeIds.has(existingId)) {
      state.previousCenterByObstacleId.delete(existingId);
    }
  }

  return state.obstacles.map((obstacle) => {
    const maybePreviousCenter = state.previousCenterByObstacleId.get(obstacle.id);
    const [cx, cy, cz] = obstacle.center;
    const [previousX, previousY, previousZ] = maybePreviousCenter ?? obstacle.center;
    const velocity: Vector =
      isStepping && maybePreviousCenter && dtInSeconds > 0
        ? clampVelocity([
            (cx - previousX) / dtInSeconds,
            (cy - previousY) / dtInSeconds,
            (cz - previousZ) / dtInSeconds,
          ])
        : ZERO_VECTOR;
    state.previousCenterByObstacleId.set(obstacle.id, obstacle.center);

    return { ...obstacle, velocity };
  });
};

const getGridSize = (resolution: number): GridSize => [
  resolution,
  Math.round(resolution * HEIGHT_TO_WIDTH_RATIO),
  resolution,
];

const getWindVelocity = (
  settings: Settings,
  cellsPerUnit: number,
  timeInSeconds: number,
): Vector => {
  if (settings.windSpeed <= 0) {
    return ZERO_VECTOR;
  }

  const gustSpeedFactor =
    1 +
    settings.windGustiness *
      (WIND_GUST_PRIMARY_AMPLITUDE * Math.sin(timeInSeconds * WIND_GUST_PRIMARY_FREQUENCY) +
        WIND_GUST_SECONDARY_AMPLITUDE *
          Math.sin(timeInSeconds * WIND_GUST_SECONDARY_FREQUENCY + WIND_GUST_SECONDARY_PHASE));
  const gustAngleOffset =
    settings.windGustiness *
    WIND_GUST_ANGLE_IN_RADIANS *
    (WIND_GUST_ANGLE_PRIMARY_WEIGHT *
      Math.sin(timeInSeconds * WIND_GUST_ANGLE_PRIMARY_FREQUENCY + WIND_GUST_ANGLE_PRIMARY_PHASE) +
      WIND_GUST_ANGLE_SECONDARY_WEIGHT *
        Math.sin(
          timeInSeconds * WIND_GUST_ANGLE_SECONDARY_FREQUENCY + WIND_GUST_ANGLE_SECONDARY_PHASE,
        ));
  const azimuthInRadians = settings.windAzimuth * DEGREES_TO_RADIANS + gustAngleOffset;
  const speedInCellsPerSecond = Math.max(0, settings.windSpeed * gustSpeedFactor) * cellsPerUnit;

  return [
    Math.cos(azimuthInRadians) * speedInCellsPerSecond,
    0,
    Math.sin(azimuthInRadians) * speedInCellsPerSecond,
  ];
};

const getSubstepCount = (settings: Settings, dtInSeconds: number): number => {
  const thermalLift = Math.max(
    settings.emitterTemperature,
    settings.densityWeight,
    MIN_THERMAL_LIFT,
  );
  const buoyancySpeedInUnitsPerSecond = Math.sqrt(2 * settings.buoyancy * thermalLift);
  const maxWindSpeedInUnitsPerSecond =
    settings.windSpeed *
    (1 + settings.windGustiness * (WIND_GUST_PRIMARY_AMPLITUDE + WIND_GUST_SECONDARY_AMPLITUDE));
  const speedInUnitsPerSecond = Math.max(
    settings.emitterSpeed,
    buoyancySpeedInUnitsPerSecond,
    maxWindSpeedInUnitsPerSecond,
  );
  const byTime = Math.ceil(dtInSeconds / MAX_STEP_IN_SECONDS);
  const byCfl = Math.ceil(
    (dtInSeconds * speedInUnitsPerSecond * state.currentResolution) /
      (DOMAIN_WIDTH_IN_UNITS * TARGET_TRAVEL_IN_CELLS),
  );

  return Math.min(MAX_SUBSTEPS, Math.max(1, byTime, byCfl));
};

const getNextStateIndex = (stateIndex: 0 | 1, steps: number): 0 | 1 =>
  (stateIndex + steps) % 2 === 0 ? 0 : 1;

const applyCanvasSize = () => {
  const { maybeCanvas, maybeSettings: settings } = state;

  if (!maybeCanvas || !settings) {
    return;
  }

  const [width, height] = state.displaySize;
  maybeCanvas.width = Math.max(1, Math.round(width * settings.renderScale));
  maybeCanvas.height = Math.max(1, Math.round(height * settings.renderScale));
};

const getInitialResolution = (resolution: Resolution): number =>
  resolution === AUTO_RESOLUTION ? INITIAL_AUTO_RESOLUTION : resolution;

const buildEngine = (
  device: GPUDevice,
  context: GPUCanvasContext,
  format: GPUTextureFormat,
  resolution: number,
  sceneTextures: SceneTextures,
): Engine => {
  const simulation = createSimulation(device, getGridSize(resolution));

  return {
    device,
    context,
    format,
    maybeTimer: createGpuTimer(device),
    resampler: createResampler(device),
    sceneTextures,
    simulation,
    renderer: createRenderer(
      device,
      format,
      simulation.scalars,
      simulation.obstaclesBuffer,
      simulation.size,
      sceneTextures,
    ),
  };
};

const destroyWhenWorkDone = async (
  device: GPUDevice,
  simulation: Simulation,
  renderer: Renderer,
) => {
  await device.queue.onSubmittedWorkDone();
  simulation.destroy();
  renderer.destroy();
};

const applyPendingResize = (engine: Engine): RetiredResources | undefined => {
  const maybePendingResize = state.maybePendingResize;

  if (!maybePendingResize) {
    return undefined;
  }

  state.maybePendingResize = undefined;
  const { resolution, isPreservingState } = maybePendingResize;
  const retired: RetiredResources = {
    simulation: engine.simulation,
    renderer: engine.renderer,
    sourceStateIndex: state.stateIndex,
    isPreservingState,
  };
  const simulation = createSimulation(engine.device, getGridSize(resolution));
  engine.simulation = simulation;
  engine.renderer = createRenderer(
    engine.device,
    engine.format,
    simulation.scalars,
    simulation.obstaclesBuffer,
    simulation.size,
    engine.sceneTextures,
  );
  state.currentResolution = resolution;
  state.stateIndex = 0;
  state.engineGeneration += 1;
  state.maybeGpuTimeInMs = undefined;

  if (!isPreservingState) {
    state.timeInSeconds = 0;
  }

  return retired;
};

const queueAutoResize = (frameTimeInMs: number, timestampInMs: number) => {
  if (state.maybePendingResize || state.maybeSettings?.resolution !== AUTO_RESOLUTION) {
    return;
  }

  const nextResolution = state.autoResolution.recordSample(
    frameTimeInMs,
    timestampInMs,
    state.currentResolution,
  );

  if (nextResolution !== state.currentResolution) {
    state.maybePendingResize = {
      resolution: nextResolution,
      isPreservingState: true,
    };
  }
};

const writeUniforms = (
  engine: Engine,
  settings: Settings,
  substepDtInSeconds: number,
  frameDtInSeconds: number,
  isStepping: boolean,
) => {
  const cellsPerUnit = getCellsPerUnit(engine.simulation.size);
  const boxExtent = getBoxExtent(engine.simulation.size);
  const boxCenterY = getBoxCenterY(boxExtent);
  const emitterRadius = settings.emitterRadius * cellsPerUnit;
  const activeScene = getSceneById(state.activeSceneId);
  const { emitterPosition, emitterVelocity } = getSceneEmitterParams(
    activeScene,
    engine.simulation.size,
    cellsPerUnit,
    FLOOR_HEIGHT,
    settings,
    state.timeInSeconds,
  );

  const windVelocity = getWindVelocity(settings, cellsPerUnit, state.timeInSeconds);

  engine.simulation.writeParams({
    frame: state.frame,
    dt: substepDtInSeconds,
    time: state.timeInSeconds,
    vorticity:
      settings.vorticity *
      Math.sqrt(cellsPerUnit / VORTICITY_REFERENCE_CELLS_PER_UNIT) *
      CONFINEMENT_SCALE,
    buoyancy: settings.buoyancy * cellsPerUnit,
    densityWeight: settings.densityWeight,
    densityDecay: settings.densityDecay,
    temperatureDecay: settings.cooling,
    emitterPosition,
    emitterRadius,
    emitterVelocity,
    emitterDensity: 1,
    emitterTemperature: settings.emitterTemperature,
    cellsPerUnit,
    windVelocity,
    hasObstacles: state.obstacles.length > 0,
  });

  engine.simulation.writeObstacles(
    computeObstaclesWithVelocity(frameDtInSeconds, isStepping),
    boxExtent,
    boxCenterY,
    state.maybeSelectedObstacleId,
  );

  const camera = getCameraBasis(state.orbit, [0, state.cameraTargetHeight, 0]);
  const canvas = engine.context.canvas;

  engine.renderer.writeView({
    cameraPosition: camera.position,
    cameraRight: camera.right,
    cameraUp: camera.up,
    cameraForward: camera.forward,
    tanHalfFov: Math.tan(FIELD_OF_VIEW_IN_RADIANS / 2),
    lightDirection: getDirection(
      settings.lightAzimuth * DEGREES_TO_RADIANS,
      settings.lightElevation * DEGREES_TO_RADIANS,
    ),
    lightIntensity: settings.lightIntensity,
    extinction: settings.extinction,
    glow: settings.glow,
    stepSize: settings.stepSize,
    boxExtent,
    boxCenterY,
    noiseOffset: state.frame % NOISE_PERIOD_IN_FRAMES,
    resolution: [canvas.width, canvas.height],
  });
};

const reportStats = (engine: Engine, timestampInMs: number) => {
  state.statsFrameCount += 1;
  const elapsedInMs = timestampInMs - state.statsWindowStartInMs;

  if (elapsedInMs < STATS_INTERVAL_IN_MS) {
    return;
  }

  const [width, height, depth] = engine.simulation.size;
  post({
    type: "stats",
    stats: {
      framesPerSecond: (state.statsFrameCount * MS_PER_SECOND) / elapsedInMs,
      maybeGpuTimeInMs: state.maybeGpuTimeInMs,
      cellCount: width * height * depth,
      resolution: state.currentResolution,
      isAutoResolution: state.maybeSettings?.resolution === AUTO_RESOLUTION,
    },
  });
  state.statsFrameCount = 0;
  state.statsWindowStartInMs = timestampInMs;
};

const trackFrameCompletion = async (device: GPUDevice, shouldMeasureLatency: boolean) => {
  const submittedInMs = performance.now();
  const generation = state.engineGeneration;
  await device.queue.onSubmittedWorkDone();
  state.framesInFlight -= 1;

  if (shouldMeasureLatency && generation === state.engineGeneration) {
    const completedInMs = performance.now();
    queueAutoResize(completedInMs - submittedInMs, completedInMs);
  }
};

const renderFrame = (timestampInMs: number) => {
  const { maybeEngine, maybeSettings: settings } = state;

  if (!maybeEngine || !settings) {
    return;
  }

  if (state.framesInFlight >= MAX_FRAMES_IN_FLIGHT) {
    requestAnimationFrame(renderFrame);

    return;
  }

  const maybeRetired = applyPendingResize(maybeEngine);
  const elapsedInMs = state.lastTimestampInMs ? timestampInMs - state.lastTimestampInMs : 0;
  const elapsedInSeconds = elapsedInMs / MS_PER_SECOND;
  const dtInSeconds = Math.min(elapsedInSeconds, MAX_STEP_IN_SECONDS) * settings.timeScale;
  const isStepping = !settings.isPaused && dtInSeconds > 0;
  const substepCount = isStepping ? getSubstepCount(settings, dtInSeconds) : 1;
  const substepDtInSeconds = dtInSeconds / substepCount;
  state.lastTimestampInMs = timestampInMs;
  writeUniforms(maybeEngine, settings, substepDtInSeconds, dtInSeconds, isStepping);

  const { device, context, maybeTimer, resampler, simulation, renderer } = maybeEngine;
  const encoder = device.createCommandEncoder();

  if (maybeRetired && maybeRetired.isPreservingState) {
    const maybeSourceScalars = maybeRetired.simulation.scalars.at(maybeRetired.sourceStateIndex);
    const [targetScalars] = simulation.scalars;

    if (maybeSourceScalars) {
      const resamplePass = encoder.beginComputePass();
      resampler.encode(
        resamplePass,
        maybeSourceScalars,
        maybeRetired.simulation.velocity,
        targetScalars,
        simulation.velocity,
        simulation.size,
      );
      resamplePass.end();
    }
  }

  const computePass = encoder.beginComputePass(
    maybeTimer ? { timestampWrites: maybeTimer.computeWrites } : {},
  );
  const nextStateIndex = isStepping
    ? getNextStateIndex(state.stateIndex, substepCount)
    : state.stateIndex;

  if (isStepping) {
    for (const stepOffset of Array.from({ length: substepCount }, (_, index) => index)) {
      simulation.encodeStep(
        computePass,
        getNextStateIndex(state.stateIndex, stepOffset),
        settings.pressureCycles,
      );
    }
  }

  renderer.encodeLight(computePass, nextStateIndex);
  computePass.end();

  const renderPass = encoder.beginRenderPass({
    colorAttachments: [
      { view: context.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store" },
    ],
    ...(maybeTimer ? { timestampWrites: maybeTimer.renderWrites } : {}),
  });
  renderer.encodeRender(renderPass, nextStateIndex);
  renderPass.end();
  maybeTimer?.resolve(encoder);
  device.queue.submit([encoder.finish()]);
  state.framesInFlight += 1;
  void trackFrameCompletion(device, !maybeTimer && isStepping && !maybeRetired);

  if (maybeRetired) {
    void destroyWhenWorkDone(device, maybeRetired.simulation, maybeRetired.renderer);
  }

  const submissionGeneration = state.engineGeneration;
  const targetSubstepCount = getSubstepCount(
    settings,
    TARGET_FRAME_IN_SECONDS * settings.timeScale,
  );
  const substepScale = Math.max(1, targetSubstepCount / substepCount);
  maybeTimer?.read(({ totalInMs, computeInMs, renderInMs }) => {
    if (state.engineGeneration !== submissionGeneration) {
      return;
    }

    state.maybeGpuTimeInMs = totalInMs;

    if (isStepping) {
      queueAutoResize(computeInMs * substepScale + renderInMs, performance.now());
    }
  });

  if (isStepping) {
    state.stateIndex = nextStateIndex;
    state.timeInSeconds += dtInSeconds;
    state.frame += 1;
  }

  reportStats(maybeEngine, timestampInMs);
  requestAnimationFrame(renderFrame);
};

const loadAndApplySceneTextures = async (device: GPUDevice) => {
  try {
    const loadedTextures = await loadSceneTextures(device);
    const { maybeEngine } = state;

    if (!maybeEngine || maybeEngine.device !== device) {
      loadedTextures.destroy();

      return;
    }

    const previousTextures = maybeEngine.sceneTextures;
    maybeEngine.sceneTextures = loadedTextures;
    maybeEngine.renderer.setSceneTextures(loadedTextures);
    await device.queue.onSubmittedWorkDone();
    previousTextures.destroy();
  } catch (error: unknown) {
    console.error("Failed to load scene textures, keeping placeholder fallback:", error);
  }
};

const reportDeviceLoss = async (device: GPUDevice) => {
  const info = await device.lost;
  post({ type: "error", message: `GPU device lost: ${info.message}` });
};

const initialize = async ({ canvas, settings, width, height }: MessageByType["init"]) => {
  state.maybeCanvas = canvas;
  state.maybeSettings = settings;
  state.displaySize = [width, height];
  applyCanvasSize();

  const maybeAdapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });

  if (!maybeAdapter) {
    post({ type: "error", message: "WebGPU is not available in this browser." });

    return;
  }

  const requiredFeatures: GPUFeatureName[] = maybeAdapter.features.has("timestamp-query")
    ? ["timestamp-query"]
    : [];
  const device = await maybeAdapter.requestDevice({ requiredFeatures });
  const maybeContext = canvas.getContext("webgpu");

  if (!maybeContext) {
    post({ type: "error", message: "Could not create a WebGPU canvas context." });

    return;
  }

  const format = navigator.gpu.getPreferredCanvasFormat();
  maybeContext.configure({ device, format, alphaMode: "opaque" });
  device.addEventListener("uncapturederror", (event) => {
    post({ type: "error", message: event.error.message });
  });
  void reportDeviceLoss(device);
  const initialResolution = getInitialResolution(settings.resolution);
  state.currentResolution = initialResolution;
  state.maybeEngine = buildEngine(
    device,
    maybeContext,
    format,
    initialResolution,
    createPlaceholderSceneTextures(device),
  );
  void loadAndApplySceneTextures(device);
  const initialBoxExtent = getBoxExtent(state.maybeEngine.simulation.size);
  state.obstacles = createSceneObstacles(
    getSceneById(state.activeSceneId),
    initialBoxExtent,
    getBoxCenterY(initialBoxExtent),
  );
  state.nextObstacleId = state.obstacles.length + 1;
  state.maybeSelectedObstacleId = undefined;
  postObstacles();
  requestAnimationFrame(renderFrame);
};

const clampElevation = (elevation: number, distance: number) => {
  const minElevationInRadians = Math.asin(
    Math.min(
      1,
      Math.max(-1, (FLOOR_HEIGHT + CAMERA_FLOOR_CLEARANCE - state.cameraTargetHeight) / distance),
    ),
  );

  return Math.min(MAX_ELEVATION_IN_RADIANS, Math.max(minElevationInRadians, elevation));
};

const queueFreshSimulation = () => {
  if (!state.maybeSettings) {
    return;
  }

  state.autoResolution.reset();
  state.maybePendingResize = {
    resolution:
      state.maybeSettings.resolution === AUTO_RESOLUTION
        ? state.currentResolution
        : state.maybeSettings.resolution,
    isPreservingState: false,
  };
};

const HANDLERS: Handlers = {
  init: (message) => {
    initialize(message).catch((error: unknown) => {
      post({ type: "error", message: error instanceof Error ? error.message : String(error) });
    });
  },
  settings: ({ settings }) => {
    const maybePrevious = state.maybeSettings;
    state.maybeSettings = settings;
    applyCanvasSize();

    if (!maybePrevious || maybePrevious.resolution === settings.resolution) {
      return;
    }

    state.autoResolution.reset();

    if (
      settings.resolution !== AUTO_RESOLUTION &&
      settings.resolution !== state.currentResolution
    ) {
      state.maybePendingResize = {
        resolution: settings.resolution,
        isPreservingState: true,
      };
    }
  },
  resize: ({ width, height }) => {
    state.displaySize = [width, height];
    applyCanvasSize();
  },
  pointerDown: ({ ndcX, ndcY, isShiftKey }) => {
    const { camera, ray } = getPointerRay(ndcX, ndcY);
    const maybeHit = pickObstacle(ray, state.obstacles);
    const maybeObstacle = maybeHit
      ? state.obstacles.find((obstacle) => obstacle.id === maybeHit.id)
      : undefined;

    if (maybeObstacle && !maybeObstacle.isFixed) {
      state.maybeSelectedObstacleId = maybeObstacle.id;
      state.maybeDrag = createObstacleDrag(maybeObstacle, ray, camera, isShiftKey);
      postObstacles();

      return;
    }

    state.maybeDrag = { mode: "orbit" };
  },
  pointerMove: ({ ndcX, ndcY, deltaX, deltaY, isShiftKey }) => {
    const { maybeDrag, maybeEngine } = state;

    if (!maybeDrag) {
      return;
    }

    if (maybeDrag.mode === "orbit" && isShiftKey) {
      const [, displayHeight] = state.displaySize;
      const unitsPerPixel =
        (2 * state.orbit.distance * Math.tan(FIELD_OF_VIEW_IN_RADIANS / 2)) /
        Math.max(displayHeight, 1);
      state.cameraTargetHeight = Math.min(
        MAX_CAMERA_TARGET_HEIGHT,
        Math.max(
          FLOOR_HEIGHT + CAMERA_FLOOR_CLEARANCE,
          state.cameraTargetHeight + deltaY * unitsPerPixel,
        ),
      );
      state.orbit.elevation = clampElevation(state.orbit.elevation, state.orbit.distance);

      return;
    }

    if (maybeDrag.mode === "orbit") {
      state.orbit.azimuth -= deltaX * ORBIT_RADIANS_PER_PIXEL;
      state.orbit.elevation = clampElevation(
        state.orbit.elevation + deltaY * ORBIT_RADIANS_PER_PIXEL,
        state.orbit.distance,
      );

      return;
    }

    if (!maybeEngine) {
      return;
    }

    const maybeObstacle = state.obstacles.find((obstacle) => obstacle.id === maybeDrag.obstacleId);

    if (!maybeObstacle || maybeObstacle.isFixed) {
      state.maybeDrag = undefined;

      return;
    }

    const { camera, ray } = getPointerRay(ndcX, ndcY);

    if (maybeDrag.isVertical !== isShiftKey) {
      state.maybeDrag = createObstacleDrag(maybeObstacle, ray, camera, isShiftKey);

      return;
    }

    const maybeHit = intersectPlane(ray, maybeDrag.planePoint, maybeDrag.planeNormal);

    if (!maybeHit) {
      return;
    }

    const [cx, cy, cz] = maybeObstacle.center;
    const [ox, oy, oz] = maybeDrag.grabOffset;
    const [hitX, hitY, hitZ] = maybeHit;
    const targetCenter: Vector = maybeDrag.isVertical
      ? [cx, hitY + oy, cz]
      : [hitX + ox, cy, hitZ + oz];
    const boxExtent = getBoxExtent(maybeEngine.simulation.size);
    const clampedCenter = clampCenterToDomain(
      targetCenter,
      maybeObstacle,
      boxExtent,
      getBoxCenterY(boxExtent),
    );
    state.obstacles = state.obstacles.map((obstacle) =>
      obstacle.id === maybeObstacle.id ? { ...obstacle, center: clampedCenter } : obstacle,
    );
  },
  pointerUp: () => {
    state.maybeDrag = undefined;
  },
  zoom: ({ delta }) => {
    state.orbit.distance = Math.min(
      MAX_DISTANCE,
      Math.max(MIN_DISTANCE, state.orbit.distance * Math.exp(delta * ZOOM_PER_WHEEL_UNIT)),
    );
    state.orbit.elevation = clampElevation(state.orbit.elevation, state.orbit.distance);
  },
  addObstacle: ({ kind }) => {
    const { maybeEngine } = state;

    if (!maybeEngine || state.obstacles.length >= MAX_OBSTACLES) {
      return;
    }

    const boxExtent = getBoxExtent(maybeEngine.simulation.size);
    const angle = state.obstacles.length * GOLDEN_ANGLE_IN_RADIANS;
    const offsetRadius = state.obstacles.length === 0 ? 0 : NEW_OBSTACLE_OFFSET_RADIUS;
    const id = state.nextObstacleId;
    state.nextObstacleId += 1;
    const center: Vector = [
      Math.cos(angle) * offsetRadius,
      NEW_OBSTACLE_HEIGHT,
      Math.sin(angle) * offsetRadius,
    ];
    const newObstacle: Obstacle =
      kind === "sphere"
        ? {
            id,
            kind: "sphere",
            center,
            size: DEFAULT_OBSTACLE_SIZE,
            yawInRadians: 0,
            isFixed: false,
            material: DEFAULT_OBSTACLE_MATERIAL,
          }
        : {
            id,
            kind: "box",
            center,
            halfExtents: DEFAULT_BOX_HALF_EXTENTS,
            yawInRadians: 0,
            isFixed: false,
            material: DEFAULT_OBSTACLE_MATERIAL,
          };
    const obstacle = clampObstacleToDomain(newObstacle, boxExtent, getBoxCenterY(boxExtent));
    state.obstacles = [...state.obstacles, obstacle];
    state.maybeSelectedObstacleId = id;
    postObstacles();
  },
  removeObstacle: ({ id }) => {
    const maybeTarget = state.obstacles.find((obstacle) => obstacle.id === id);

    if (!maybeTarget || maybeTarget.isFixed) {
      return;
    }

    state.obstacles = state.obstacles.filter((obstacle) => obstacle.id !== id);
    state.previousCenterByObstacleId.delete(id);

    if (state.maybeSelectedObstacleId === id) {
      state.maybeSelectedObstacleId = state.obstacles.findLast((obstacle) => !obstacle.isFixed)?.id;
    }

    if (state.maybeDrag?.mode === "obstacle" && state.maybeDrag.obstacleId === id) {
      state.maybeDrag = undefined;
    }

    postObstacles();
  },
  selectObstacle: ({ maybeId }) => {
    if (maybeId !== undefined) {
      const maybeTarget = state.obstacles.find((obstacle) => obstacle.id === maybeId);

      if (!maybeTarget || maybeTarget.isFixed) {
        return;
      }
    }

    state.maybeSelectedObstacleId = maybeId;
    postObstacles();
  },
  updateObstacle: ({ id, size, halfExtents, yawInRadians }) => {
    const { maybeEngine } = state;

    if (!maybeEngine) {
      return;
    }

    const boxExtent = getBoxExtent(maybeEngine.simulation.size);
    state.obstacles = state.obstacles.map((obstacle) => {
      if (obstacle.id !== id || obstacle.isFixed) {
        return obstacle;
      }

      const updated: Obstacle =
        obstacle.kind === "sphere"
          ? {
              ...obstacle,
              size: size ?? obstacle.size,
              yawInRadians: yawInRadians ?? obstacle.yawInRadians,
            }
          : {
              ...obstacle,
              halfExtents: halfExtents ?? obstacle.halfExtents,
              yawInRadians: yawInRadians ?? obstacle.yawInRadians,
            };

      return clampObstacleToDomain(updated, boxExtent, getBoxCenterY(boxExtent));
    });
    postObstacles();
  },
  selectScene: ({ sceneId }) => {
    state.activeSceneId = sceneId;
    state.maybeDrag = undefined;
    state.previousCenterByObstacleId.clear();

    if (!state.maybeEngine || !state.maybeSettings) {
      return;
    }

    const boxExtent = getBoxExtent(state.maybeEngine.simulation.size);
    state.obstacles = createSceneObstacles(
      getSceneById(sceneId),
      boxExtent,
      getBoxCenterY(boxExtent),
    );
    state.nextObstacleId = state.obstacles.length + 1;
    state.maybeSelectedObstacleId = undefined;
    postObstacles();
    queueFreshSimulation();
  },
  reset: () => {
    queueFreshSimulation();
  },
};

const handleMessage = <Type extends keyof MessageByType>(
  type: Type,
  message: MessageByType[Type],
) => {
  HANDLERS[type](message);
};

self.addEventListener("message", (event: MessageEvent<MainMessage>) => {
  handleMessage(event.data.type, event.data);
});
