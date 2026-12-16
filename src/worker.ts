import { getCameraBasis, getDirection, type Orbit, type Vector } from "./gpu/camera";
import type { GridSize } from "./gpu/compute";
import { createRenderer, type Renderer } from "./gpu/renderer";
import { createSimulation, type Simulation } from "./gpu/simulation";
import { createGpuTimer, type GpuTimer } from "./gpu/timer";
import type { MainMessage, WorkerMessage } from "./protocol";
import type { Settings } from "./settings";

type Engine = {
  device: GPUDevice;
  context: GPUCanvasContext;
  format: GPUTextureFormat;
  maybeTimer: GpuTimer | undefined;
  simulation: Simulation;
  renderer: Renderer;
};

type WorkerState = {
  maybeEngine: Engine | undefined;
  maybeCanvas: OffscreenCanvas | undefined;
  maybeSettings: Settings | undefined;
  orbit: Orbit;
  displaySize: [number, number];
  stateIndex: 0 | 1;
  frame: number;
  timeInSeconds: number;
  lastTimestampInMs: number;
  statsWindowStartInMs: number;
  statsFrameCount: number;
  maybeGpuTimeInMs: number | undefined;
  framesInFlight: number;
};

type MessageByType = { [Message in MainMessage as Message["type"]]: Message };

type Handlers = { [Type in keyof MessageByType]: (message: MessageByType[Type]) => void };

const HEIGHT_TO_WIDTH_RATIO = 1.5;
const MAX_STEP_IN_SECONDS = 1 / 30;
const STATS_INTERVAL_IN_MS = 500;
const MS_PER_SECOND = 1000;
const MAX_FRAMES_IN_FLIGHT = 2;
const FIELD_OF_VIEW_IN_RADIANS = Math.PI / 4;
const ORBIT_RADIANS_PER_PIXEL = 0.005;
const ZOOM_PER_WHEEL_UNIT = 0.001;
const MIN_DISTANCE = 0.8;
const MAX_DISTANCE = 6;
const MAX_ELEVATION_IN_RADIANS = 1.5;
const CAMERA_TARGET: Vector = [0, 0, 0];
const EMITTER_FLOOR_GAP_IN_CELLS = 2;
const EMITTER_WOBBLE = 0.2;
const EMITTER_WOBBLE_FREQUENCIES = [0.9, 0.63] as const;
const NOISE_PERIOD_IN_FRAMES = 64;
const DEGREES_TO_RADIANS = Math.PI / 180;

const state: WorkerState = {
  maybeEngine: undefined,
  maybeCanvas: undefined,
  maybeSettings: undefined,
  orbit: { azimuth: 0.7, elevation: 0.2, distance: 2.6 },
  displaySize: [1, 1],
  stateIndex: 0,
  frame: 0,
  timeInSeconds: 0,
  lastTimestampInMs: 0,
  statsWindowStartInMs: 0,
  statsFrameCount: 0,
  maybeGpuTimeInMs: undefined,
  framesInFlight: 0,
};

const post = (message: WorkerMessage) => {
  self.postMessage(message);
};

const getGridSize = (resolution: number): GridSize => [
  resolution,
  resolution * HEIGHT_TO_WIDTH_RATIO,
  resolution,
];

const applyCanvasSize = () => {
  const { maybeCanvas, maybeSettings: settings } = state;

  if (!maybeCanvas || !settings) {
    return;
  }

  const [width, height] = state.displaySize;
  maybeCanvas.width = Math.max(1, Math.round(width * settings.renderScale));
  maybeCanvas.height = Math.max(1, Math.round(height * settings.renderScale));
};

const buildEngine = (
  device: GPUDevice,
  context: GPUCanvasContext,
  format: GPUTextureFormat,
  resolution: number,
): Engine => {
  const simulation = createSimulation(device, getGridSize(resolution));

  return {
    device,
    context,
    format,
    maybeTimer: createGpuTimer(device),
    simulation,
    renderer: createRenderer(device, format, simulation.scalars, simulation.size),
  };
};

const rebuildEngine = (resolution: number) => {
  const { maybeEngine } = state;

  if (!maybeEngine) {
    return;
  }

  maybeEngine.simulation.destroy();
  maybeEngine.renderer.destroy();
  state.maybeEngine = buildEngine(
    maybeEngine.device,
    maybeEngine.context,
    maybeEngine.format,
    resolution,
  );
  state.stateIndex = 0;
  state.timeInSeconds = 0;
};

const writeUniforms = (engine: Engine, settings: Settings, dt: number) => {
  const [width, height, depth] = engine.simulation.size;
  const emitterRadius = settings.emitterRadius * width;
  const [wobbleX, wobbleZ] = EMITTER_WOBBLE_FREQUENCIES;
  const emitterSpeed = settings.emitterSpeed * height;

  engine.simulation.writeParams({
    frame: state.frame,
    dt,
    time: state.timeInSeconds,
    vorticity: settings.vorticity,
    buoyancy: settings.buoyancy * height,
    densityWeight: settings.densityWeight,
    densityDecay: settings.densityDecay,
    temperatureDecay: settings.cooling,
    emitterPosition: [width / 2, emitterRadius + EMITTER_FLOOR_GAP_IN_CELLS, depth / 2],
    emitterRadius,
    emitterVelocity: [
      Math.sin(state.timeInSeconds * wobbleX) * EMITTER_WOBBLE * emitterSpeed,
      emitterSpeed,
      Math.cos(state.timeInSeconds * wobbleZ) * EMITTER_WOBBLE * emitterSpeed,
    ],
    emitterDensity: 1,
    emitterTemperature: settings.emitterTemperature,
  });

  const camera = getCameraBasis(state.orbit, CAMERA_TARGET);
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
    boxExtent: [width / height / 2, 1 / 2, depth / height / 2],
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
    },
  });
  state.statsFrameCount = 0;
  state.statsWindowStartInMs = timestampInMs;
};

const trackFrameCompletion = async (device: GPUDevice) => {
  await device.queue.onSubmittedWorkDone();
  state.framesInFlight -= 1;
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

  const elapsedInSeconds = state.lastTimestampInMs
    ? (timestampInMs - state.lastTimestampInMs) / MS_PER_SECOND
    : 0;
  const dt = Math.min(elapsedInSeconds, MAX_STEP_IN_SECONDS) * settings.timeScale;
  const isStepping = !settings.isPaused && dt > 0;
  state.lastTimestampInMs = timestampInMs;
  writeUniforms(maybeEngine, settings, dt);

  const { device, context, maybeTimer, simulation, renderer } = maybeEngine;
  const encoder = device.createCommandEncoder();
  const computePass = encoder.beginComputePass(
    maybeTimer ? { timestampWrites: maybeTimer.computeWrites } : {},
  );
  const nextStateIndex = isStepping ? (state.stateIndex === 0 ? 1 : 0) : state.stateIndex;

  if (isStepping) {
    simulation.encodeStep(computePass, state.stateIndex, settings.pressureCycles);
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
  void trackFrameCompletion(device);
  maybeTimer?.read((timeInMs) => {
    state.maybeGpuTimeInMs = timeInMs;
  });

  if (isStepping) {
    state.stateIndex = nextStateIndex;
    state.timeInSeconds += dt;
    state.frame += 1;
  }

  reportStats(maybeEngine, timestampInMs);
  requestAnimationFrame(renderFrame);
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
  state.maybeEngine = buildEngine(device, maybeContext, format, settings.resolution);
  requestAnimationFrame(renderFrame);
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

    if (maybePrevious && maybePrevious.resolution !== settings.resolution) {
      rebuildEngine(settings.resolution);
    }
  },
  resize: ({ width, height }) => {
    state.displaySize = [width, height];
    applyCanvasSize();
  },
  orbit: ({ deltaX, deltaY }) => {
    state.orbit.azimuth -= deltaX * ORBIT_RADIANS_PER_PIXEL;
    state.orbit.elevation = Math.min(
      MAX_ELEVATION_IN_RADIANS,
      Math.max(-MAX_ELEVATION_IN_RADIANS, state.orbit.elevation + deltaY * ORBIT_RADIANS_PER_PIXEL),
    );
  },
  zoom: ({ delta }) => {
    state.orbit.distance = Math.min(
      MAX_DISTANCE,
      Math.max(MIN_DISTANCE, state.orbit.distance * Math.exp(delta * ZOOM_PER_WHEEL_UNIT)),
    );
  },
  reset: () => {
    if (state.maybeSettings) {
      rebuildEngine(state.maybeSettings.resolution);
    }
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
