import { getShaderSource } from "./shaders";
import {
  createBindGroup,
  createComputePipeline,
  createVolume,
  dispatch,
  type ComputeCommand,
  type GridSize,
} from "./compute";

export type SimulationParams = {
  frame: number;
  dt: number;
  time: number;
  vorticity: number;
  buoyancy: number;
  densityWeight: number;
  densityDecay: number;
  temperatureDecay: number;
  emitterPosition: readonly [number, number, number];
  emitterRadius: number;
  emitterVelocity: readonly [number, number, number];
  emitterDensity: number;
  emitterTemperature: number;
};

export type Simulation = {
  size: GridSize;
  scalars: readonly [GPUTexture, GPUTexture];
  writeParams: (params: SimulationParams) => void;
  encodeStep: (pass: GPUComputePassEncoder, stateIndex: 0 | 1, pressureCycles: number) => void;
  destroy: () => void;
};

type Level = {
  size: GridSize;
  pressure: GPUTexture;
  rhs: GPUTexture;
  uniform: GPUBuffer;
  smoothing: ComputeCommand[];
};

const PARAMS_BYTE_SIZE = 80;
const LEVEL_BYTE_SIZE = 16;
const MIN_COARSE_DIMENSION = 4;
const PRE_SMOOTHING_SWEEPS = 2;
const POST_SMOOTHING_SWEEPS = 2;
const COARSEST_SWEEPS = 24;
const SIMULATION_HEADER = `${getShaderSource("common")}\n${getShaderSource("scalarsSample")}\n${getShaderSource("velocitySample")}\n${getShaderSource("pressureCommon")}`;

const getLevelSizes = (size: GridSize): GridSize[] => {
  const [width, height, depth] = size;
  const isDivisible = size.every((dimension) => dimension % 2 === 0);
  const isLargeEnough = Math.min(width, height, depth) / 2 >= MIN_COARSE_DIMENSION;

  return isDivisible && isLargeEnough
    ? [size, ...getLevelSizes([width / 2, height / 2, depth / 2])]
    : [size];
};

const repeat = <Item>(items: Item[], count: number): Item[] =>
  Array.from({ length: count }, () => items).flat();

const getVCycle = (
  levels: Level[],
  restrictions: ComputeCommand[],
  prolongations: ComputeCommand[],
  levelIndex: number,
): ComputeCommand[] => {
  const maybeLevel = levels.at(levelIndex);
  const maybeRestriction = restrictions.at(levelIndex);
  const maybeProlongation = prolongations.at(levelIndex);

  if (!maybeLevel) {
    return [];
  }

  if (!maybeRestriction || !maybeProlongation) {
    return repeat(maybeLevel.smoothing, COARSEST_SWEEPS);
  }

  return [
    ...repeat(maybeLevel.smoothing, PRE_SMOOTHING_SWEEPS),
    maybeRestriction,
    ...getVCycle(levels, restrictions, prolongations, levelIndex + 1),
    maybeProlongation,
    ...repeat(maybeLevel.smoothing, POST_SMOOTHING_SWEEPS),
  ];
};

const getPipeline = (device: GPUDevice, source: string, constants?: Record<string, number>) =>
  createComputePipeline(device, `${SIMULATION_HEADER}\n${source}`, constants);

const command = (
  device: GPUDevice,
  pipeline: GPUComputePipeline,
  resources: GPUBindingResource[],
  dispatchSize: GridSize,
): ComputeCommand => ({
  pipeline,
  bindGroup: createBindGroup(device, pipeline, resources),
  workgroups: dispatch(dispatchSize),
});

const encodeCommands = (pass: GPUComputePassEncoder, commands: ComputeCommand[]) => {
  for (const { pipeline, bindGroup, workgroups } of commands) {
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(...workgroups);
  }
};

const packParams = (params: SimulationParams): ArrayBuffer => {
  const buffer = new ArrayBuffer(PARAMS_BYTE_SIZE);
  new Uint32Array(buffer).set([params.frame], 0);
  new Float32Array(buffer).set(
    [
      params.dt,
      params.time,
      params.vorticity,
      params.buoyancy,
      params.densityWeight,
      params.densityDecay,
      params.temperatureDecay,
      ...params.emitterPosition,
      params.emitterRadius,
      ...params.emitterVelocity,
      params.emitterDensity,
      params.emitterTemperature,
    ],
    1,
  );

  return buffer;
};

export const createSimulation = (device: GPUDevice, size: GridSize): Simulation => {
  const [width, height, depth] = size;
  const faceSize: GridSize = [width + 1, height + 1, depth + 1];
  const linearSampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
  const paramsBuffer = device.createBuffer({
    size: PARAMS_BYTE_SIZE,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const params = { buffer: paramsBuffer };

  const velocity = createVolume(device, faceSize, "rgba16float");
  const velocityPredicted = createVolume(device, faceSize, "rgba16float");
  const velocityCorrected = createVolume(device, faceSize, "rgba16float");
  const centered = createVolume(device, size, "rgba16float");
  const curl = createVolume(device, size, "rgba16float");
  const forces = createVolume(device, size, "rgba16float");
  const scalarsPredicted = createVolume(device, size, "rgba16float");
  const scalars = [
    createVolume(device, size, "rgba16float"),
    createVolume(device, size, "rgba16float"),
  ] as const;

  const centerPipeline = getPipeline(device, getShaderSource("center"));
  const curlPipeline = getPipeline(device, getShaderSource("curl"));
  const scalarsForwardPipeline = getPipeline(device, getShaderSource("scalarsForward"));
  const scalarsCorrectPipeline = getPipeline(device, getShaderSource("scalarsCorrect"));
  const forcesPipeline = getPipeline(device, getShaderSource("forces"));
  const velocityForwardPipeline = getPipeline(device, getShaderSource("velocityForward"));
  const velocityCorrectPipeline = getPipeline(device, getShaderSource("velocityCorrect"));
  const divergencePipeline = getPipeline(device, getShaderSource("divergence"));
  const smoothPipelines = [
    getPipeline(device, `${getShaderSource("pressureNeighbors")}\n${getShaderSource("smooth")}`, {
      PARITY: 0,
    }),
    getPipeline(device, `${getShaderSource("pressureNeighbors")}\n${getShaderSource("smooth")}`, {
      PARITY: 1,
    }),
  ];
  const restrictPipeline = getPipeline(
    device,
    `${getShaderSource("pressureNeighbors")}\n${getShaderSource("restrict")}`,
  );
  const prolongatePipeline = getPipeline(device, getShaderSource("prolongate"));
  const projectPipeline = getPipeline(device, getShaderSource("project"));

  const levels = getLevelSizes(size).map((levelSize, levelIndex): Level => {
    const [levelWidth, levelHeight, levelDepth] = levelSize;
    const pressure = createVolume(device, levelSize, "r32float");
    const rhs = createVolume(device, levelSize, "r32float");
    const uniform = device.createBuffer({
      size: LEVEL_BYTE_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(uniform, 0, new Float32Array([4 ** levelIndex, 0, 0, 0]));
    const smoothing = smoothPipelines.map((pipeline) =>
      command(
        device,
        pipeline,
        [{ buffer: uniform }, pressure.createView(), rhs.createView()],
        [Math.ceil(levelWidth / 2), levelHeight, levelDepth],
      ),
    );

    return { size: levelSize, pressure, rhs, uniform, smoothing };
  });

  const restrictions = levels.slice(1).flatMap((coarse, coarseIndex) => {
    const maybeFine = levels.at(coarseIndex);

    return maybeFine
      ? [
          command(
            device,
            restrictPipeline,
            [
              { buffer: maybeFine.uniform },
              maybeFine.pressure.createView(),
              maybeFine.rhs.createView(),
              coarse.rhs.createView(),
              coarse.pressure.createView(),
            ],
            coarse.size,
          ),
        ]
      : [];
  });

  const prolongations = levels.slice(1).flatMap((coarse, coarseIndex) => {
    const maybeFine = levels.at(coarseIndex);

    return maybeFine
      ? [
          command(
            device,
            prolongatePipeline,
            [coarse.pressure.createView(), maybeFine.pressure.createView()],
            maybeFine.size,
          ),
        ]
      : [];
  });

  const vCycle = getVCycle(levels, restrictions, prolongations, 0);
  const [finest] = levels;

  if (!finest) {
    throw new Error("Grid has no pressure levels");
  }

  const advectionByStateIndex = scalars.map((source, stateIndex) => {
    const maybeTarget = scalars.at(1 - stateIndex);

    if (!maybeTarget) {
      return [];
    }

    return [
      command(device, centerPipeline, [velocity.createView(), centered.createView()], size),
      command(device, curlPipeline, [centered.createView(), curl.createView()], size),
      command(
        device,
        scalarsForwardPipeline,
        [
          params,
          source.createView(),
          centered.createView(),
          linearSampler,
          scalarsPredicted.createView(),
        ],
        size,
      ),
      command(
        device,
        scalarsCorrectPipeline,
        [
          params,
          source.createView(),
          scalarsPredicted.createView(),
          centered.createView(),
          linearSampler,
          maybeTarget.createView(),
        ],
        size,
      ),
      command(
        device,
        forcesPipeline,
        [params, curl.createView(), maybeTarget.createView(), forces.createView()],
        size,
      ),
      command(
        device,
        velocityForwardPipeline,
        [
          params,
          velocity.createView(),
          centered.createView(),
          linearSampler,
          velocityPredicted.createView(),
        ],
        faceSize,
      ),
      command(
        device,
        velocityCorrectPipeline,
        [
          params,
          velocity.createView(),
          velocityPredicted.createView(),
          centered.createView(),
          linearSampler,
          forces.createView(),
          velocityCorrected.createView(),
        ],
        faceSize,
      ),
      command(
        device,
        divergencePipeline,
        [velocityCorrected.createView(), finest.rhs.createView()],
        size,
      ),
    ];
  });

  const projection = command(
    device,
    projectPipeline,
    [velocityCorrected.createView(), finest.pressure.createView(), velocity.createView()],
    faceSize,
  );

  return {
    size,
    scalars,
    writeParams: (values) => {
      device.queue.writeBuffer(paramsBuffer, 0, packParams(values));
    },
    encodeStep: (pass, stateIndex, pressureCycles) => {
      encodeCommands(pass, advectionByStateIndex.at(stateIndex) ?? []);
      encodeCommands(pass, repeat(vCycle, pressureCycles));
      encodeCommands(pass, [projection]);
    },
    destroy: () => {
      const textures = [
        velocity,
        velocityPredicted,
        velocityCorrected,
        centered,
        curl,
        forces,
        scalarsPredicted,
        ...scalars,
      ];
      const levelResources = levels.flatMap((level) => [level.pressure, level.rhs, level.uniform]);

      for (const resource of [...textures, ...levelResources, paramsBuffer]) {
        resource.destroy();
      }
    },
  };
};
