import { getShaderSource } from "./shaders";
import type { Vector } from "./camera";
import {
  createBindGroup,
  createComputePipeline,
  createVolume,
  dispatch,
  type ComputeCommand,
  type GridSize,
} from "./compute";
import { OBSTACLE_BUFFER_BYTE_SIZE, packObstacles, type ObstacleWithVelocity } from "../obstacles";

export type { GridSize };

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
  cellsPerUnit: number;
  windVelocity: readonly [number, number, number];
  hasObstacles: boolean;
};

export type Simulation = {
  size: GridSize;
  scalars: readonly [GPUTexture, GPUTexture];
  obstaclesBuffer: GPUBuffer;
  velocity: GPUTexture;
  writeParams: (params: SimulationParams) => void;
  writeObstacles: (
    obstacles: readonly ObstacleWithVelocity[],
    boxExtent: Vector,
    boxCenterY: number,
    maybeSelectedId: number | undefined,
  ) => void;
  encodeStep: (pass: GPUComputePassEncoder, stateIndex: 0 | 1, pressureCycles: number) => void;
  destroy: () => void;
};

type Level = {
  size: GridSize;
  pressure: GPUTexture;
  rhs: GPUTexture;
  diagonal: GPUTexture;
  updateDiagonal: ComputeCommand;
  solid: GPUTexture;
  uniform: GPUBuffer;
  smoothing: ComputeCommand[];
};

type SolidState = {
  maybePreviousWords: Uint32Array | undefined;
  isDirty: boolean;
};

const PARAMS_BYTE_SIZE = 96;
const LEVEL_BYTE_SIZE = 16;
const MIN_COARSE_DIMENSION = 4;
const PRE_SMOOTHING_SWEEPS = 2;
const POST_SMOOTHING_SWEEPS = 2;
const COARSEST_SWEEPS = 8;
const SMOOTH_WORKGROUP_SIZE: GridSize = [8, 4, 4];
const CENTER_WORKGROUP_SIZE: GridSize = [8, 4, 4];
const CURL_WORKGROUP_SIZE: GridSize = [8, 4, 4];
const FORCES_WORKGROUP_SIZE: GridSize = [8, 4, 4];
const DIVERGENCE_WORKGROUP_SIZE: GridSize = [8, 4, 4];
const RESTRICT_WORKGROUP_SIZE: GridSize = [4, 4, 4];
const PROLONGATE_WORKGROUP_SIZE: GridSize = [8, 4, 4];
const PROJECT_WORKGROUP_SIZE: GridSize = [8, 4, 4];
const SIMULATION_HEADER = `${getShaderSource("common")}\n${getShaderSource("scalarsSample")}\n${getShaderSource("velocitySample")}\n${getShaderSource("pressureCommon")}\n${getShaderSource("solidCommon")}`;

const WIND_INFLOW_EPSILON = Math.fround(0.001);

const getInflowSide = (speed: number) =>
  Math.abs(Math.fround(speed)) > WIND_INFLOW_EPSILON ? Math.sign(speed) : 0;

const getLevelSizes = (size: GridSize): GridSize[] => {
  const [width, height, depth] = size;
  const coarseSize: GridSize = [Math.ceil(width / 2), Math.ceil(height / 2), Math.ceil(depth / 2)];
  const isLargeEnough = Math.min(...coarseSize) >= MIN_COARSE_DIMENSION;

  return isLargeEnough ? [size, ...getLevelSizes(coarseSize)] : [size];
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
  workgroupSize?: GridSize,
): ComputeCommand => ({
  pipeline,
  bindGroup: createBindGroup(device, pipeline, resources),
  workgroups: dispatch(dispatchSize, workgroupSize),
});

const areWordsEqual = (first: Uint32Array, second: Uint32Array): boolean =>
  first.length === second.length && first.every((word, index) => word === second.at(index));

const encodeCommands = (pass: GPUComputePassEncoder, commands: ComputeCommand[]) => {
  for (const { pipeline, bindGroup, workgroups } of commands) {
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(...workgroups);
  }
};

const packParams = (params: SimulationParams): ArrayBuffer => {
  const buffer = new ArrayBuffer(PARAMS_BYTE_SIZE);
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
      params.cellsPerUnit,
      0,
      0,
      ...params.windVelocity,
      0,
    ],
    1,
  );
  const uints = new Uint32Array(buffer);
  uints.set([params.frame], 0);
  uints.set([params.hasObstacles ? 1 : 0], 18);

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
  const obstaclesBuffer = device.createBuffer({
    size: OBSTACLE_BUFFER_BYTE_SIZE,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const obstacles = { buffer: obstaclesBuffer };

  const velocity = createVolume(device, faceSize, "rgba16float");
  const velocityPredicted = createVolume(device, faceSize, "rgba16float");
  const velocityCorrected = createVolume(device, faceSize, "rgba16float");
  const centered = createVolume(device, size, "rgba16float");
  const curl = createVolume(device, size, "rgba16float");
  const forces = createVolume(device, size, "rgba16float");
  const solid = createVolume(device, size, "rgba16float");
  const scalarsPredicted = createVolume(device, size, "rgba16float");
  const scalars = [
    createVolume(device, size, "rgba16float"),
    createVolume(device, size, "rgba16float"),
  ] as const;

  const voxelizeObstaclesPipeline = createComputePipeline(
    device,
    `${getShaderSource("common")}\n${getShaderSource("obstaclesCommon")}\n${getShaderSource("voxelizeObstacles")}`,
  );
  const restrictSolidPipeline = getPipeline(device, getShaderSource("restrictSolid"));
  const centerPipeline = getPipeline(device, getShaderSource("center"));
  const curlPipeline = getPipeline(device, getShaderSource("curl"));
  const scalarsForwardPipeline = getPipeline(device, getShaderSource("scalarsForward"));
  const scalarsCorrectPipeline = getPipeline(device, getShaderSource("scalarsCorrect"));
  const forcesPipeline = getPipeline(device, getShaderSource("forces"));
  const velocityForwardPipeline = getPipeline(device, getShaderSource("velocityForward"));
  const velocityCorrectPipeline = getPipeline(device, getShaderSource("velocityCorrect"));
  const divergencePipeline = getPipeline(device, getShaderSource("divergence"));
  const diagonalPipeline = getPipeline(device, getShaderSource("diagonal"));
  const smoothPipelines = [
    getPipeline(device, getShaderSource("smooth"), { PARITY: 0 }),
    getPipeline(device, getShaderSource("smooth"), { PARITY: 1 }),
  ];
  const restrictPipeline = getPipeline(device, getShaderSource("restrict"));
  const prolongatePipeline = getPipeline(device, getShaderSource("prolongate"));
  const projectPipeline = getPipeline(device, getShaderSource("project"));

  const levels = getLevelSizes(size).map((levelSize, levelIndex): Level => {
    const [levelWidth, levelHeight, levelDepth] = levelSize;
    const pressure = createVolume(device, levelSize, "r32float");
    const rhs = createVolume(device, levelSize, "r32float");
    const levelSolid = levelIndex === 0 ? solid : createVolume(device, levelSize, "rgba8unorm");
    const uniform = device.createBuffer({
      size: LEVEL_BYTE_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(
      uniform,
      0,
      new Float32Array([
        (levelWidth / width) ** 2,
        (levelHeight / height) ** 2,
        (levelDepth / depth) ** 2,
        0,
      ]),
    );
    const diagonal = createVolume(device, levelSize, "r32float");
    const updateDiagonal = command(
      device,
      diagonalPipeline,
      [
        { buffer: uniform },
        pressure.createView(),
        diagonal.createView(),
        levelSolid.createView(),
        params,
      ],
      levelSize,
    );
    const smoothing = smoothPipelines.map((pipeline) =>
      command(
        device,
        pipeline,
        [{ buffer: uniform }, pressure.createView(), rhs.createView(), diagonal.createView()],
        [Math.ceil(levelWidth / 2), levelHeight, levelDepth],
        SMOOTH_WORKGROUP_SIZE,
      ),
    );

    return {
      size: levelSize,
      pressure,
      rhs,
      diagonal,
      updateDiagonal,
      solid: levelSolid,
      uniform,
      smoothing,
    };
  });

  const solidVoxelization: ComputeCommand[] = [
    command(device, voxelizeObstaclesPipeline, [obstacles, solid.createView()], size),
    ...levels.slice(1).flatMap((coarse, coarseIndex) => {
      const maybeFine = levels.at(coarseIndex);

      return maybeFine
        ? [
            command(
              device,
              restrictSolidPipeline,
              [maybeFine.solid.createView(), coarse.solid.createView()],
              coarse.size,
            ),
          ]
        : [];
    }),
  ];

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
              maybeFine.diagonal.createView(),
              coarse.solid.createView(),
              params,
            ],
            coarse.size,
            RESTRICT_WORKGROUP_SIZE,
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
            [
              coarse.pressure.createView(),
              maybeFine.pressure.createView(),
              maybeFine.solid.createView(),
              coarse.solid.createView(),
              params,
            ],
            maybeFine.size,
            PROLONGATE_WORKGROUP_SIZE,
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
      command(
        device,
        centerPipeline,
        [velocity.createView(), centered.createView()],
        size,
        CENTER_WORKGROUP_SIZE,
      ),
      command(
        device,
        curlPipeline,
        [centered.createView(), curl.createView()],
        size,
        CURL_WORKGROUP_SIZE,
      ),
      command(
        device,
        scalarsForwardPipeline,
        [
          params,
          source.createView(),
          centered.createView(),
          linearSampler,
          scalarsPredicted.createView(),
          solid.createView(),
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
          solid.createView(),
        ],
        size,
      ),
      command(
        device,
        forcesPipeline,
        [params, curl.createView(), maybeTarget.createView(), forces.createView()],
        size,
        FORCES_WORKGROUP_SIZE,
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
          solid.createView(),
        ],
        faceSize,
      ),
      command(
        device,
        divergencePipeline,
        [velocityCorrected.createView(), finest.rhs.createView(), solid.createView(), params],
        size,
        DIVERGENCE_WORKGROUP_SIZE,
      ),
    ];
  });

  const projection = command(
    device,
    projectPipeline,
    [
      velocityCorrected.createView(),
      finest.pressure.createView(),
      velocity.createView(),
      solid.createView(),
      params,
    ],
    faceSize,
    PROJECT_WORKGROUP_SIZE,
  );

  const diagonalUpdates = levels.map((level) => level.updateDiagonal);
  const boundary = { inflowX: 0, inflowZ: 0, isDirty: true };
  const solidState: SolidState = {
    maybePreviousWords: undefined,
    isDirty: true,
  };

  return {
    size,
    scalars,
    obstaclesBuffer,
    velocity,
    writeParams: (values) => {
      const [windX, , windZ] = values.windVelocity;
      const inflowX = getInflowSide(windX);
      const inflowZ = getInflowSide(windZ);

      if (inflowX !== boundary.inflowX || inflowZ !== boundary.inflowZ) {
        boundary.inflowX = inflowX;
        boundary.inflowZ = inflowZ;
        boundary.isDirty = true;
      }

      device.queue.writeBuffer(paramsBuffer, 0, packParams(values));
    },
    writeObstacles: (items, boxExtent, boxCenterY, maybeSelectedId) => {
      const packed = packObstacles(items, boxExtent, boxCenterY, maybeSelectedId);
      const nextWords = new Uint32Array(packed);

      if (
        solidState.maybePreviousWords &&
        areWordsEqual(solidState.maybePreviousWords, nextWords)
      ) {
        return;
      }

      solidState.maybePreviousWords = nextWords;
      solidState.isDirty = true;
      device.queue.writeBuffer(obstaclesBuffer, 0, packed);
    },
    encodeStep: (pass, stateIndex, pressureCycles) => {
      if (solidState.isDirty) {
        encodeCommands(pass, solidVoxelization);
        solidState.isDirty = false;
        boundary.isDirty = true;
      }

      if (boundary.isDirty) {
        encodeCommands(pass, diagonalUpdates);
        boundary.isDirty = false;
      }

      encodeCommands(pass, advectionByStateIndex.at(stateIndex) ?? []);
      for (const cycle of Array.from({ length: pressureCycles }, () => vCycle)) {
        encodeCommands(pass, cycle);
      }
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
        solid,
        scalarsPredicted,
        ...scalars,
      ];
      const levelResources = levels.flatMap((level, levelIndex) =>
        levelIndex === 0
          ? [level.pressure, level.diagonal, level.rhs, level.uniform]
          : [level.pressure, level.diagonal, level.rhs, level.uniform, level.solid],
      );

      for (const resource of [...textures, ...levelResources, paramsBuffer, obstaclesBuffer]) {
        resource.destroy();
      }
    },
  };
};
