import type { Vector } from "./gpu/camera";
import type { GridSize } from "./gpu/compute";
import {
  clampObstacleToDomain,
  type BoxObstacle,
  type Obstacle,
  type SphereObstacle,
} from "./obstacles";
import { DEFAULT_SETTINGS, type Settings } from "./settings";

export type SceneObstacle =
  | Omit<SphereObstacle, "id" | "isFixed">
  | Omit<BoxObstacle, "id" | "isFixed">;

export type SceneEmitter = {
  maybePosition?: Vector;
  maybeDirection?: Vector;
};

export type SceneSettingsOverride = Partial<
  Omit<Settings, "resolution" | "isPaused" | "renderScale">
>;

export type SceneId =
  | "open-field"
  | "chimney"
  | "low-ceiling"
  | "room-doorway"
  | "pillar-forest"
  | "corridor";

export type SceneDefinition = {
  id: SceneId;
  name: string;
  obstacles: readonly SceneObstacle[];
  maybeEmitter?: SceneEmitter;
  maybeSettings?: SceneSettingsOverride;
};

export const DEFAULT_SCENE_ID: SceneId = "open-field";

const EMITTER_FLOOR_GAP_IN_CELLS = 2;
const EMITTER_WALL_MARGIN_IN_CELLS = 1;
const EMITTER_WOBBLE = 0.45;
const EMITTER_WOBBLE_FREQUENCIES = [4.9, 3.63] as const;
const DEFAULT_EMITTER_DIRECTION: Vector = [0, 1, 0];

const normalizeVector = ([x, y, z]: Vector): Vector => {
  const length = Math.hypot(x, y, z) || 1;

  return [x / length, y / length, z / length];
};

const clampGridCoordinate = (value: number, min: number, max: number) =>
  Math.min(max, Math.max(min, value));

const SCENE_BY_ID: Record<SceneId, SceneDefinition> = {
  "open-field": {
    id: "open-field",
    name: "Open field",
    obstacles: [],
  },
  chimney: {
    id: "chimney",
    name: "Chimney",
    obstacles: [
      {
        kind: "box",
        center: [-0.15, -0.13, 0],
        halfExtents: [0.03, 0.37, 0.18],
        yawInRadians: 0,
        material: "brick",
      },
      {
        kind: "box",
        center: [0.15, -0.13, 0],
        halfExtents: [0.03, 0.37, 0.18],
        yawInRadians: 0,
        material: "brick",
      },
      {
        kind: "box",
        center: [0, -0.13, -0.15],
        halfExtents: [0.12, 0.37, 0.03],
        yawInRadians: 0,
        material: "brick",
      },
      {
        kind: "box",
        center: [-0.09, -0.13, 0.15],
        halfExtents: [0.03, 0.37, 0.03],
        yawInRadians: 0,
        material: "brick",
      },
      {
        kind: "box",
        center: [0.09, -0.13, 0.15],
        halfExtents: [0.03, 0.37, 0.03],
        yawInRadians: 0,
        material: "brick",
      },
      {
        kind: "box",
        center: [0, -0.06, 0.15],
        halfExtents: [0.06, 0.3, 0.03],
        yawInRadians: 0,
        material: "brick",
      },
    ],
    maybeSettings: {
      buoyancy: 2.2,
      emitterSpeed: 0.45,
    },
  },
  "low-ceiling": {
    id: "low-ceiling",
    name: "Low ceiling",
    obstacles: [
      {
        kind: "box",
        center: [0, 0.02, 0],
        halfExtents: [0.38, 0.035, 0.38],
        yawInRadians: 0,
        material: "darkConcrete",
      },
      {
        kind: "box",
        center: [-0.34, -0.2575, -0.34],
        halfExtents: [0.03, 0.2425, 0.03],
        yawInRadians: 0,
        material: "darkConcrete",
      },
      {
        kind: "box",
        center: [-0.34, -0.2575, 0.34],
        halfExtents: [0.03, 0.2425, 0.03],
        yawInRadians: 0,
        material: "darkConcrete",
      },
      {
        kind: "box",
        center: [0.34, -0.2575, -0.34],
        halfExtents: [0.03, 0.2425, 0.03],
        yawInRadians: 0,
        material: "darkConcrete",
      },
      {
        kind: "box",
        center: [0.34, -0.2575, 0.34],
        halfExtents: [0.03, 0.2425, 0.03],
        yawInRadians: 0,
        material: "darkConcrete",
      },
    ],
    maybeSettings: {
      buoyancy: 2.2,
      emitterSpeed: 0.4,
    },
  },
  "room-doorway": {
    id: "room-doorway",
    name: "Room with doorway",
    obstacles: [
      {
        kind: "box",
        center: [0, -0.2, -0.33],
        halfExtents: [0.36, 0.3, 0.03],
        yawInRadians: 0,
        material: "plaster",
      },
      {
        kind: "box",
        center: [-0.33, -0.2, 0.03],
        halfExtents: [0.03, 0.3, 0.33],
        yawInRadians: 0,
        material: "plaster",
      },
      {
        kind: "box",
        center: [0.33, -0.2, 0.03],
        halfExtents: [0.03, 0.3, 0.33],
        yawInRadians: 0,
        material: "plaster",
      },
      {
        kind: "box",
        center: [-0.21, -0.2, 0.33],
        halfExtents: [0.09, 0.3, 0.03],
        yawInRadians: 0,
        material: "plaster",
      },
      {
        kind: "box",
        center: [0.21, -0.2, 0.33],
        halfExtents: [0.09, 0.3, 0.03],
        yawInRadians: 0,
        material: "plaster",
      },
      {
        kind: "box",
        center: [0, 0.01, 0.33],
        halfExtents: [0.12, 0.09, 0.03],
        yawInRadians: 0,
        material: "plaster",
      },
      {
        kind: "box",
        center: [0, 0.135, 0],
        halfExtents: [0.36, 0.035, 0.36],
        yawInRadians: 0,
        material: "darkConcrete",
      },
    ],
    maybeEmitter: {
      maybePosition: [0, -0.4, -0.1],
    },
    maybeSettings: {
      buoyancy: 2.0,
      emitterSpeed: 0.45,
    },
  },
  "pillar-forest": {
    id: "pillar-forest",
    name: "Pillar forest",
    obstacles: [
      {
        kind: "box",
        center: [-0.18, -0.08, -0.14],
        halfExtents: [0.045, 0.42, 0.045],
        yawInRadians: 0,
        material: "pillarConcrete",
      },
      {
        kind: "box",
        center: [-0.18, -0.08, 0.14],
        halfExtents: [0.045, 0.42, 0.045],
        yawInRadians: 0,
        material: "pillarConcrete",
      },
      {
        kind: "box",
        center: [0.04, -0.08, -0.26],
        halfExtents: [0.045, 0.42, 0.045],
        yawInRadians: 0,
        material: "pillarConcrete",
      },
      {
        kind: "box",
        center: [0.04, -0.08, 0],
        halfExtents: [0.045, 0.42, 0.045],
        yawInRadians: 0,
        material: "pillarConcrete",
      },
      {
        kind: "box",
        center: [0.04, -0.08, 0.26],
        halfExtents: [0.045, 0.42, 0.045],
        yawInRadians: 0,
        material: "pillarConcrete",
      },
      {
        kind: "box",
        center: [0.26, -0.08, -0.14],
        halfExtents: [0.045, 0.42, 0.045],
        yawInRadians: 0,
        material: "pillarConcrete",
      },
      {
        kind: "box",
        center: [0.26, -0.08, 0.14],
        halfExtents: [0.045, 0.42, 0.045],
        yawInRadians: 0,
        material: "pillarConcrete",
      },
      {
        kind: "box",
        center: [0.46, -0.08, 0],
        halfExtents: [0.045, 0.42, 0.045],
        yawInRadians: 0,
        material: "pillarConcrete",
      },
    ],
    maybeEmitter: {
      maybePosition: [-0.46, -0.34, 0],
      maybeDirection: [0.92, 0.39, 0],
    },
    maybeSettings: {
      buoyancy: 0.8,
      emitterSpeed: 0.75,
      vorticity: 18,
      windSpeed: 0.55,
      windAzimuth: 0,
    },
  },
  corridor: {
    id: "corridor",
    name: "Corridor",
    obstacles: [
      {
        kind: "box",
        center: [0, -0.22, -0.21],
        halfExtents: [0.45, 0.28, 0.03],
        yawInRadians: 0,
        material: "darkConcrete",
      },
      {
        kind: "box",
        center: [0, -0.22, 0.21],
        halfExtents: [0.45, 0.28, 0.03],
        yawInRadians: 0,
        material: "darkConcrete",
      },
      {
        kind: "box",
        center: [0, 0.095, 0],
        halfExtents: [0.45, 0.035, 0.24],
        yawInRadians: 0,
        material: "darkConcrete",
      },
    ],
    maybeEmitter: {
      maybePosition: [-0.36, -0.34, 0],
      maybeDirection: [0.96, 0.28, 0],
    },
    maybeSettings: {
      buoyancy: 0.7,
      emitterSpeed: 0.85,
      windSpeed: 0.65,
      windAzimuth: 0,
    },
  },
};

export const SCENES: readonly SceneDefinition[] = [
  SCENE_BY_ID["open-field"],
  SCENE_BY_ID.chimney,
  SCENE_BY_ID["low-ceiling"],
  SCENE_BY_ID["room-doorway"],
  SCENE_BY_ID["pillar-forest"],
  SCENE_BY_ID.corridor,
];

export const getSceneById = (sceneId: SceneId): SceneDefinition => SCENE_BY_ID[sceneId];

export const isSceneId = (value: string): value is SceneId => value in SCENE_BY_ID;

export const createSceneObstacles = (
  scene: SceneDefinition,
  boxExtent: Vector,
  boxCenterY: number,
): Obstacle[] =>
  scene.obstacles.map((obstacle, index) =>
    clampObstacleToDomain({ ...obstacle, id: index + 1, isFixed: true }, boxExtent, boxCenterY),
  );

export const getSceneSettings = (scene: SceneDefinition, currentSettings: Settings): Settings => ({
  ...DEFAULT_SETTINGS,
  resolution: currentSettings.resolution,
  renderScale: currentSettings.renderScale,
  ...scene.maybeSettings,
});

export const getSceneEmitterParams = (
  scene: SceneDefinition,
  [width, height, depth]: GridSize,
  cellsPerUnit: number,
  floorHeight: number,
  settings: Settings,
  timeInSeconds: number,
): { emitterPosition: Vector; emitterVelocity: Vector } => {
  const emitterRadius = settings.emitterRadius * cellsPerUnit;
  const emitterSpeed = settings.emitterSpeed * cellsPerUnit;
  const [wobbleX, wobbleZ] = EMITTER_WOBBLE_FREQUENCIES;
  const minFloorY = emitterRadius + EMITTER_FLOOR_GAP_IN_CELLS;
  const margin = emitterRadius + EMITTER_WALL_MARGIN_IN_CELLS;
  const maybeWorldPosition = scene.maybeEmitter?.maybePosition;
  const emitterPosition: Vector = maybeWorldPosition
    ? (() => {
        const [worldX, worldY, worldZ] = maybeWorldPosition;

        return [
          clampGridCoordinate(width / 2 + worldX * cellsPerUnit, margin, width - margin),
          clampGridCoordinate((worldY - floorHeight) * cellsPerUnit, minFloorY, height - margin),
          clampGridCoordinate(depth / 2 + worldZ * cellsPerUnit, margin, depth - margin),
        ];
      })()
    : [width / 2, minFloorY, depth / 2];

  const [dirX, dirY, dirZ] = normalizeVector(
    scene.maybeEmitter?.maybeDirection ?? DEFAULT_EMITTER_DIRECTION,
  );
  const emitterVelocity: Vector = [
    dirX * emitterSpeed + Math.sin(timeInSeconds * wobbleX) * EMITTER_WOBBLE * emitterSpeed,
    dirY * emitterSpeed,
    dirZ * emitterSpeed + Math.cos(timeInSeconds * wobbleZ) * EMITTER_WOBBLE * emitterSpeed,
  ];

  const [centerX, centerY, centerZ] = emitterPosition;

  return { emitterPosition: [centerX - 0.5, centerY - 0.5, centerZ - 0.5], emitterVelocity };
};
