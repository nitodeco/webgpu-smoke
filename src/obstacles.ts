import type { CameraBasis, Vector } from "./gpu/camera";

export const MAX_OBSTACLES = 16;
export const MIN_OBSTACLE_SIZE = 0.04;
export const MAX_OBSTACLE_SIZE = 0.25;
export const OBSTACLE_SIZE_STEP = 0.005;
export const DEFAULT_OBSTACLE_SIZE = 0.11;
export const OBSTACLE_BUFFER_BYTE_SIZE = 32 + MAX_OBSTACLES * 48;

export type ObstacleKind = "sphere" | "box";

export type Obstacle = {
  id: number;
  kind: ObstacleKind;
  center: Vector;
  size: number;
  yawInRadians: number;
};

export type ObstacleWithVelocity = Obstacle & {
  velocity: Vector;
};

export type Ray = {
  origin: Vector;
  direction: Vector;
};

export type ObstacleHit = {
  id: number;
  distance: number;
  position: Vector;
};

const KIND_CODE_BY_KIND: Record<ObstacleKind, number> = {
  sphere: 0,
  box: 1,
};

const FLOATS_PER_HEADER = 8;
const FLOATS_PER_OBSTACLE = 12;
const MIN_RAY_DISTANCE = 1e-4;
const MIN_RAY_COMPONENT = 1e-8;
const MIN_PLANE_DENOMINATOR = 1e-4;
const DEFAULT_SPHERE_CENTER: Vector = [0, -0.08, 0];

const subtract = ([ax, ay, az]: Vector, [bx, by, bz]: Vector): Vector => [
  ax - bx,
  ay - by,
  az - bz,
];

const add = ([ax, ay, az]: Vector, [bx, by, bz]: Vector): Vector => [ax + bx, ay + by, az + bz];

const scale = ([x, y, z]: Vector, factor: number): Vector => [x * factor, y * factor, z * factor];

const dot = ([ax, ay, az]: Vector, [bx, by, bz]: Vector) => ax * bx + ay * by + az * bz;

const normalize = ([x, y, z]: Vector): Vector => {
  const length = Math.hypot(x, y, z) || 1;

  return [x / length, y / length, z / length];
};

const rotateY = ([x, y, z]: Vector, angleInRadians: number): Vector => {
  const cosine = Math.cos(angleInRadians);
  const sine = Math.sin(angleInRadians);

  return [cosine * x + sine * z, y, -sine * x + cosine * z];
};

const clampCoordinate = (value: number, extent: number, halfExtent: number) => {
  const limit = Math.max(0, extent - halfExtent);

  return Math.min(limit, Math.max(-limit, value));
};

const getBoundingHalfExtents = (kind: ObstacleKind, size: number, yawInRadians: number): Vector => {
  if (kind === "sphere") {
    return [size, size, size];
  }

  const rotatedExtent =
    size * (Math.abs(Math.cos(yawInRadians)) + Math.abs(Math.sin(yawInRadians)));

  return [rotatedExtent, size, rotatedExtent];
};

const intersectSphere = (ray: Ray, center: Vector, radius: number): number | undefined => {
  const offset = subtract(ray.origin, center);
  const projection = dot(offset, ray.direction);
  const discriminant = projection * projection - (dot(offset, offset) - radius * radius);

  if (discriminant < 0) {
    return undefined;
  }

  const distance = -projection - Math.sqrt(discriminant);

  return distance > MIN_RAY_DISTANCE ? distance : undefined;
};

const intersectBox = (
  ray: Ray,
  center: Vector,
  halfExtent: number,
  yawInRadians: number,
): number | undefined => {
  const localOrigin = rotateY(subtract(ray.origin, center), -yawInRadians);
  const localDirection = rotateY(ray.direction, -yawInRadians);
  const [ox, oy, oz] = localOrigin;
  const [dx, dy, dz] = localDirection;
  const safeDx = Math.abs(dx) < MIN_RAY_COMPONENT ? MIN_RAY_COMPONENT : dx;
  const safeDy = Math.abs(dy) < MIN_RAY_COMPONENT ? MIN_RAY_COMPONENT : dy;
  const safeDz = Math.abs(dz) < MIN_RAY_COMPONENT ? MIN_RAY_COMPONENT : dz;

  const tx0 = (-halfExtent - ox) / safeDx;
  const tx1 = (halfExtent - ox) / safeDx;
  const ty0 = (-halfExtent - oy) / safeDy;
  const ty1 = (halfExtent - oy) / safeDy;
  const tz0 = (-halfExtent - oz) / safeDz;
  const tz1 = (halfExtent - oz) / safeDz;

  const entry = Math.max(Math.min(tx0, tx1), Math.min(ty0, ty1), Math.min(tz0, tz1));
  const exit = Math.min(Math.max(tx0, tx1), Math.max(ty0, ty1), Math.max(tz0, tz1));

  if (exit < Math.max(entry, MIN_RAY_DISTANCE) || entry <= MIN_RAY_DISTANCE) {
    return undefined;
  }

  return entry;
};

export const createDefaultObstacles = (boxExtent: Vector): Obstacle[] => [
  clampObstacleToDomain(
    {
      id: 1,
      kind: "sphere",
      center: DEFAULT_SPHERE_CENTER,
      size: DEFAULT_OBSTACLE_SIZE,
      yawInRadians: 0,
    },
    boxExtent,
  ),
];

export const clampObstacleSize = (size: number) =>
  Math.min(MAX_OBSTACLE_SIZE, Math.max(MIN_OBSTACLE_SIZE, size));

export const clampCenterToDomain = (
  center: Vector,
  kind: ObstacleKind,
  size: number,
  yawInRadians: number,
  boxExtent: Vector,
): Vector => {
  const [cx, cy, cz] = center;
  const [ex, ey, ez] = boxExtent;
  const [hx, hy, hz] = getBoundingHalfExtents(kind, size, yawInRadians);

  return [clampCoordinate(cx, ex, hx), clampCoordinate(cy, ey, hy), clampCoordinate(cz, ez, hz)];
};

export const clampObstacleToDomain = (obstacle: Obstacle, boxExtent: Vector): Obstacle => {
  const size = clampObstacleSize(obstacle.size);

  return {
    ...obstacle,
    size,
    center: clampCenterToDomain(
      obstacle.center,
      obstacle.kind,
      size,
      obstacle.yawInRadians,
      boxExtent,
    ),
  };
};

export const getCameraRay = (
  camera: CameraBasis,
  ndcX: number,
  ndcY: number,
  aspect: number,
  tanHalfFov: number,
): Ray => {
  const horizontal = scale(camera.right, ndcX * aspect * tanHalfFov);
  const vertical = scale(camera.up, ndcY * tanHalfFov);
  const direction = normalize(add(add(camera.forward, horizontal), vertical));

  return { origin: camera.position, direction };
};

export const pickObstacle = (ray: Ray, obstacles: readonly Obstacle[]): ObstacleHit | undefined =>
  obstacles
    .flatMap((obstacle) => {
      const maybeDistance =
        obstacle.kind === "sphere"
          ? intersectSphere(ray, obstacle.center, obstacle.size)
          : intersectBox(ray, obstacle.center, obstacle.size, obstacle.yawInRadians);

      return maybeDistance === undefined
        ? []
        : [
            {
              id: obstacle.id,
              distance: maybeDistance,
              position: add(ray.origin, scale(ray.direction, maybeDistance)),
            },
          ];
    })
    .toSorted((first, second) => first.distance - second.distance)
    .at(0);

export const intersectPlane = (
  ray: Ray,
  planePoint: Vector,
  planeNormal: Vector,
): Vector | undefined => {
  const denominator = dot(ray.direction, planeNormal);

  if (Math.abs(denominator) < MIN_PLANE_DENOMINATOR) {
    return undefined;
  }

  const distance = dot(subtract(planePoint, ray.origin), planeNormal) / denominator;

  if (distance <= MIN_RAY_DISTANCE) {
    return undefined;
  }

  return add(ray.origin, scale(ray.direction, distance));
};

export const packObstacles = (
  obstacles: readonly ObstacleWithVelocity[],
  boxExtent: Vector,
  maybeSelectedId: number | undefined,
): ArrayBuffer => {
  const buffer = new ArrayBuffer(OBSTACLE_BUFFER_BYTE_SIZE);
  const floats = new Float32Array(buffer);
  const uints = new Uint32Array(buffer);
  const ints = new Int32Array(buffer);
  const visible = obstacles.slice(0, MAX_OBSTACLES);
  const selectedIndex =
    maybeSelectedId === undefined
      ? -1
      : visible.findIndex((obstacle) => obstacle.id === maybeSelectedId);

  floats.set(boxExtent, 0);
  uints.set([visible.length], 3);
  ints.set([selectedIndex], 4);

  for (const [index, obstacle] of visible.entries()) {
    const base = FLOATS_PER_HEADER + index * FLOATS_PER_OBSTACLE;
    floats.set(obstacle.center, base);
    uints.set([KIND_CODE_BY_KIND[obstacle.kind]], base + 3);
    floats.set([obstacle.size, obstacle.size, obstacle.size, obstacle.yawInRadians], base + 4);
    floats.set([...obstacle.velocity, 0], base + 8);
  }

  return buffer;
};
