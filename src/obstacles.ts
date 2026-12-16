import type { CameraBasis, Vector } from "./gpu/camera";

export const MAX_OBSTACLES = 16;
export const MIN_OBSTACLE_SIZE = 0.04;
export const MAX_OBSTACLE_SIZE = 0.25;
export const MIN_BOX_HALF_EXTENT = 0.025;
export const MAX_BOX_HORIZONTAL_HALF_EXTENT = 0.75;
export const MAX_BOX_VERTICAL_HALF_EXTENT = 1;
export const OBSTACLE_SIZE_STEP = 0.005;
export const DEFAULT_OBSTACLE_SIZE = 0.11;
export const DEFAULT_BOX_HALF_EXTENTS: Vector = [
  DEFAULT_OBSTACLE_SIZE,
  DEFAULT_OBSTACLE_SIZE,
  DEFAULT_OBSTACLE_SIZE,
];
export const OBSTACLE_BUFFER_BYTE_SIZE = 32 + MAX_OBSTACLES * 48;

export type ObstacleKind = "sphere" | "box";

export type ObstacleMaterial = "plaster" | "brick" | "darkConcrete" | "pillarConcrete";

export const DEFAULT_OBSTACLE_MATERIAL: ObstacleMaterial = "plaster";

export type SphereObstacle = {
  id: number;
  kind: "sphere";
  center: Vector;
  size: number;
  yawInRadians: number;
  isFixed: boolean;
  material: ObstacleMaterial;
};

export type BoxObstacle = {
  id: number;
  kind: "box";
  center: Vector;
  halfExtents: Vector;
  yawInRadians: number;
  isFixed: boolean;
  material: ObstacleMaterial;
};

export type Obstacle = SphereObstacle | BoxObstacle;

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

const MATERIAL_INDEX_BY_MATERIAL: Record<ObstacleMaterial, number> = {
  plaster: 0,
  brick: 1,
  darkConcrete: 2,
  pillarConcrete: 3,
};

const FLOATS_PER_HEADER = 8;
const FLOATS_PER_OBSTACLE = 12;
const MIN_RAY_DISTANCE = 1e-4;
const MIN_RAY_COMPONENT = 1e-8;
const MIN_PLANE_DENOMINATOR = 1e-4;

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

const clampCoordinate = (value: number, center: number, extent: number, halfExtent: number) => {
  const limit = Math.max(0, extent - halfExtent);

  return Math.min(center + limit, Math.max(center - limit, value));
};

const getBoundingHalfExtents = (
  obstacle: Pick<Obstacle, "kind" | "yawInRadians"> &
    ({ kind: "sphere"; size: number } | { kind: "box"; halfExtents: Vector }),
): Vector => {
  if (obstacle.kind === "sphere") {
    return [obstacle.size, obstacle.size, obstacle.size];
  }

  const [hx, hy, hz] = obstacle.halfExtents;
  const absCosine = Math.abs(Math.cos(obstacle.yawInRadians));
  const absSine = Math.abs(Math.sin(obstacle.yawInRadians));

  return [absCosine * hx + absSine * hz, hy, absSine * hx + absCosine * hz];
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
  halfExtents: Vector,
  yawInRadians: number,
): number | undefined => {
  const localOrigin = rotateY(subtract(ray.origin, center), -yawInRadians);
  const localDirection = rotateY(ray.direction, -yawInRadians);
  const [ox, oy, oz] = localOrigin;
  const [dx, dy, dz] = localDirection;
  const [hx, hy, hz] = halfExtents;
  const safeDx = Math.abs(dx) < MIN_RAY_COMPONENT ? MIN_RAY_COMPONENT : dx;
  const safeDy = Math.abs(dy) < MIN_RAY_COMPONENT ? MIN_RAY_COMPONENT : dy;
  const safeDz = Math.abs(dz) < MIN_RAY_COMPONENT ? MIN_RAY_COMPONENT : dz;

  const tx0 = (-hx - ox) / safeDx;
  const tx1 = (hx - ox) / safeDx;
  const ty0 = (-hy - oy) / safeDy;
  const ty1 = (hy - oy) / safeDy;
  const tz0 = (-hz - oz) / safeDz;
  const tz1 = (hz - oz) / safeDz;

  const entry = Math.max(Math.min(tx0, tx1), Math.min(ty0, ty1), Math.min(tz0, tz1));
  const exit = Math.min(Math.max(tx0, tx1), Math.max(ty0, ty1), Math.max(tz0, tz1));

  if (exit < Math.max(entry, MIN_RAY_DISTANCE) || entry <= MIN_RAY_DISTANCE) {
    return undefined;
  }

  return entry;
};

export const clampObstacleSize = (size: number) =>
  Math.min(MAX_OBSTACLE_SIZE, Math.max(MIN_OBSTACLE_SIZE, size));

export const clampBoxHalfExtents = ([hx, hy, hz]: Vector, [ex, ey, ez]: Vector): Vector => [
  Math.min(Math.min(MAX_BOX_HORIZONTAL_HALF_EXTENT, ex), Math.max(MIN_BOX_HALF_EXTENT, hx)),
  Math.min(Math.min(MAX_BOX_VERTICAL_HALF_EXTENT, ey), Math.max(MIN_BOX_HALF_EXTENT, hy)),
  Math.min(Math.min(MAX_BOX_HORIZONTAL_HALF_EXTENT, ez), Math.max(MIN_BOX_HALF_EXTENT, hz)),
];

export const clampCenterToDomain = (
  center: Vector,
  obstacle: Obstacle,
  boxExtent: Vector,
  boxCenterY: number,
): Vector => {
  const [cx, cy, cz] = center;
  const [ex, ey, ez] = boxExtent;
  const [hx, hy, hz] = getBoundingHalfExtents(obstacle);

  return [
    clampCoordinate(cx, 0, ex, hx),
    clampCoordinate(cy, boxCenterY, ey, hy),
    clampCoordinate(cz, 0, ez, hz),
  ];
};

export const clampObstacleToDomain = (
  obstacle: Obstacle,
  boxExtent: Vector,
  boxCenterY: number,
): Obstacle => {
  if (obstacle.kind === "sphere") {
    const clamped: SphereObstacle = {
      ...obstacle,
      size: clampObstacleSize(obstacle.size),
    };

    return {
      ...clamped,
      center: clampCenterToDomain(clamped.center, clamped, boxExtent, boxCenterY),
    };
  }

  const clamped: BoxObstacle = {
    ...obstacle,
    halfExtents: clampBoxHalfExtents(obstacle.halfExtents, boxExtent),
  };

  return {
    ...clamped,
    center: clampCenterToDomain(clamped.center, clamped, boxExtent, boxCenterY),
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

export const pickObstacle = (ray: Ray, obstacles: readonly Obstacle[]): ObstacleHit | undefined => {
  const maybeClosest = obstacles
    .flatMap((obstacle) => {
      const maybeDistance =
        obstacle.kind === "sphere"
          ? intersectSphere(ray, obstacle.center, obstacle.size)
          : intersectBox(ray, obstacle.center, obstacle.halfExtents, obstacle.yawInRadians);

      return maybeDistance === undefined
        ? []
        : [
            {
              id: obstacle.id,
              isFixed: obstacle.isFixed,
              distance: maybeDistance,
              position: add(ray.origin, scale(ray.direction, maybeDistance)),
            },
          ];
    })
    .toSorted((first, second) => first.distance - second.distance)
    .at(0);

  if (!maybeClosest || maybeClosest.isFixed) {
    return undefined;
  }

  return {
    id: maybeClosest.id,
    distance: maybeClosest.distance,
    position: maybeClosest.position,
  };
};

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
  boxCenterY: number,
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
  floats.set([boxCenterY], 5);

  for (const [index, obstacle] of visible.entries()) {
    const base = FLOATS_PER_HEADER + index * FLOATS_PER_OBSTACLE;
    const halfExtents: Vector =
      obstacle.kind === "sphere"
        ? [obstacle.size, obstacle.size, obstacle.size]
        : obstacle.halfExtents;
    floats.set(obstacle.center, base);
    uints.set([KIND_CODE_BY_KIND[obstacle.kind]], base + 3);
    floats.set([...halfExtents, obstacle.yawInRadians], base + 4);
    floats.set(obstacle.velocity, base + 8);
    uints.set([MATERIAL_INDEX_BY_MATERIAL[obstacle.material]], base + 11);
  }

  return buffer;
};
