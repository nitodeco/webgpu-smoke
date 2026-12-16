export type Vector = readonly [number, number, number];

export type Orbit = {
  azimuth: number;
  elevation: number;
  distance: number;
};

export type CameraBasis = {
  position: Vector;
  right: Vector;
  up: Vector;
  forward: Vector;
};

const WORLD_UP: Vector = [0, 1, 0];

const subtract = ([ax, ay, az]: Vector, [bx, by, bz]: Vector): Vector => [
  ax - bx,
  ay - by,
  az - bz,
];

const cross = ([ax, ay, az]: Vector, [bx, by, bz]: Vector): Vector => [
  ay * bz - az * by,
  az * bx - ax * bz,
  ax * by - ay * bx,
];

const normalize = (vector: Vector): Vector => {
  const [x, y, z] = vector;
  const length = Math.hypot(x, y, z) || 1;

  return [x / length, y / length, z / length];
};

export const getDirection = (azimuth: number, elevation: number): Vector => [
  Math.cos(elevation) * Math.sin(azimuth),
  Math.sin(elevation),
  Math.cos(elevation) * Math.cos(azimuth),
];

export const getCameraBasis = (
  { azimuth, elevation, distance }: Orbit,
  target: Vector,
): CameraBasis => {
  const [directionX, directionY, directionZ] = getDirection(azimuth, elevation);
  const [targetX, targetY, targetZ] = target;
  const position: Vector = [
    targetX + directionX * distance,
    targetY + directionY * distance,
    targetZ + directionZ * distance,
  ];
  const forward = normalize(subtract(target, position));
  const right = normalize(cross(forward, WORLD_UP));

  return { position, right, up: cross(right, forward), forward };
};
