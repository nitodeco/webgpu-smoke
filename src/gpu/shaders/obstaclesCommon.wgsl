const MAX_OBSTACLES = 16u;
const OBSTACLE_SPHERE = 0u;
const OBSTACLE_BOX = 1u;
const MIN_RAY_COMPONENT = 1.0e-8;

struct Obstacle {
  center: vec3f,
  kind: u32,
  halfExtents: vec3f,
  yaw: f32,
  velocity: vec3f,
  materialIndex: u32,
}

struct ObstacleData {
  boxExtent: vec3f,
  count: u32,
  selectedIndex: i32,
  boxCenterY: f32,
  _pad1: u32,
  _pad2: u32,
  items: array<Obstacle, 16>,
}

struct ObstacleRayHit {
  t: f32,
  normal: vec3f,
  index: i32,
}

fn rotateY(value: vec3f, angle: f32) -> vec3f {
  let c = cos(angle);
  let s = sin(angle);
  return vec3f(c * value.x + s * value.z, value.y, -s * value.x + c * value.z);
}

fn obstacleSdf(obstacle: Obstacle, worldPosition: vec3f) -> f32 {
  let offset = worldPosition - obstacle.center;
  if (obstacle.kind == OBSTACLE_SPHERE) {
    return length(offset) - obstacle.halfExtents.x;
  }

  let local = rotateY(offset, -obstacle.yaw);
  let q = abs(local) - obstacle.halfExtents;
  return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn intersectSphereObstacle(
  origin: vec3f,
  direction: vec3f,
  center: vec3f,
  radius: f32,
  tMin: f32,
  tMax: f32,
) -> ObstacleRayHit {
  let oc = origin - center;
  let b = dot(oc, direction);
  let c = dot(oc, oc) - radius * radius;
  let discriminant = b * b - c;
  if (discriminant < 0.0) {
    return ObstacleRayHit(tMax, vec3f(0.0), -1);
  }

  let t = -b - sqrt(discriminant);
  if (t <= tMin || t >= tMax) {
    return ObstacleRayHit(tMax, vec3f(0.0), -1);
  }

  let hitPosition = origin + direction * t;
  return ObstacleRayHit(t, normalize(hitPosition - center), 0);
}

fn intersectBoxObstacle(
  origin: vec3f,
  direction: vec3f,
  center: vec3f,
  halfExtents: vec3f,
  yaw: f32,
  tMin: f32,
  tMax: f32,
) -> ObstacleRayHit {
  let localOrigin = rotateY(origin - center, -yaw);
  let localDirection = rotateY(direction, -yaw);
  let safeDirection = select(localDirection, vec3f(MIN_RAY_COMPONENT), abs(localDirection) < vec3f(MIN_RAY_COMPONENT));
  let inverseDirection = 1.0 / safeDirection;
  let t0 = (-halfExtents - localOrigin) * inverseDirection;
  let t1 = (halfExtents - localOrigin) * inverseDirection;
  let entry = min(t0, t1);
  let exit = max(t0, t1);
  let tEnter = max(max(entry.x, entry.y), entry.z);
  let tExit = min(min(exit.x, exit.y), exit.z);

  if (tExit < max(tEnter, tMin) || tEnter <= tMin || tEnter >= tMax) {
    return ObstacleRayHit(tMax, vec3f(0.0), -1);
  }

  var localNormal = vec3f(0.0, 0.0, -sign(safeDirection.z));
  if (entry.x >= entry.y && entry.x >= entry.z) {
    localNormal = vec3f(-sign(safeDirection.x), 0.0, 0.0);
  } else if (entry.y >= entry.z) {
    localNormal = vec3f(0.0, -sign(safeDirection.y), 0.0);
  }

  return ObstacleRayHit(tEnter, rotateY(localNormal, yaw), 0);
}

fn intersectObstacles(
  origin: vec3f,
  direction: vec3f,
  tMin: f32,
  tMax: f32,
) -> ObstacleRayHit {
  var closest = ObstacleRayHit(tMax, vec3f(0.0), -1);
  let count = min(obstacles.count, MAX_OBSTACLES);
  for (var index = 0u; index < count; index++) {
    let obstacle = obstacles.items[index];
    var hit = ObstacleRayHit(closest.t, vec3f(0.0), -1);
    if (obstacle.kind == OBSTACLE_SPHERE) {
      hit = intersectSphereObstacle(origin, direction, obstacle.center, obstacle.halfExtents.x, tMin, closest.t);
    } else {
      hit = intersectBoxObstacle(origin, direction, obstacle.center, obstacle.halfExtents, obstacle.yaw, tMin, closest.t);
    }
    if (hit.index >= 0) {
      closest = ObstacleRayHit(hit.t, hit.normal, i32(index));
    }
  }
  return closest;
}

fn isOccludedByObstacles(
  origin: vec3f,
  direction: vec3f,
  tMin: f32,
  tMax: f32,
) -> bool {
  let count = min(obstacles.count, MAX_OBSTACLES);
  for (var index = 0u; index < count; index++) {
    let obstacle = obstacles.items[index];
    if (obstacleSdf(obstacle, origin) <= 0.0) {
      return true;
    }
    var hit = ObstacleRayHit(tMax, vec3f(0.0), -1);
    if (obstacle.kind == OBSTACLE_SPHERE) {
      hit = intersectSphereObstacle(origin, direction, obstacle.center, obstacle.halfExtents.x, tMin, tMax);
    } else {
      hit = intersectBoxObstacle(origin, direction, obstacle.center, obstacle.halfExtents, obstacle.yaw, tMin, tMax);
    }
    if (hit.index >= 0) {
      return true;
    }
  }
  return false;
}
