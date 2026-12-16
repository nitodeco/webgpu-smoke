@group(0) @binding(0) var<uniform> obstacles: ObstacleData;
@group(0) @binding(1) var solid: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(solid);
  if (any(id >= size)) {
    return;
  }

  let count = min(obstacles.count, MAX_OBSTACLES);
  if (count == 0u) {
    textureStore(solid, id, vec4f(0.0));
    return;
  }

  let sizeFloat = vec3f(size);
  let extent = max(obstacles.boxExtent, vec3f(1.0e-6));
  let boxCenter = vec3f(0.0, obstacles.boxCenterY, 0.0);
  let worldPosition = boxCenter + ((vec3f(id) + 0.5) / sizeFloat * 2.0 - 1.0) * extent;
  let worldToGrid = sizeFloat / (2.0 * extent);

  var minDistance = 1.0e6;
  var velocity = vec3f(0.0);
  var isSolid = false;
  for (var index = 0u; index < count; index++) {
    let obstacle = obstacles.items[index];
    let distance = obstacleSdf(obstacle, worldPosition);
    if (distance <= 0.0 && distance < minDistance) {
      minDistance = distance;
      velocity = obstacle.velocity * worldToGrid;
      isSolid = true;
    }
  }

  let storedVelocity = sanitizeVec3(velocity, MAX_VELOCITY);
  textureStore(solid, id, select(vec4f(0.0), vec4f(storedVelocity, 1.0), isSolid));
}
