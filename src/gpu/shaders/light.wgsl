@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var scalars: texture_3d<f32>;
@group(0) @binding(2) var linearSampler: sampler;
@group(0) @binding(3) var light: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var<uniform> obstacles: ObstacleData;

const OBSTACLE_SHADOW_MIN_T = 1.0e-4;
const OBSTACLE_SHADOW_MAX_T = 100.0;
const OBSTACLE_SKY_TRANSMITTANCE = 0.25;

// Optical depth from a point to the domain boundary along a direction, in grid-cell units.
fn opticalDepth(start: vec3f, direction: vec3f, size: vec3f) -> f32 {
  let stepCount = u32(ceil(length(size) / LIGHT_STEP_IN_CELLS));
  let cellsPerUnit = size.y / (2.0 * view.boxExtent.y);
  let depthPerSample = LIGHT_STEP_IN_CELLS * view.extinction / cellsPerUnit;
  var position = start;
  var depth = 0.0;
  for (var stepIndex = 0u; stepIndex < stepCount; stepIndex++) {
    position += direction * LIGHT_STEP_IN_CELLS;
    if (any(position < vec3f(-0.5)) || any(position > size - 0.5) || depth > MAX_OPTICAL_DEPTH) {
      break;
    }
    let uv = (position + 0.5) / size;
    let density = textureSampleLevel(scalars, linearSampler, uv, 0.0).x * boundaryFade(uv);
    depth += density * depthPerSample;
  }
  return depth;
}

// Transmittance towards the key light (x) and the sky (y), stored at half resolution.
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id >= textureDimensions(light))) {
    return;
  }

  let lightSize = vec3f(textureDimensions(light));
  let uv = (vec3f(id) + 0.5) / lightSize;
  let size = vec3f(textureDimensions(scalars));
  let position = uv * size - 0.5;
  let boxCenter = vec3f(0.0, view.boxCenterY, 0.0);
  let worldPosition = boxCenter + (uv * 2.0 - 1.0) * view.boxExtent;
  let isLightBlocked = isOccludedByObstacles(worldPosition, view.lightDirection, OBSTACLE_SHADOW_MIN_T, OBSTACLE_SHADOW_MAX_T);
  let isSkyBlocked = isOccludedByObstacles(worldPosition, SKY_DIRECTION, OBSTACLE_SHADOW_MIN_T, OBSTACLE_SHADOW_MAX_T);
  let toLight = select(exp(-opticalDepth(position, view.lightDirection, size)), 0.0, isLightBlocked);
  let toSky = exp(-opticalDepth(position, SKY_DIRECTION, size)) * select(1.0, OBSTACLE_SKY_TRANSMITTANCE, isSkyBlocked);
  textureStore(light, id, vec4f(toLight, toSky, 0.0, 0.0));
}
