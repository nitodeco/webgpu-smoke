@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var velocity: texture_3d<f32>;
@group(0) @binding(2) var forward: texture_3d<f32>;
@group(0) @binding(3) var centered: texture_3d<f32>;
@group(0) @binding(4) var linearSampler: sampler;
@group(0) @binding(5) var forces: texture_3d<f32>;
@group(0) @binding(6) var output: texture_storage_3d<rgba16float, write>;

const SPONGE_WIDTH_IN_CELLS = 4.0;
const SPONGE_RATE_PER_SECOND = 8.0;
const EXCESS_SPEED_THRESHOLD = 1.5;
const EXCESS_SPEED_DAMPING = 4.0;

// Absorbing layer along the open sides and for top backflow/tangential swirl keeps the far field quiescent.
fn spongeDamping(position: vec3f, size: vec3f, component: u32, velocityValue: f32, dt: f32) -> f32 {
  let distanceToSide = min(min(position.x, size.x - 1.0 - position.x), min(position.z, size.z - 1.0 - position.z));
  let sideDepth = saturate(1.0 - (distanceToSide + 0.5) / SPONGE_WIDTH_IN_CELLS);
  let distanceToTop = size.y - 1.0 - position.y;
  let isTopOutflow = component == 1u && velocityValue > 0.0;
  let topDepth = select(saturate(1.0 - (distanceToTop + 0.5) / SPONGE_WIDTH_IN_CELLS), 0.0, isTopOutflow);
  let depth = max(sideDepth, topDepth);
  return exp(-SPONGE_RATE_PER_SECOND * depth * depth * dt);
}

fn dampExcessSpeed(value: f32, speedScale: f32, dt: f32) -> f32 {
  let excess = max(abs(value) / max(speedScale, 1.0) - EXCESS_SPEED_THRESHOLD, 0.0);
  return value * exp(-EXCESS_SPEED_DAMPING * excess * excess * dt);
}

fn loadForce(cell: vec3i, size: vec3i) -> vec3f {
  return textureLoad(forces, clamp(cell, vec3i(0), size - 1), 0).xyz;
}

@compute @workgroup_size(WORKGROUP_SIZE, WORKGROUP_SIZE, WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id >= textureDimensions(output))) {
    return;
  }

  let size = textureDimensions(centered);
  let sizeFloat = vec3f(size);
  let speedScale = characteristicSpeed(params, sizeFloat.y);
  let maxSpeed = maxAllowedSpeed(params, sizeFloat.y);
  let texel = vec3i(id);
  let original = textureLoad(velocity, texel, 0);
  let predicted = textureLoad(forward, texel, 0);
  var result = vec4f(0.0);
  for (var component = 0u; component < 3u; component++) {
    if (!isFace(id, component, size)) {
      continue;
    }

    let position = facePosition(id, component);
    let offset = 0.5 * vec3f(axis(component));
    let source = trace(centered, linearSampler, position, params.dt);
    let reversed = sampleFace(forward, linearSampler, trace(centered, linearSampler, position, -params.dt), component);
    let corrected = predicted[component] + 0.5 * (original[component] - reversed);
    let range = cornerRange(velocity, source + offset);
    let limited = select(
      clamp(corrected, range[0][component], range[1][component]),
      0.0,
      !isInOpenDomain(source, sizeFloat),
    );
    let force = 0.5 * (loadForce(texel, vec3i(size)) + loadForce(texel - axis(component), vec3i(size)));
    let forced = limited + params.dt * force[component];
    let damped = dampExcessSpeed(forced, speedScale, params.dt) * spongeDamping(position, sizeFloat, component, forced, params.dt);
    let emitted = mix(damped, params.emitterVelocity[component], emitterFalloff(params, position));
    result[component] = select(sanitize(emitted, maxSpeed), 0.0, isWallFace(id, component));
  }
  textureStore(output, texel, result);
}
