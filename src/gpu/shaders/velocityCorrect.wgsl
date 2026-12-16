@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var velocity: texture_3d<f32>;
@group(0) @binding(2) var forward: texture_3d<f32>;
@group(0) @binding(3) var centered: texture_3d<f32>;
@group(0) @binding(4) var linearSampler: sampler;
@group(0) @binding(5) var forces: texture_3d<f32>;
@group(0) @binding(6) var output: texture_storage_3d<rgba16float, write>;

const SPONGE_WIDTH_IN_CELLS = 4.0;
const SPONGE_RATE_PER_SECOND = 8.0;

// Absorbing layer along the open side boundaries keeps the far field quiescent.
fn spongeDamping(position: vec3f, size: vec3f, dt: f32) -> f32 {
  let distanceToSide = min(min(position.x, size.x - 1.0 - position.x), min(position.z, size.z - 1.0 - position.z));
  let depth = saturate(1.0 - (distanceToSide + 0.5) / SPONGE_WIDTH_IN_CELLS);
  return exp(-SPONGE_RATE_PER_SECOND * depth * depth * dt);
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
    let limited = clamp(corrected, range[0][component], range[1][component]);
    let force = 0.5 * (loadForce(texel, vec3i(size)) + loadForce(texel - axis(component), vec3i(size)));
    let accelerated = (limited + params.dt * force[component]) * spongeDamping(position, vec3f(size), params.dt);
    let emitted = mix(accelerated, params.emitterVelocity[component], emitterFalloff(params, position));
    result[component] = select(emitted, 0.0, isWallFace(id, component));
  }
  textureStore(output, texel, result);
}
