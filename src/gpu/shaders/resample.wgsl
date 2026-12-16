const WORKGROUP_SIZE_X = 8u;
const WORKGROUP_SIZE_Y = 4u;
const WORKGROUP_SIZE_Z = 2u;
const MAX_VELOCITY = 4096.0;
const MAX_SCALAR = 16.0;
const FLOAT_EXPONENT_MASK = 0x7f800000u;

@group(0) @binding(0) var sourceField: texture_3d<f32>;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var targetField: texture_storage_3d<rgba16float, write>;

fn sanitize(value: f32, limit: f32) -> f32 {
  let isFinite = (bitcast<u32>(value) & FLOAT_EXPONENT_MASK) != FLOAT_EXPONENT_MASK;
  return select(0.0, clamp(value, -limit, limit), isFinite);
}

fn axis(index: u32) -> vec3u {
  return vec3u(u32(index == 0u), u32(index == 1u), u32(index == 2u));
}

@compute @workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z)
fn resampleScalars(@builtin(global_invocation_id) id: vec3u) {
  let targetSize = textureDimensions(targetField);
  if (any(id >= targetSize)) {
    return;
  }

  let uv = (vec3f(id) + 0.5) / vec3f(targetSize);
  let sampled = textureSampleLevel(sourceField, linearSampler, uv, 0.0);
  let density = max(sanitize(sampled.x, MAX_SCALAR), 0.0);
  let temperature = max(sanitize(sampled.y, MAX_SCALAR), 0.0);
  textureStore(targetField, vec3i(id), vec4f(density, temperature, sampled.zw));
}

@compute @workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z)
fn resampleVelocity(@builtin(global_invocation_id) id: vec3u) {
  let targetTexSize = textureDimensions(targetField);
  if (any(id >= targetTexSize)) {
    return;
  }

  let targetDomainSize = targetTexSize - 1u;
  let targetDomainFloat = vec3f(targetDomainSize);
  let sourceTexSize = vec3f(textureDimensions(sourceField));
  let sourceDomainFloat = sourceTexSize - 1.0;
  let velocityScale = targetDomainFloat / sourceDomainFloat;
  var result = vec4f(0.0);

  for (var component = 0u; component < 3u; component++) {
    let axisOffset = axis(component);
    if (!all(id < targetDomainSize + axisOffset)) {
      continue;
    }

    if (component == 1u && id.y == 0u) {
      continue;
    }

    let halfAxis = 0.5 * vec3f(axisOffset);
    let facePosition = vec3f(id) - halfAxis;
    let normalizedPosition = (facePosition + 0.5) / targetDomainFloat;
    let sourceUv = (normalizedPosition * sourceDomainFloat + halfAxis) / sourceTexSize;
    let sampled = textureSampleLevel(sourceField, linearSampler, sourceUv, 0.0)[component];
    result[component] = sanitize(sampled * velocityScale[component], MAX_VELOCITY);
  }

  textureStore(targetField, vec3i(id), result);
}
