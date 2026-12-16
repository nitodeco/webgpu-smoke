@group(0) @binding(0) var velocity: texture_3d<f32>;
@group(0) @binding(1) var pressure: texture_storage_3d<r32float, read>;
@group(0) @binding(2) var output: texture_storage_3d<rgba16float, write>;
@group(0) @binding(3) var solid: texture_3d<f32>;
@group(0) @binding(4) var<uniform> params: Params;

fn loadPressure(cell: vec3i, size: vec3i, wind: vec3f) -> f32 {
  return boundarySign(cell, size, wind) * textureLoad(pressure, clamp(cell, vec3i(0), size - 1)).x;
}

@compute @workgroup_size(WORKGROUP_SIZE, WORKGROUP_SIZE, WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id >= textureDimensions(output))) {
    return;
  }

  let size = textureDimensions(pressure);
  let sizeInt = vec3i(size);
  let texel = vec3i(id);
  let current = textureLoad(velocity, texel, 0);
  var result = vec4f(0.0);
  for (var component = 0u; component < 3u; component++) {
    if (isFace(id, component, size) && !isWallFace(id, component)) {
      let solidFace = getSolidFace(solid, texel, component, sizeInt);
      if (solidFace.isSolid) {
        result[component] = sanitize(solidFace.velocity, MAX_VELOCITY);
      } else if (isInflowFace(id, component, size, params.windVelocity)) {
        result[component] = sanitize(params.windVelocity[component], MAX_VELOCITY);
      } else {
        let gradient = loadPressure(texel, sizeInt, params.windVelocity)
          - loadPressure(texel - axis(component), sizeInt, params.windVelocity);
        result[component] = sanitize(current[component] - gradient, MAX_VELOCITY);
      }
    }
  }
  textureStore(output, texel, result);
}
