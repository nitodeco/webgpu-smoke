@group(0) @binding(0) var velocity: texture_3d<f32>;
@group(0) @binding(1) var pressure: texture_storage_3d<r32float, read>;
@group(0) @binding(2) var output: texture_storage_3d<rgba16float, write>;

fn loadPressure(cell: vec3i, size: vec3i) -> f32 {
  return boundarySign(cell, size) * textureLoad(pressure, clamp(cell, vec3i(0), size - 1)).x;
}

@compute @workgroup_size(WORKGROUP_SIZE, WORKGROUP_SIZE, WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id >= textureDimensions(output))) {
    return;
  }

  let size = textureDimensions(pressure);
  let texel = vec3i(id);
  let current = textureLoad(velocity, texel, 0);
  var result = vec4f(0.0);
  for (var component = 0u; component < 3u; component++) {
    let isFloor = component == 1u && id.y == 0u;
    if (isFace(id, component, size) && !isFloor) {
      let gradient = loadPressure(texel, vec3i(size)) - loadPressure(texel - axis(component), vec3i(size));
      result[component] = current[component] - gradient;
    }
  }
  textureStore(output, texel, result);
}
