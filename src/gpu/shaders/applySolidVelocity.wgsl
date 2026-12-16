@group(0) @binding(0) var velocity: texture_3d<f32>;
@group(0) @binding(1) var solid: texture_3d<f32>;
@group(0) @binding(2) var output: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(WORKGROUP_SIZE, WORKGROUP_SIZE, WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id >= textureDimensions(output))) {
    return;
  }

  let size = textureDimensions(solid);
  let texel = vec3i(id);
  let current = textureLoad(velocity, texel, 0);
  var result = vec4f(0.0);
  for (var component = 0u; component < 3u; component++) {
    if (!isFace(id, component, size)) {
      continue;
    }
    if (isWallFace(id, component)) {
      continue;
    }
    let solidFace = getSolidFace(solid, texel, component, vec3i(size));
    result[component] = select(current[component], sanitize(solidFace.velocity, MAX_VELOCITY), solidFace.isSolid);
  }
  textureStore(output, texel, result);
}
