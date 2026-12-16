@group(0) @binding(0) var velocity: texture_3d<f32>;
@group(0) @binding(1) var divergence: texture_storage_3d<r32float, write>;
@group(0) @binding(2) var solid: texture_3d<f32>;

@compute @workgroup_size(WORKGROUP_SIZE, WORKGROUP_SIZE, WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(divergence);
  if (any(id >= size)) {
    return;
  }

  let cell = vec3i(id);
  if (isSolidCell(solid, cell, vec3i(size))) {
    textureStore(divergence, cell, vec4f(0.0));
    return;
  }
  let low = textureLoad(velocity, cell, 0).xyz;
  let high = vec3f(
    textureLoad(velocity, cell + axis(0u), 0).x,
    textureLoad(velocity, cell + axis(1u), 0).y,
    textureLoad(velocity, cell + axis(2u), 0).z,
  );
  let delta = high - low;
  textureStore(divergence, cell, vec4f(sanitize(delta.x + delta.y + delta.z, MAX_PRESSURE), 0.0, 0.0, 0.0));
}
