@group(0) @binding(0) var velocity: texture_3d<f32>;
@group(0) @binding(1) var centered: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(WORKGROUP_SIZE, WORKGROUP_SIZE, WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id >= textureDimensions(centered))) {
    return;
  }

  let cell = vec3i(id);
  let low = textureLoad(velocity, cell, 0).xyz;
  let high = vec3f(
    textureLoad(velocity, cell + axis(0u), 0).x,
    textureLoad(velocity, cell + axis(1u), 0).y,
    textureLoad(velocity, cell + axis(2u), 0).z,
  );
  textureStore(centered, cell, vec4f(0.5 * (low + high), 0.0));
}
