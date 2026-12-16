@group(0) @binding(0) var centered: texture_3d<f32>;
@group(0) @binding(1) var curl: texture_storage_3d<rgba16float, write>;

fn load(cell: vec3i, size: vec3i) -> vec3f {
  return textureLoad(centered, clamp(cell, vec3i(0), size - 1), 0).xyz;
}

@compute @workgroup_size(WORKGROUP_SIZE, WORKGROUP_SIZE, WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec3i(textureDimensions(curl));
  let cell = vec3i(id);
  if (!isInside(cell, size)) {
    return;
  }

  let left = load(cell - axis(0u), size);
  let right = load(cell + axis(0u), size);
  let down = load(cell - axis(1u), size);
  let up = load(cell + axis(1u), size);
  let back = load(cell - axis(2u), size);
  let front = load(cell + axis(2u), size);
  let vorticity = sanitizeVec3(
    0.5 * vec3f(
      (up.z - down.z) - (front.y - back.y),
      (front.x - back.x) - (right.z - left.z),
      (right.y - left.y) - (up.x - down.x),
    ),
    MAX_HALF_FLOAT,
  );
  textureStore(curl, cell, vec4f(vorticity, sanitize(length(vorticity), MAX_HALF_FLOAT)));
}
