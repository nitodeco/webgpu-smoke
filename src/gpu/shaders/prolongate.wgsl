@group(0) @binding(0) var coarse: texture_storage_3d<r32float, read>;
@group(0) @binding(1) var pressure: texture_storage_3d<r32float, read_write>;

fn loadCoarse(cell: vec3i, size: vec3i) -> f32 {
  return boundarySign(cell, size) * textureLoad(coarse, clamp(cell, vec3i(0), size - 1)).x;
}

// Trilinear interpolation of the coarse correction, honouring the boundary conditions.
@compute @workgroup_size(WORKGROUP_SIZE, WORKGROUP_SIZE, WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id >= textureDimensions(pressure))) {
    return;
  }

  let coarseSize = vec3i(textureDimensions(coarse));
  let position = vec3f(id) * 0.5 - 0.25;
  let base = vec3i(floor(position));
  let weight = position - floor(position);
  var correction = 0.0;
  for (var corner = 0; corner < 8; corner++) {
    let offset = vec3i(corner & 1, (corner >> 1u) & 1, corner >> 2u);
    let factors = mix(1.0 - weight, weight, vec3f(offset));
    correction += factors.x * factors.y * factors.z * loadCoarse(base + offset, coarseSize);
  }
  let cell = vec3i(id);
  let updated = sanitize(textureLoad(pressure, cell).x + correction, MAX_PRESSURE);
  textureStore(pressure, cell, vec4f(updated, 0.0, 0.0, 0.0));
}
