override PARITY: u32 = 0u;

@group(0) @binding(0) var<uniform> level: Level;
@group(0) @binding(1) var pressure: texture_storage_3d<r32float, read_write>;
@group(0) @binding(2) var rhs: texture_storage_3d<r32float, read>;
@group(0) @binding(3) var diagonal: texture_storage_3d<r32float, read>;

fn neighborPressure(cell: vec3i, size: vec3i) -> f32 {
  if (!isInside(cell, size)) {
    return 0.0;
  }
  return textureLoad(pressure, cell).x;
}

// Only the opposite color is read. Solid cells stay at zero and the diagonal accounts
// for missing neighbors, closed faces and mirrored open boundaries.
@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec3i(textureDimensions(pressure));
  let cell = vec3i(vec3u(id.x * 2u + ((id.y + id.z + PARITY) & 1u), id.y, id.z));
  if (!isInside(cell, size)) {
    return;
  }
  let coefficient = textureLoad(diagonal, cell).x;
  if (coefficient <= 0.0) {
    textureStore(pressure, cell, vec4f(0.0));
    return;
  }
  let pairs = vec3f(
    neighborPressure(cell - axis(0u), size) + neighborPressure(cell + axis(0u), size),
    neighborPressure(cell - axis(1u), size) + neighborPressure(cell + axis(1u), size),
    neighborPressure(cell - axis(2u), size) + neighborPressure(cell + axis(2u), size),
  );
  let value = (dot(pairs, level.invCellSizeSquared) - textureLoad(rhs, cell).x) / coefficient;
  textureStore(pressure, cell, vec4f(sanitize(value, MAX_PRESSURE)));
}
