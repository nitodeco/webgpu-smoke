override PARITY: u32 = 0u;

@group(0) @binding(0) var<uniform> level: Level;
@group(0) @binding(1) var pressure: texture_storage_3d<r32float, read_write>;
@group(0) @binding(2) var rhs: texture_storage_3d<r32float, read>;
@group(0) @binding(3) var solid: texture_3d<f32>;
@group(0) @binding(4) var<uniform> params: Params;

// Red-black Gauss-Seidel: each dispatch updates one colour in place.
@compute @workgroup_size(WORKGROUP_SIZE, WORKGROUP_SIZE, WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec3i(textureDimensions(pressure));
  let cell = vec3i(i32(id.x * 2u + ((id.y + id.z + PARITY) & 1u)), i32(id.y), i32(id.z));
  if (!isInside(cell, size)) {
    return;
  }

  if (isSolidCell(solid, cell, size)) {
    textureStore(pressure, cell, vec4f(0.0));
    return;
  }

  let neighbors = gatherNeighbors(cell, size, params.windVelocity);
  if (neighbors.y <= 0.0) {
    textureStore(pressure, cell, vec4f(0.0));
    return;
  }

  let value = (neighbors.x - textureLoad(rhs, cell).x) / neighbors.y;
  textureStore(pressure, cell, vec4f(sanitize(value, MAX_PRESSURE), 0.0, 0.0, 0.0));
}
