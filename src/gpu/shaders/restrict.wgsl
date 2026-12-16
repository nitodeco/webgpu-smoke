@group(0) @binding(0) var<uniform> level: Level;
@group(0) @binding(1) var pressure: texture_storage_3d<r32float, read>;
@group(0) @binding(2) var rhs: texture_storage_3d<r32float, read>;
@group(0) @binding(3) var coarseRhs: texture_storage_3d<r32float, write>;
@group(0) @binding(4) var coarsePressure: texture_storage_3d<r32float, write>;
@group(0) @binding(5) var diagonal: texture_3d<f32>;
@group(0) @binding(6) var coarseSolid: texture_3d<f32>;
@group(0) @binding(7) var<uniform> params: Params;

fn pressureAt(cell: vec3i, size: vec3i) -> f32 {
  if (!isInside(cell, size)) {
    return 0.0;
  }
  return textureLoad(pressure, cell).x;
}

fn residualAt(cell: vec3i, size: vec3i) -> f32 {
  let coefficient = textureLoad(diagonal, cell, 0).x;
  if (coefficient == 0.0) {
    return 0.0;
  }
  let pairs = vec3f(
    pressureAt(cell - axis(0u), size) + pressureAt(cell + axis(0u), size),
    pressureAt(cell - axis(1u), size) + pressureAt(cell + axis(1u), size),
    pressureAt(cell - axis(2u), size) + pressureAt(cell + axis(2u), size),
  );
  let laplacian = dot(pairs, level.invCellSizeSquared) - coefficient * textureLoad(pressure, cell).x;
  return textureLoad(rhs, cell).x - laplacian;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let coarseSize = textureDimensions(coarseRhs);
  let size = vec3i(textureDimensions(pressure));
  let hasObstacles = params.hasObstacles != 0u;
  let ratio = vec3f(size) / vec3f(coarseSize);
  if (any(id >= coarseSize)) {
    return;
  }

  if (hasObstacles && isSolidCell(coarseSolid, vec3i(id), vec3i(coarseSize))) {
    textureStore(coarseRhs, id, vec4f(0.0));
    textureStore(coarsePressure, id, vec4f(0.0));
    return;
  }

  let start = vec3f(id) * ratio;
  let end = vec3f(id + vec3u(1u)) * ratio;
  let low = vec3i(floor(start));
  let high = min(vec3i(ceil(end)) - vec3i(1), size - vec3i(1));
  var residual = 0.0;
  for (var z = low.z; z <= high.z; z++) {
    let weightZ = max(min(f32(z + 1), end.z) - max(f32(z), start.z), 0.0);
    for (var y = low.y; y <= high.y; y++) {
      let weightY = max(min(f32(y + 1), end.y) - max(f32(y), start.y), 0.0);
      for (var x = low.x; x <= high.x; x++) {
        let weightX = max(min(f32(x + 1), end.x) - max(f32(x), start.x), 0.0);
        let weight = weightX * weightY * weightZ;
        residual += weight * residualAt(vec3i(x, y, z), size);
      }
    }
  }
  let coarseVolume = ratio.x * ratio.y * ratio.z;
  textureStore(coarseRhs, id, vec4f(residual / coarseVolume, 0.0, 0.0, 0.0));
  textureStore(coarsePressure, id, vec4f(0.0));
}
