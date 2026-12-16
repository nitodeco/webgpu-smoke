@group(0) @binding(0) var<uniform> level: Level;
@group(0) @binding(1) var pressure: texture_storage_3d<r32float, read>;
@group(0) @binding(2) var rhs: texture_storage_3d<r32float, read>;
@group(0) @binding(3) var coarseRhs: texture_storage_3d<r32float, write>;
@group(0) @binding(4) var coarsePressure: texture_storage_3d<r32float, write>;
@group(0) @binding(5) var solid: texture_3d<f32>;
@group(0) @binding(6) var coarseSolid: texture_3d<f32>;
@group(0) @binding(7) var<uniform> params: Params;

// Fused residual computation and full-weighting restriction onto the next coarser level.
@compute @workgroup_size(WORKGROUP_SIZE, WORKGROUP_SIZE, WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let coarseSize = textureDimensions(coarseRhs);
  if (any(id >= coarseSize)) {
    return;
  }

  if (isSolidCell(coarseSolid, vec3i(id), vec3i(coarseSize))) {
    textureStore(coarseRhs, id, vec4f(0.0));
    textureStore(coarsePressure, id, vec4f(0.0));
    return;
  }

  let size = vec3i(textureDimensions(pressure));
  let ratio = vec3f(size) / vec3f(coarseSize);
  let start = vec3f(id) * ratio;
  let end = vec3f(id + vec3u(1u)) * ratio;
  let low = vec3i(floor(start));
  let high = min(vec3i(ceil(end)) - vec3i(1), size - vec3i(1));
  var residual = 0.0;
  for (var z = low.z; z <= high.z; z++) {
    let wz = max(min(f32(z + 1), end.z) - max(f32(z), start.z), 0.0);
    for (var y = low.y; y <= high.y; y++) {
      let wy = max(min(f32(y + 1), end.y) - max(f32(y), start.y), 0.0);
      for (var x = low.x; x <= high.x; x++) {
        let wx = max(min(f32(x + 1), end.x) - max(f32(x), start.x), 0.0);
        let weight = wx * wy * wz;
        let cell = vec3i(x, y, z);
        if (weight <= 0.0 || isSolidCell(solid, cell, size)) {
          continue;
        }
        let neighbors = gatherNeighbors(cell, size, params.windVelocity);
        let laplacian = neighbors.x - neighbors.y * textureLoad(pressure, cell).x;
        residual += weight * (textureLoad(rhs, cell).x - laplacian);
      }
    }
  }
  let coarseVolume = ratio.x * ratio.y * ratio.z;
  textureStore(coarseRhs, id, vec4f(residual / coarseVolume, 0.0, 0.0, 0.0));
  textureStore(coarsePressure, id, vec4f(0.0));
}
