@group(0) @binding(0) var<uniform> level: Level;
@group(0) @binding(1) var pressure: texture_storage_3d<r32float, read>;
@group(0) @binding(2) var rhs: texture_storage_3d<r32float, read>;
@group(0) @binding(3) var coarseRhs: texture_storage_3d<r32float, write>;
@group(0) @binding(4) var coarsePressure: texture_storage_3d<r32float, write>;
@group(0) @binding(5) var solid: texture_3d<f32>;
@group(0) @binding(6) var coarseSolid: texture_3d<f32>;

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
  var residual = 0.0;
  for (var child = 0; child < 8; child++) {
    let cell = vec3i(id) * 2 + vec3i(child & 1, (child >> 1u) & 1, child >> 2u);
    if (isSolidCell(solid, cell, size)) {
      continue;
    }
    let neighbors = gatherNeighbors(cell, size);
    let laplacian = (neighbors.x - neighbors.y * textureLoad(pressure, cell).x) / level.cellSizeSquared;
    residual += textureLoad(rhs, cell).x - laplacian;
  }
  textureStore(coarseRhs, id, vec4f(residual / 8.0, 0.0, 0.0, 0.0));
  textureStore(coarsePressure, id, vec4f(0.0));
}
