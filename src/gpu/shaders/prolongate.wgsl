@group(0) @binding(0) var coarse: texture_storage_3d<r32float, read>;
@group(0) @binding(1) var pressure: texture_storage_3d<r32float, read_write>;
@group(0) @binding(2) var solid: texture_3d<f32>;
@group(0) @binding(3) var coarseSolid: texture_3d<f32>;
@group(0) @binding(4) var<uniform> params: Params;

// Trilinear interpolation of the coarse correction, honouring the boundary conditions.
@compute @workgroup_size(WORKGROUP_SIZE, WORKGROUP_SIZE, WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let fineSize = textureDimensions(pressure);
  if (any(id >= fineSize)) {
    return;
  }

  let cell = vec3i(id);
  if (isSolidCell(solid, cell, vec3i(fineSize))) {
    textureStore(pressure, cell, vec4f(0.0));
    return;
  }

  let coarseSize = vec3i(textureDimensions(coarse));
  let position = (vec3f(id) + 0.5) * (vec3f(coarseSize) / vec3f(fineSize)) - 0.5;
  let base = vec3i(floor(position));
  let weight = position - floor(position);
  var weightedSum = 0.0;
  var totalWeight = 0.0;
  for (var corner = 0; corner < 8; corner++) {
    let offset = vec3i(corner & 1, (corner >> 1u) & 1, corner >> 2u);
    let coarseCell = base + offset;
    let clamped = clamp(coarseCell, vec3i(0), coarseSize - 1);
    if (isSolidCell(coarseSolid, clamped, coarseSize)) {
      continue;
    }
    let factors = mix(1.0 - weight, weight, vec3f(offset));
    let factor = factors.x * factors.y * factors.z;
    weightedSum += factor * boundarySign(coarseCell, coarseSize, params.windVelocity) * textureLoad(coarse, clamped).x;
    totalWeight += factor;
  }
  let correction = select(0.0, weightedSum / totalWeight, totalWeight > 0.0);
  let updated = sanitize(textureLoad(pressure, cell).x + correction, MAX_PRESSURE);
  textureStore(pressure, cell, vec4f(updated, 0.0, 0.0, 0.0));
}
