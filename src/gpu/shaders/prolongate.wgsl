@group(0) @binding(0) var coarse: texture_storage_3d<r32float, read>;
@group(0) @binding(1) var pressure: texture_storage_3d<r32float, read_write>;
@group(0) @binding(2) var solid: texture_3d<f32>;
@group(0) @binding(3) var coarseSolid: texture_3d<f32>;
@group(0) @binding(4) var<uniform> params: Params;

const PROLONGATE_WG_X = 8u;
const PROLONGATE_WG_Y = 4u;
const PROLONGATE_WG_Z = 4u;
// With coarseSize = ceil(fineSize / 2) and coarseSize >= 4, scale <= 4/7, so an 8x4x4 fine
// workgroup spans at most 6x4x4 = 96 unique clamped coarse cells (<= 128 threads).
const PROLONGATE_MAX_TILE_X = 6u;
const PROLONGATE_MAX_TILE_Y = 4u;
const PROLONGATE_MAX_TILE_Z = 4u;
const PROLONGATE_MAX_TILE_COUNT = PROLONGATE_MAX_TILE_X * PROLONGATE_MAX_TILE_Y * PROLONGATE_MAX_TILE_Z;

var<workgroup> tileCoarse: array<f32, PROLONGATE_MAX_TILE_COUNT>;
var<workgroup> tileCoarseFluid: array<u32, PROLONGATE_MAX_TILE_COUNT>;

fn prolongateTileIndex(tx: u32, ty: u32, tz: u32, extent: vec3u) -> u32 {
  return (tz * extent.y + ty) * extent.x + tx;
}

// Trilinear interpolation of the coarse correction, honouring the boundary conditions,
// using a shared-memory coarse pressure/fluid tile to cut coarse 3D texture loads ~10x+.
@compute @workgroup_size(PROLONGATE_WG_X, PROLONGATE_WG_Y, PROLONGATE_WG_Z)
fn main(
  @builtin(global_invocation_id) id: vec3u,
  @builtin(local_invocation_index) localIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3u,
) {
  let fineSize = textureDimensions(pressure);
  let coarseSize = vec3i(textureDimensions(coarse));
  let hasObstacles = params.hasObstacles != 0u;
  let scale = vec3f(coarseSize) / vec3f(fineSize);
  let wgBase = workgroupId * vec3u(PROLONGATE_WG_X, PROLONGATE_WG_Y, PROLONGATE_WG_Z);
  let wgMaxFine = min(
    wgBase + vec3u(PROLONGATE_WG_X - 1u, PROLONGATE_WG_Y - 1u, PROLONGATE_WG_Z - 1u),
    fineSize - vec3u(1u),
  );
  let minBase = vec3i(floor((vec3f(wgBase) + 0.5) * scale - 0.5));
  let maxBase = vec3i(floor((vec3f(wgMaxFine) + 0.5) * scale - 0.5));
  let tileMin = clamp(minBase, vec3i(0), coarseSize - vec3i(1));
  let tileMax = clamp(maxBase + vec3i(1), vec3i(0), coarseSize - vec3i(1));
  let tileExtent = vec3u(tileMax - tileMin + vec3i(1));
  let tileCount = tileExtent.x * tileExtent.y * tileExtent.z;

  if (localIndex < tileCount) {
    let tx = localIndex % tileExtent.x;
    let rem = localIndex / tileExtent.x;
    let ty = rem % tileExtent.y;
    let tz = rem / tileExtent.y;
    let sampleCell = tileMin + vec3i(i32(tx), i32(ty), i32(tz));
    if (hasObstacles && isSolidCell(coarseSolid, sampleCell, coarseSize)) {
      tileCoarse[localIndex] = 0.0;
      tileCoarseFluid[localIndex] = 0u;
    } else {
      tileCoarse[localIndex] = textureLoad(coarse, sampleCell).x;
      tileCoarseFluid[localIndex] = 1u;
    }
  }

  workgroupBarrier();

  if (any(id >= fineSize)) {
    return;
  }

  let cell = vec3i(id);
  if (hasObstacles && isSolidCell(solid, cell, vec3i(fineSize))) {
    textureStore(pressure, cell, vec4f(0.0));
    return;
  }

  let position = (vec3f(id) + 0.5) * scale - 0.5;
  let base = vec3i(floor(position));
  let weight = position - floor(position);
  var weightedSum = 0.0;
  var totalWeight = 0.0;
  for (var corner = 0; corner < 8; corner++) {
    let offset = vec3i(corner & 1, (corner >> 1u) & 1, corner >> 2u);
    let coarseCell = base + offset;
    let clamped = clamp(coarseCell, vec3i(0), coarseSize - vec3i(1));
    let localCoarse = vec3u(clamped - tileMin);
    let tileIdx = prolongateTileIndex(localCoarse.x, localCoarse.y, localCoarse.z, tileExtent);
    if (tileCoarseFluid[tileIdx] == 0u) {
      continue;
    }
    let factors = mix(1.0 - weight, weight, vec3f(offset));
    let factor = factors.x * factors.y * factors.z;
    weightedSum += factor * boundarySign(coarseCell, coarseSize, params.windVelocity) * tileCoarse[tileIdx];
    totalWeight += factor;
  }
  let correction = select(0.0, weightedSum / totalWeight, totalWeight > 0.0);
  let updated = sanitize(textureLoad(pressure, cell).x + correction, MAX_PRESSURE);
  textureStore(pressure, cell, vec4f(updated, 0.0, 0.0, 0.0));
}
