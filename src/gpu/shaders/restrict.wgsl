@group(0) @binding(0) var<uniform> level: Level;
@group(0) @binding(1) var pressure: texture_storage_3d<r32float, read>;
@group(0) @binding(2) var rhs: texture_storage_3d<r32float, read>;
@group(0) @binding(3) var coarseRhs: texture_storage_3d<r32float, write>;
@group(0) @binding(4) var coarsePressure: texture_storage_3d<r32float, write>;
@group(0) @binding(5) var solid: texture_3d<f32>;
@group(0) @binding(6) var coarseSolid: texture_3d<f32>;
@group(0) @binding(7) var<uniform> params: Params;

const RESTRICT_WG_X = 4u;
const RESTRICT_WG_Y = 4u;
const RESTRICT_WG_Z = 4u;
const RESTRICT_THREADS = RESTRICT_WG_X * RESTRICT_WG_Y * RESTRICT_WG_Z;
// Each 4-cell coarse span covers at most 9 fine cells (ratio <= 2.0), plus a 1-cell halo on each side.
const RESTRICT_MAX_TILE_DIM = 11u;
const RESTRICT_MAX_TILE_COUNT = RESTRICT_MAX_TILE_DIM * RESTRICT_MAX_TILE_DIM * RESTRICT_MAX_TILE_DIM;

var<workgroup> tilePressure: array<f32, RESTRICT_MAX_TILE_COUNT>;
var<workgroup> tileFluid: array<f32, RESTRICT_MAX_TILE_COUNT>;

fn restrictTileIndex(tx: u32, ty: u32, tz: u32, extent: vec3u) -> u32 {
  return (tz * extent.y + ty) * extent.x + tx;
}

// Fused residual computation and full-weighting restriction onto the next coarser level,
// cooperatively caching the workgroup's dynamic-span fine pressure and fluid mask (plus 6-connected
// face halos) in shared memory to avoid redundant 7-point Laplacian loads.
@compute @workgroup_size(RESTRICT_WG_X, RESTRICT_WG_Y, RESTRICT_WG_Z)
fn main(
  @builtin(global_invocation_id) id: vec3u,
  @builtin(local_invocation_index) localIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3u,
) {
  let coarseSize = textureDimensions(coarseRhs);
  let size = vec3i(textureDimensions(pressure));
  let hasObstacles = params.hasObstacles != 0u;
  let ratio = vec3f(size) / vec3f(coarseSize);
  let wgBase = workgroupId * vec3u(RESTRICT_WG_X, RESTRICT_WG_Y, RESTRICT_WG_Z);
  let wgEndCoarse = min(wgBase + vec3u(RESTRICT_WG_X, RESTRICT_WG_Y, RESTRICT_WG_Z), coarseSize);
  let fineLow = vec3i(floor(vec3f(wgBase) * ratio));
  let fineHigh = min(vec3i(ceil(vec3f(wgEndCoarse) * ratio)) - vec3i(1), size - vec3i(1));
  let tileOrigin = fineLow - vec3i(1);
  let tileExtent = vec3u(fineHigh - fineLow + vec3i(3));
  let tileCount = tileExtent.x * tileExtent.y * tileExtent.z;

  for (var flat = localIndex; flat < tileCount; flat += RESTRICT_THREADS) {
    let tx = flat % tileExtent.x;
    let rem = flat / tileExtent.x;
    let ty = rem % tileExtent.y;
    let tz = rem / tileExtent.y;
    let isHaloX = tx == 0u || tx == tileExtent.x - 1u;
    let isHaloY = ty == 0u || ty == tileExtent.y - 1u;
    let isHaloZ = tz == 0u || tz == tileExtent.z - 1u;
    if (u32(isHaloX) + u32(isHaloY) + u32(isHaloZ) > 1u) {
      continue;
    }

    let sampleCell = tileOrigin + vec3i(i32(tx), i32(ty), i32(tz));
    if (isInside(sampleCell, size) && (!hasObstacles || !isSolidCell(solid, sampleCell, size))) {
      tilePressure[flat] = textureLoad(pressure, sampleCell).x;
      tileFluid[flat] = 1.0;
    } else {
      tilePressure[flat] = 0.0;
      tileFluid[flat] = 0.0;
    }
  }

  workgroupBarrier();

  if (any(id >= coarseSize)) {
    return;
  }

  if (hasObstacles && isSolidCell(coarseSolid, vec3i(id), vec3i(coarseSize))) {
    textureStore(coarseRhs, id, vec4f(0.0));
    textureStore(coarsePressure, id, vec4f(0.0));
    return;
  }

  let wind = params.windVelocity;
  let wx = level.invCellSizeSquared.x;
  let wy = level.invCellSizeSquared.y;
  let wz = level.invCellSizeSquared.z;
  let start = vec3f(id) * ratio;
  let end = vec3f(id + vec3u(1u)) * ratio;
  let low = vec3i(floor(start));
  let high = min(vec3i(ceil(end)) - vec3i(1), size - vec3i(1));
  var residual = 0.0;
  for (var z = low.z; z <= high.z; z++) {
    let weightZ = max(min(f32(z + 1), end.z) - max(f32(z), start.z), 0.0);
    let lz = u32(z - tileOrigin.z);
    for (var y = low.y; y <= high.y; y++) {
      let weightY = max(min(f32(y + 1), end.y) - max(f32(y), start.y), 0.0);
      let ly = u32(y - tileOrigin.y);
      for (var x = low.x; x <= high.x; x++) {
        let weightX = max(min(f32(x + 1), end.x) - max(f32(x), start.x), 0.0);
        let weight = weightX * weightY * weightZ;
        let lx = u32(x - tileOrigin.x);
        let centerIdx = restrictTileIndex(lx, ly, lz, tileExtent);
        if (weight <= 0.0 || tileFluid[centerIdx] == 0.0) {
          continue;
        }

        var sum = 0.0;
        var diagonal = 0.0;

        if (x > 0) {
          let idx = restrictTileIndex(lx - 1u, ly, lz, tileExtent);
          sum += tilePressure[idx] * wx;
          diagonal += tileFluid[idx] * wx;
        } else if (!isNeumannSide(0u, -1, wind)) {
          diagonal += 2.0 * wx;
        }

        if (x + 1 < size.x) {
          let idx = restrictTileIndex(lx + 1u, ly, lz, tileExtent);
          sum += tilePressure[idx] * wx;
          diagonal += tileFluid[idx] * wx;
        } else if (!isNeumannSide(0u, 1, wind)) {
          diagonal += 2.0 * wx;
        }

        if (y > 0) {
          let idx = restrictTileIndex(lx, ly - 1u, lz, tileExtent);
          sum += tilePressure[idx] * wy;
          diagonal += tileFluid[idx] * wy;
        } else if (!isNeumannSide(1u, -1, wind)) {
          diagonal += 2.0 * wy;
        }

        if (y + 1 < size.y) {
          let idx = restrictTileIndex(lx, ly + 1u, lz, tileExtent);
          sum += tilePressure[idx] * wy;
          diagonal += tileFluid[idx] * wy;
        } else if (!isNeumannSide(1u, 1, wind)) {
          diagonal += 2.0 * wy;
        }

        if (z > 0) {
          let idx = restrictTileIndex(lx, ly, lz - 1u, tileExtent);
          sum += tilePressure[idx] * wz;
          diagonal += tileFluid[idx] * wz;
        } else if (!isNeumannSide(2u, -1, wind)) {
          diagonal += 2.0 * wz;
        }

        if (z + 1 < size.z) {
          let idx = restrictTileIndex(lx, ly, lz + 1u, tileExtent);
          sum += tilePressure[idx] * wz;
          diagonal += tileFluid[idx] * wz;
        } else if (!isNeumannSide(2u, 1, wind)) {
          diagonal += 2.0 * wz;
        }

        let laplacian = sum - diagonal * tilePressure[centerIdx];
        residual += weight * (textureLoad(rhs, vec3i(x, y, z)).x - laplacian);
      }
    }
  }
  let coarseVolume = ratio.x * ratio.y * ratio.z;
  textureStore(coarseRhs, id, vec4f(residual / coarseVolume, 0.0, 0.0, 0.0));
  textureStore(coarsePressure, id, vec4f(0.0));
}
