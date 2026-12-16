override PARITY: u32 = 0u;

@group(0) @binding(0) var<uniform> level: Level;
@group(0) @binding(1) var pressure: texture_storage_3d<r32float, read_write>;
@group(0) @binding(2) var rhs: texture_storage_3d<r32float, read>;
@group(0) @binding(3) var solid: texture_3d<f32>;
@group(0) @binding(4) var<uniform> params: Params;

const SMOOTH_WG_X = 8u;
const SMOOTH_WG_Y = 4u;
const SMOOTH_WG_Z = 4u;
const SMOOTH_THREADS = SMOOTH_WG_X * SMOOTH_WG_Y * SMOOTH_WG_Z;
const TILE_X = SMOOTH_WG_X + 2u;
const TILE_Y = SMOOTH_WG_Y + 2u;
const TILE_Z = SMOOTH_WG_Z + 2u;
const TILE_COUNT = TILE_X * TILE_Y * TILE_Z;

var<workgroup> tilePressure: array<f32, TILE_COUNT>;
var<workgroup> tileFluid: array<f32, TILE_COUNT>;

fn tileIndex(tx: u32, ty: u32, tz: u32) -> u32 {
  return (tz * TILE_Y + ty) * TILE_X + tx;
}

// Red-black Gauss-Seidel with shared-memory opposite-parity halo tile: each dispatch updates one
// colour in place while cooperatively caching all 6-connected opposite-parity neighbours.
@compute @workgroup_size(SMOOTH_WG_X, SMOOTH_WG_Y, SMOOTH_WG_Z)
fn main(
  @builtin(global_invocation_id) id: vec3u,
  @builtin(local_invocation_id) localId: vec3u,
  @builtin(local_invocation_index) localIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3u,
) {
  let size = vec3i(textureDimensions(pressure));
  let hasObstacles = params.hasObstacles != 0u;
  let baseHalfX = i32(workgroupId.x * SMOOTH_WG_X);
  let baseY = i32(workgroupId.y * SMOOTH_WG_Y);
  let baseZ = i32(workgroupId.z * SMOOTH_WG_Z);
  let oppParity = i32(1u - PARITY);

  for (var flat = localIndex; flat < TILE_COUNT; flat += SMOOTH_THREADS) {
    let tx = flat % TILE_X;
    let rem = flat / TILE_X;
    let ty = rem % TILE_Y;
    let tz = rem / TILE_Y;
    let isHaloX = tx == 0u || tx == TILE_X - 1u;
    let isHaloY = ty == 0u || ty == TILE_Y - 1u;
    let isHaloZ = tz == 0u || tz == TILE_Z - 1u;
    if (u32(isHaloX) + u32(isHaloY) + u32(isHaloZ) > 1u) {
      continue;
    }

    let ny = baseY + i32(ty) - 1;
    let nz = baseZ + i32(tz) - 1;
    let nHalfX = baseHalfX + i32(tx) - 1;
    let nx = nHalfX * 2 + ((ny + nz + oppParity) & 1);
    let neighbor = vec3i(nx, ny, nz);

    if (isInside(neighbor, size) && (!hasObstacles || !isSolidCell(solid, neighbor, size))) {
      tilePressure[flat] = textureLoad(pressure, neighbor).x;
      tileFluid[flat] = 1.0;
    } else {
      tilePressure[flat] = 0.0;
      tileFluid[flat] = 0.0;
    }
  }

  workgroupBarrier();

  let parityOffset = (id.y + id.z + PARITY) & 1u;
  let cell = vec3i(i32(id.x * 2u + parityOffset), i32(id.y), i32(id.z));
  if (!isInside(cell, size)) {
    return;
  }

  if (hasObstacles && isSolidCell(solid, cell, size)) {
    textureStore(pressure, cell, vec4f(0.0));
    return;
  }

  let lx = localId.x + 1u;
  let ly = localId.y + 1u;
  let lz = localId.z + 1u;
  let wind = params.windVelocity;
  let wx = level.invCellSizeSquared.x;
  let wy = level.invCellSizeSquared.y;
  let wz = level.invCellSizeSquared.z;
  var sum = 0.0;
  var diagonal = 0.0;

  if (cell.x > 0) {
    let idx = tileIndex(lx - 1u + parityOffset, ly, lz);
    sum += tilePressure[idx] * wx;
    diagonal += tileFluid[idx] * wx;
  } else if (!isNeumannSide(0u, -1, wind)) {
    diagonal += 2.0 * wx;
  }

  if (cell.x + 1 < size.x) {
    let idx = tileIndex(lx + parityOffset, ly, lz);
    sum += tilePressure[idx] * wx;
    diagonal += tileFluid[idx] * wx;
  } else if (!isNeumannSide(0u, 1, wind)) {
    diagonal += 2.0 * wx;
  }

  if (cell.y > 0) {
    let idx = tileIndex(lx, ly - 1u, lz);
    sum += tilePressure[idx] * wy;
    diagonal += tileFluid[idx] * wy;
  } else if (!isNeumannSide(1u, -1, wind)) {
    diagonal += 2.0 * wy;
  }

  if (cell.y + 1 < size.y) {
    let idx = tileIndex(lx, ly + 1u, lz);
    sum += tilePressure[idx] * wy;
    diagonal += tileFluid[idx] * wy;
  } else if (!isNeumannSide(1u, 1, wind)) {
    diagonal += 2.0 * wy;
  }

  if (cell.z > 0) {
    let idx = tileIndex(lx, ly, lz - 1u);
    sum += tilePressure[idx] * wz;
    diagonal += tileFluid[idx] * wz;
  } else if (!isNeumannSide(2u, -1, wind)) {
    diagonal += 2.0 * wz;
  }

  if (cell.z + 1 < size.z) {
    let idx = tileIndex(lx, ly, lz + 1u);
    sum += tilePressure[idx] * wz;
    diagonal += tileFluid[idx] * wz;
  } else if (!isNeumannSide(2u, 1, wind)) {
    diagonal += 2.0 * wz;
  }

  if (diagonal <= 0.0) {
    textureStore(pressure, cell, vec4f(0.0));
    return;
  }

  let value = (sum - textureLoad(rhs, cell).x) / diagonal;
  textureStore(pressure, cell, vec4f(sanitize(value, MAX_PRESSURE), 0.0, 0.0, 0.0));
}
