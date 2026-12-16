@group(0) @binding(0) var velocity: texture_3d<f32>;
@group(0) @binding(1) var divergence: texture_storage_3d<r32float, write>;
@group(0) @binding(2) var solid: texture_3d<f32>;
@group(0) @binding(3) var<uniform> params: Params;

const DIVERGENCE_WG_X = 8u;
const DIVERGENCE_WG_Y = 4u;
const DIVERGENCE_WG_Z = 4u;
const DIVERGENCE_THREADS = DIVERGENCE_WG_X * DIVERGENCE_WG_Y * DIVERGENCE_WG_Z;
const DIVERGENCE_TILE_X = DIVERGENCE_WG_X + 1u;
const DIVERGENCE_TILE_Y = DIVERGENCE_WG_Y + 1u;
const DIVERGENCE_TILE_Z = DIVERGENCE_WG_Z + 1u;
const DIVERGENCE_TILE_COUNT = DIVERGENCE_TILE_X * DIVERGENCE_TILE_Y * DIVERGENCE_TILE_Z;

var<workgroup> tileVelocity: array<vec3f, DIVERGENCE_TILE_COUNT>;

fn divergenceTileIndex(tx: u32, ty: u32, tz: u32) -> u32 {
  return (tz * DIVERGENCE_TILE_Y + ty) * DIVERGENCE_TILE_X + tx;
}

// Shared-memory positive-halo-tiled MAC divergence: cooperatively caches the interior plus
// +X/+Y/+Z 1-cell face halos (skipping unused edge/corner slots) to cut global velocity loads
// 2.46x (512 -> 208 per 128-thread workgroup), and skips solid fetches when hasObstacles == 0.
@compute @workgroup_size(DIVERGENCE_WG_X, DIVERGENCE_WG_Y, DIVERGENCE_WG_Z)
fn main(
  @builtin(global_invocation_id) id: vec3u,
  @builtin(local_invocation_id) localId: vec3u,
  @builtin(local_invocation_index) localIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3u,
) {
  let size = textureDimensions(divergence);
  let maxVelocityCell = vec3i(textureDimensions(velocity)) - 1;
  let baseX = i32(workgroupId.x * DIVERGENCE_WG_X);
  let baseY = i32(workgroupId.y * DIVERGENCE_WG_Y);
  let baseZ = i32(workgroupId.z * DIVERGENCE_WG_Z);

  for (var flat = localIndex; flat < DIVERGENCE_TILE_COUNT; flat += DIVERGENCE_THREADS) {
    let tx = flat % DIVERGENCE_TILE_X;
    let rem = flat / DIVERGENCE_TILE_X;
    let ty = rem % DIVERGENCE_TILE_Y;
    let tz = rem / DIVERGENCE_TILE_Y;
    if (u32(tx == DIVERGENCE_WG_X) + u32(ty == DIVERGENCE_WG_Y) + u32(tz == DIVERGENCE_WG_Z) > 1u) {
      continue;
    }

    let sampleCell = min(
      vec3i(baseX + i32(tx), baseY + i32(ty), baseZ + i32(tz)),
      maxVelocityCell,
    );
    tileVelocity[flat] = textureLoad(velocity, sampleCell, 0).xyz;
  }

  workgroupBarrier();

  if (any(id >= size)) {
    return;
  }

  let cell = vec3i(id);
  if (params.hasObstacles != 0u && isSolidCell(solid, cell, vec3i(size))) {
    textureStore(divergence, cell, vec4f(0.0));
    return;
  }

  let low = tileVelocity[divergenceTileIndex(localId.x, localId.y, localId.z)];
  let high = vec3f(
    tileVelocity[divergenceTileIndex(localId.x + 1u, localId.y, localId.z)].x,
    tileVelocity[divergenceTileIndex(localId.x, localId.y + 1u, localId.z)].y,
    tileVelocity[divergenceTileIndex(localId.x, localId.y, localId.z + 1u)].z,
  );
  let delta = high - low;
  textureStore(divergence, cell, vec4f(sanitize(delta.x + delta.y + delta.z, MAX_PRESSURE), 0.0, 0.0, 0.0));
}
