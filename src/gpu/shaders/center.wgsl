@group(0) @binding(0) var velocity: texture_3d<f32>;
@group(0) @binding(1) var centered: texture_storage_3d<rgba16float, write>;

const CENTER_WG_X = 8u;
const CENTER_WG_Y = 4u;
const CENTER_WG_Z = 4u;
const CENTER_THREADS = CENTER_WG_X * CENTER_WG_Y * CENTER_WG_Z;
const CENTER_TILE_X = CENTER_WG_X + 1u;
const CENTER_TILE_Y = CENTER_WG_Y + 1u;
const CENTER_TILE_Z = CENTER_WG_Z + 1u;
const CENTER_TILE_COUNT = CENTER_TILE_X * CENTER_TILE_Y * CENTER_TILE_Z;

var<workgroup> tileVelocity: array<vec3f, CENTER_TILE_COUNT>;

fn centerTileIndex(tx: u32, ty: u32, tz: u32) -> u32 {
  return (tz * CENTER_TILE_Y + ty) * CENTER_TILE_X + tx;
}

// Shared-memory positive-halo-tiled cell-centered velocity averaging: cooperatively caches the
// interior plus the +X/+Y/+Z 1-cell face halos (skipping unused edge/corner slots) to cut global
// velocity loads 2.46x (512 -> 208 per 128-thread workgroup).
@compute @workgroup_size(CENTER_WG_X, CENTER_WG_Y, CENTER_WG_Z)
fn main(
  @builtin(global_invocation_id) id: vec3u,
  @builtin(local_invocation_id) localId: vec3u,
  @builtin(local_invocation_index) localIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3u,
) {
  let size = textureDimensions(centered);
  let maxVelocityCell = vec3i(textureDimensions(velocity)) - 1;
  let baseX = i32(workgroupId.x * CENTER_WG_X);
  let baseY = i32(workgroupId.y * CENTER_WG_Y);
  let baseZ = i32(workgroupId.z * CENTER_WG_Z);

  for (var flat = localIndex; flat < CENTER_TILE_COUNT; flat += CENTER_THREADS) {
    let tx = flat % CENTER_TILE_X;
    let rem = flat / CENTER_TILE_X;
    let ty = rem % CENTER_TILE_Y;
    let tz = rem / CENTER_TILE_Y;
    if (u32(tx == CENTER_WG_X) + u32(ty == CENTER_WG_Y) + u32(tz == CENTER_WG_Z) > 1u) {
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

  let low = tileVelocity[centerTileIndex(localId.x, localId.y, localId.z)];
  let high = vec3f(
    tileVelocity[centerTileIndex(localId.x + 1u, localId.y, localId.z)].x,
    tileVelocity[centerTileIndex(localId.x, localId.y + 1u, localId.z)].y,
    tileVelocity[centerTileIndex(localId.x, localId.y, localId.z + 1u)].z,
  );
  textureStore(centered, vec3i(id), vec4f(0.5 * (low + high), 0.0));
}
