@group(0) @binding(0) var centered: texture_3d<f32>;
@group(0) @binding(1) var curl: texture_storage_3d<rgba16float, write>;

const CURL_WG_X = 8u;
const CURL_WG_Y = 4u;
const CURL_WG_Z = 4u;
const CURL_THREADS = CURL_WG_X * CURL_WG_Y * CURL_WG_Z;
const CURL_TILE_X = CURL_WG_X + 2u;
const CURL_TILE_Y = CURL_WG_Y + 2u;
const CURL_TILE_Z = CURL_WG_Z + 2u;
const CURL_TILE_COUNT = CURL_TILE_X * CURL_TILE_Y * CURL_TILE_Z;

var<workgroup> tileVelocity: array<vec3f, CURL_TILE_COUNT>;

fn curlTileIndex(tx: u32, ty: u32, tz: u32) -> u32 {
  return (tz * CURL_TILE_Y + ty) * CURL_TILE_X + tx;
}

// Shared-memory face-halo-tiled central-difference curl: cooperatively caches the interior plus
// the six 1-cell face halos (skipping unused edge/corner slots) to cut global texture loads 2.67x.
@compute @workgroup_size(CURL_WG_X, CURL_WG_Y, CURL_WG_Z)
fn main(
  @builtin(global_invocation_id) id: vec3u,
  @builtin(local_invocation_id) localId: vec3u,
  @builtin(local_invocation_index) localIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3u,
) {
  let size = vec3i(textureDimensions(curl));
  let baseX = i32(workgroupId.x * CURL_WG_X);
  let baseY = i32(workgroupId.y * CURL_WG_Y);
  let baseZ = i32(workgroupId.z * CURL_WG_Z);

  for (var flat = localIndex; flat < CURL_TILE_COUNT; flat += CURL_THREADS) {
    let tx = flat % CURL_TILE_X;
    let rem = flat / CURL_TILE_X;
    let ty = rem % CURL_TILE_Y;
    let tz = rem / CURL_TILE_Y;
    let isHaloX = tx == 0u || tx == CURL_TILE_X - 1u;
    let isHaloY = ty == 0u || ty == CURL_TILE_Y - 1u;
    let isHaloZ = tz == 0u || tz == CURL_TILE_Z - 1u;
    if (u32(isHaloX) + u32(isHaloY) + u32(isHaloZ) > 1u) {
      continue;
    }

    let sampleCell = clamp(
      vec3i(baseX + i32(tx) - 1, baseY + i32(ty) - 1, baseZ + i32(tz) - 1),
      vec3i(0),
      size - 1,
    );
    tileVelocity[flat] = textureLoad(centered, sampleCell, 0).xyz;
  }

  workgroupBarrier();

  let cell = vec3i(id);
  if (!isInside(cell, size)) {
    return;
  }

  let lx = localId.x + 1u;
  let ly = localId.y + 1u;
  let lz = localId.z + 1u;
  let left = tileVelocity[curlTileIndex(lx - 1u, ly, lz)];
  let right = tileVelocity[curlTileIndex(lx + 1u, ly, lz)];
  let down = tileVelocity[curlTileIndex(lx, ly - 1u, lz)];
  let up = tileVelocity[curlTileIndex(lx, ly + 1u, lz)];
  let back = tileVelocity[curlTileIndex(lx, ly, lz - 1u)];
  let front = tileVelocity[curlTileIndex(lx, ly, lz + 1u)];
  let vorticity = sanitizeVec3(
    0.5 * vec3f(
      (up.z - down.z) - (front.y - back.y),
      (front.x - back.x) - (right.z - left.z),
      (right.y - left.y) - (up.x - down.x),
    ),
    MAX_HALF_FLOAT,
  );
  textureStore(curl, cell, vec4f(vorticity, sanitize(length(vorticity), MAX_HALF_FLOAT)));
}
