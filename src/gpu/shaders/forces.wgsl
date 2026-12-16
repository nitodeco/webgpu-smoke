@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var curl: texture_3d<f32>;
@group(0) @binding(2) var scalars: texture_3d<f32>;
@group(0) @binding(3) var forces: texture_storage_3d<rgba16float, write>;

const MIN_CONFINEMENT_FADE_IN_CELLS = 2.0;
const CONFINEMENT_FADE_FRACTION = 0.06;
const CONFINEMENT_RADIAL_START = 0.74;
const CONFINEMENT_RADIAL_END = 1.0;
const CONFINEMENT_SMOKE_SCALE = 8.0;
const CONFINEMENT_CURL_RATIO = 0.25;
const MAX_CONFINEMENT_RATE = 4.0;
const FORCES_WG_X = 8u;
const FORCES_WG_Y = 4u;
const FORCES_WG_Z = 4u;
const FORCES_THREADS = FORCES_WG_X * FORCES_WG_Y * FORCES_WG_Z;
const FORCES_TILE_X = FORCES_WG_X + 2u;
const FORCES_TILE_Y = FORCES_WG_Y + 2u;
const FORCES_TILE_Z = FORCES_WG_Z + 2u;
const FORCES_TILE_COUNT = FORCES_TILE_X * FORCES_TILE_Y * FORCES_TILE_Z;
const FORCES_HALO_X_COUNT = 2u * FORCES_WG_Y * FORCES_WG_Z;
const FORCES_HALO_Y_COUNT = 2u * FORCES_WG_X * FORCES_WG_Z;
const FORCES_HALO_Z_COUNT = 2u * FORCES_WG_X * FORCES_WG_Y;
const FORCES_HALO_COUNT = FORCES_HALO_X_COUNT + FORCES_HALO_Y_COUNT + FORCES_HALO_Z_COUNT;

var<workgroup> tileCurlMag: array<f32, FORCES_TILE_COUNT>;
var<workgroup> workgroupHasSmoke: atomic<u32>;

fn forcesTileIndex(tx: u32, ty: u32, tz: u32) -> u32 {
  return (tz * FORCES_TILE_Y + ty) * FORCES_TILE_X + tx;
}

// Workgroup-culled, shared-memory face-halo-tiled vorticity confinement and buoyancy:
// skips all curl loads for empty workgroups via workgroupHasSmoke, and for active workgroups
// caches curl.w in a 10x6x6 f32 tile while keeping each thread's interior curl in a register
// (cutting active curl loads 3.11x: 896 -> 288 per 128-thread workgroup).
@compute @workgroup_size(FORCES_WG_X, FORCES_WG_Y, FORCES_WG_Z)
fn main(
  @builtin(global_invocation_id) id: vec3u,
  @builtin(local_invocation_id) localId: vec3u,
  @builtin(local_invocation_index) localIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3u,
) {
  if (localIndex == 0u) {
    atomicStore(&workgroupHasSmoke, 0u);
  }
  workgroupBarrier();

  let size = vec3i(textureDimensions(forces));
  let cell = vec3i(id);
  let inside = isInside(cell, size);
  var smoke = vec4f(0.0);
  var isActive = false;
  if (inside) {
    smoke = textureLoad(scalars, cell, 0);
    isActive = smoke.x > 0.0 || smoke.y > 0.0;
    if (isActive) {
      atomicStore(&workgroupHasSmoke, 1u);
    } else {
      textureStore(forces, cell, vec4f(0.0));
    }
  }

  workgroupBarrier();

  let lx = localId.x + 1u;
  let ly = localId.y + 1u;
  let lz = localId.z + 1u;
  var vorticitySample = vec4f(0.0);
  if (atomicLoad(&workgroupHasSmoke) != 0u) {
    let maxCell = size - 1;
    vorticitySample = textureLoad(curl, clamp(cell, vec3i(0), maxCell), 0);
    tileCurlMag[forcesTileIndex(lx, ly, lz)] = vorticitySample.w;

    let baseX = i32(workgroupId.x * FORCES_WG_X);
    let baseY = i32(workgroupId.y * FORCES_WG_Y);
    let baseZ = i32(workgroupId.z * FORCES_WG_Z);
    for (var haloIndex = localIndex; haloIndex < FORCES_HALO_COUNT; haloIndex += FORCES_THREADS) {
      var tx = 0u;
      var ty = 0u;
      var tz = 0u;
      if (haloIndex < FORCES_HALO_X_COUNT) {
        let face = haloIndex / (FORCES_WG_Y * FORCES_WG_Z);
        let rem = haloIndex % (FORCES_WG_Y * FORCES_WG_Z);
        tx = select(0u, FORCES_TILE_X - 1u, face == 1u);
        ty = 1u + rem % FORCES_WG_Y;
        tz = 1u + rem / FORCES_WG_Y;
      } else if (haloIndex < FORCES_HALO_X_COUNT + FORCES_HALO_Y_COUNT) {
        let sub = haloIndex - FORCES_HALO_X_COUNT;
        let face = sub / (FORCES_WG_X * FORCES_WG_Z);
        let rem = sub % (FORCES_WG_X * FORCES_WG_Z);
        tx = 1u + rem % FORCES_WG_X;
        ty = select(0u, FORCES_TILE_Y - 1u, face == 1u);
        tz = 1u + rem / FORCES_WG_X;
      } else {
        let sub = haloIndex - FORCES_HALO_X_COUNT - FORCES_HALO_Y_COUNT;
        let face = sub / (FORCES_WG_X * FORCES_WG_Y);
        let rem = sub % (FORCES_WG_X * FORCES_WG_Y);
        tx = 1u + rem % FORCES_WG_X;
        ty = 1u + rem / FORCES_WG_X;
        tz = select(0u, FORCES_TILE_Z - 1u, face == 1u);
      }

      let sampleCell = clamp(
        vec3i(baseX + i32(tx) - 1, baseY + i32(ty) - 1, baseZ + i32(tz) - 1),
        vec3i(0),
        maxCell,
      );
      tileCurlMag[forcesTileIndex(tx, ty, tz)] = textureLoad(curl, sampleCell, 0).w;
    }
  }

  workgroupBarrier();

  if (!isActive) {
    return;
  }

  let gradient = 0.5 * vec3f(
    tileCurlMag[forcesTileIndex(lx + 1u, ly, lz)] - tileCurlMag[forcesTileIndex(lx - 1u, ly, lz)],
    tileCurlMag[forcesTileIndex(lx, ly + 1u, lz)] - tileCurlMag[forcesTileIndex(lx, ly - 1u, lz)],
    tileCurlMag[forcesTileIndex(lx, ly, lz + 1u)] - tileCurlMag[forcesTileIndex(lx, ly, lz - 1u)],
  );
  let normal = gradient / (length(gradient) + 1.0e-5);
  let minDimension = f32(min(size.x, min(size.y, size.z)));
  let fadeWidth = max(MIN_CONFINEMENT_FADE_IN_CELLS, minDimension * CONFINEMENT_FADE_FRACTION);
  let uv = (vec3f(cell) + 0.5) / vec3f(size);
  let radial = length((uv.xz - 0.5) * 2.0);
  let radialFade = 1.0 - smoothstep(CONFINEMENT_RADIAL_START, CONFINEMENT_RADIAL_END, radial);
  let verticalDistance = f32(min(cell.y, size.y - 1 - cell.y));
  let verticalFade = saturate(verticalDistance / fadeWidth);
  let boundaryFade = radialFade * verticalFade;
  let smokeFade = saturate((smoke.x + smoke.y) * CONFINEMENT_SMOKE_SCALE);
  let speedScale = characteristicSpeed(params, params.cellsPerUnit);
  let curlReference = max(CONFINEMENT_CURL_RATIO * speedScale, 1.0);
  let curlRatio = vorticitySample.w / curlReference;
  // Attenuate confinement on grid-scale spikes and softly cap total acceleration.
  let curlFade = 1.0 / (1.0 + curlRatio * curlRatio);
  let rawConfinement = params.vorticity * boundaryFade * smokeFade * curlFade * cross(normal, vorticitySample.xyz);
  let rawMagnitude = length(rawConfinement);
  let maxAcceleration = MAX_CONFINEMENT_RATE * speedScale;
  let confinement = rawConfinement * (maxAcceleration / (maxAcceleration + rawMagnitude));
  let lift = params.buoyancy * (smoke.y - params.densityWeight * smoke.x);
  textureStore(forces, cell, vec4f(sanitizeVec3(confinement + vec3f(0.0, lift, 0.0), MAX_HALF_FLOAT), 0.0));
}
