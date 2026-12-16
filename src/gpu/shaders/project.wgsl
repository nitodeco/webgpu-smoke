@group(0) @binding(0) var velocity: texture_3d<f32>;
@group(0) @binding(1) var pressure: texture_storage_3d<r32float, read>;
@group(0) @binding(2) var output: texture_storage_3d<rgba16float, write>;
@group(0) @binding(3) var solid: texture_3d<f32>;
@group(0) @binding(4) var<uniform> params: Params;

const PROJECT_WG_X = 8u;
const PROJECT_WG_Y = 4u;
const PROJECT_WG_Z = 4u;
const PROJECT_THREADS = PROJECT_WG_X * PROJECT_WG_Y * PROJECT_WG_Z;
const PROJECT_TILE_X = PROJECT_WG_X + 1u;
const PROJECT_TILE_Y = PROJECT_WG_Y + 1u;
const PROJECT_TILE_Z = PROJECT_WG_Z + 1u;
const PROJECT_TILE_COUNT = PROJECT_TILE_X * PROJECT_TILE_Y * PROJECT_TILE_Z;

var<workgroup> tilePressure: array<f32, PROJECT_TILE_COUNT>;
var<workgroup> tileSolid: array<vec4f, PROJECT_TILE_COUNT>;

fn projectTileIndex(tx: u32, ty: u32, tz: u32) -> u32 {
  return (tz * PROJECT_TILE_Y + ty) * PROJECT_TILE_X + tx;
}

fn loadPressure(cell: vec3i, size: vec3i, wind: vec3f) -> f32 {
  return boundarySign(cell, size, wind) * textureLoad(pressure, clamp(cell, vec3i(0), size - 1)).x;
}

fn resolveSolidFace(samplePos: vec4f, sampleNeg: vec4f, component: u32) -> SolidFace {
  let isSolidPos = samplePos.w > SOLID_MASK_THRESHOLD;
  let isSolidNeg = sampleNeg.w > SOLID_MASK_THRESHOLD;
  if (isSolidPos && isSolidNeg) {
    return SolidFace(true, 0.5 * (samplePos[component] + sampleNeg[component]));
  }
  if (isSolidPos) {
    return SolidFace(true, samplePos[component]);
  }
  if (isSolidNeg) {
    return SolidFace(true, sampleNeg[component]);
  }
  return SolidFace(false, 0.0);
}

// Shared-memory negative-halo-tiled MAC velocity projection: cooperatively caches the interior
// plus -X/-Y/-Z 1-cell face halos (skipping unused edge/corner slots) to cut global pressure and
// obstacle-guarded solid loads 2.46x (512 -> 208 per 128-thread workgroup).
@compute @workgroup_size(PROJECT_WG_X, PROJECT_WG_Y, PROJECT_WG_Z)
fn main(
  @builtin(global_invocation_id) id: vec3u,
  @builtin(local_invocation_id) localId: vec3u,
  @builtin(local_invocation_index) localIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3u,
) {
  let size = textureDimensions(pressure);
  let sizeInt = vec3i(size);
  let hasObstacles = params.hasObstacles != 0u;
  let wind = params.windVelocity;
  let baseX = i32(workgroupId.x * PROJECT_WG_X) - 1;
  let baseY = i32(workgroupId.y * PROJECT_WG_Y) - 1;
  let baseZ = i32(workgroupId.z * PROJECT_WG_Z) - 1;

  for (var flat = localIndex; flat < PROJECT_TILE_COUNT; flat += PROJECT_THREADS) {
    let tx = flat % PROJECT_TILE_X;
    let rem = flat / PROJECT_TILE_X;
    let ty = rem % PROJECT_TILE_Y;
    let tz = rem / PROJECT_TILE_Y;
    if (u32(tx == 0u) + u32(ty == 0u) + u32(tz == 0u) > 1u) {
      continue;
    }

    let sampleCell = vec3i(baseX + i32(tx), baseY + i32(ty), baseZ + i32(tz));
    tilePressure[flat] = loadPressure(sampleCell, sizeInt, wind);
    if (hasObstacles) {
      tileSolid[flat] = loadSolidSample(solid, sampleCell, sizeInt);
    }
  }

  workgroupBarrier();

  if (any(id >= textureDimensions(output))) {
    return;
  }

  let texel = vec3i(id);
  let current = textureLoad(velocity, texel, 0);
  let lx = localId.x + 1u;
  let ly = localId.y + 1u;
  let lz = localId.z + 1u;
  let centerIdx = projectTileIndex(lx, ly, lz);
  var solidPos = vec4f(0.0);
  if (hasObstacles) {
    solidPos = tileSolid[centerIdx];
  }
  let pressurePos = tilePressure[centerIdx];
  var result = vec4f(0.0);
  for (var component = 0u; component < 3u; component++) {
    if (!isFace(id, component, size) || isWallFace(id, component)) {
      continue;
    }

    let negIdx = projectTileIndex(
      lx - u32(component == 0u),
      ly - u32(component == 1u),
      lz - u32(component == 2u),
    );

    if (hasObstacles) {
      let solidFace = resolveSolidFace(solidPos, tileSolid[negIdx], component);
      if (solidFace.isSolid) {
        result[component] = sanitize(solidFace.velocity, MAX_VELOCITY);
        continue;
      }
    }

    if (isInflowFace(id, component, size, wind)) {
      result[component] = sanitize(wind[component], MAX_VELOCITY);
    } else {
      let gradient = pressurePos - tilePressure[negIdx];
      result[component] = sanitize(current[component] - gradient, MAX_VELOCITY);
    }
  }
  textureStore(output, texel, result);
}
