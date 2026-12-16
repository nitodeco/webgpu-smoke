@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var scalars: texture_3d<f32>;
@group(0) @binding(2) var linearSampler: sampler;
@group(0) @binding(3) var light: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var<uniform> obstacles: ObstacleData;

@group(0) @binding(5) var<storage, read_write> bounds: array<atomic<u32>, 6>;

// A sample between cell centers averages eight nonnegative values. Include a one-cell
// interpolation halo and encode the low corner backwards so both ends reset to zero.
fn includeSmoke(id: vec3u, size: vec3u) {
  let base = id * 2u;
  let pair = textureSampleLevel(scalars, linearSampler, (vec3f(base) + 1.0) / vec3f(size), 0.0).xy;
  if (pair.x < 0.00005 && pair.y < 0.02) {
    return;
  }
  let low = size - (max(base, vec3u(1u)) - 1u);
  let high = min(base + 3u, size);
  atomicMax(&bounds[0], low.x);
  atomicMax(&bounds[1], low.y);
  atomicMax(&bounds[2], low.z);
  atomicMax(&bounds[3], high.x);
  atomicMax(&bounds[4], high.y);
  atomicMax(&bounds[5], high.z);
}

const OBSTACLE_SHADOW_MIN_T = 1.0e-4;
const OBSTACLE_SHADOW_MAX_T = 100.0;
const OBSTACLE_SKY_TRANSMITTANCE = 0.25;
const LIGHT_INITIAL_STEP_IN_CELLS = 0.85;
const LIGHT_STEP_GROWTH = 1.18;
const LIGHT_MAX_STEP_IN_CELLS = 8.0;
const MAX_LIGHT_STEPS = 64u;
const FIRE_MIN_TEMP = 0.22;
const FIRE_FULL_TEMP = 0.75;
const FIRE_MAX_TEMP = 2.5;
const FIRE_CENTER_WEIGHT = 0.28;
const FIRE_INNER_WEIGHT = 0.08;
const FIRE_OUTER_WEIGHT = 0.04;
const FIRE_OUTER_STEP_SCALE = 3.0;
const LIGHT_WG_X = 8u;
const LIGHT_WG_Y = 4u;
const LIGHT_WG_Z = 4u;
const LIGHT_THREADS = LIGHT_WG_X * LIGHT_WG_Y * LIGHT_WG_Z;
const LIGHT_TILE_X = LIGHT_WG_X + 2u;
const LIGHT_TILE_Y = LIGHT_WG_Y + 2u;
const LIGHT_TILE_Z = LIGHT_WG_Z + 2u;
const LIGHT_TILE_COUNT = LIGHT_TILE_X * LIGHT_TILE_Y * LIGHT_TILE_Z;

var<workgroup> tileScalars: array<vec2f, LIGHT_TILE_COUNT>;

fn lightTileIndex(tx: u32, ty: u32, tz: u32) -> u32 {
  return (tz * LIGHT_TILE_Y + ty) * LIGHT_TILE_X + tx;
}

fn fireRadiance(temperature: f32) -> f32 {
  let heat = clamp(temperature, 0.0, FIRE_MAX_TEMP);
  let gate = smoothstep(FIRE_MIN_TEMP, FIRE_FULL_TEMP, heat);
  return gate * heat * heat;
}

// Progressive-step optical depth in UV space from a point to the domain boundary along a direction.
fn opticalDepth(startUv: vec3f, direction: vec3f, invSize: vec3f, extinctionPerCell: f32) -> f32 {
  let uvDir = direction * invSize;
  var uv = startUv;
  var stepCells = LIGHT_INITIAL_STEP_IN_CELLS;
  var depth = 0.0;
  for (var stepIndex = 0u; stepIndex < MAX_LIGHT_STEPS; stepIndex++) {
    let stepUv = uvDir * stepCells;
    let sampleUv = uv + stepUv * 0.5;
    if (any(sampleUv < vec3f(0.0)) || any(sampleUv > vec3f(1.0)) || depth > MAX_OPTICAL_DEPTH) {
      break;
    }
    let density = opticalDensity(textureSampleLevel(scalars, linearSampler, sampleUv, 0.0)) * boundaryFade(sampleUv);
    depth += density * (stepCells * extinctionPerCell);
    uv += stepUv;
    stepCells = min(stepCells * LIGHT_STEP_GROWTH, LIGHT_MAX_STEP_IN_CELLS);
  }
  return depth;
}

// Specialized vertical optical depth for SKY_DIRECTION = (0, 1, 0): hoists constant xz radial fade
// and dome height out of the march loop and exits early once above the dome.
fn skyOpticalDepth(startUv: vec3f, invSizeY: f32, extinctionPerCell: f32) -> f32 {
  let radial = length((startUv.xz - 0.5) * 2.0);
  let radialFade = 1.0 - smoothstep(RADIAL_FADE_START, RADIAL_FADE_END, radial);
  if (radialFade <= 0.0) {
    return 0.0;
  }
  let domeTop = 1.0 - DOME_DROP_FRACTION * min(radial * radial, 1.0);
  let scaledExtinction = extinctionPerCell * radialFade;
  var y = startUv.y;
  var stepCells = LIGHT_INITIAL_STEP_IN_CELLS;
  var depth = 0.0;
  for (var stepIndex = 0u; stepIndex < MAX_LIGHT_STEPS; stepIndex++) {
    let stepY = stepCells * invSizeY;
    let sampleY = y + 0.5 * stepY;
    if (sampleY >= domeTop || depth > MAX_OPTICAL_DEPTH) {
      break;
    }
    let topFade = smoothstep(0.0, TOP_FADE_FRACTION, domeTop - sampleY);
    let density =
      opticalDensity(textureSampleLevel(scalars, linearSampler, vec3f(startUv.x, sampleY, startUv.z), 0.0))
      * topFade;
    depth += density * (stepCells * scaledExtinction);
    y += stepY;
    stepCells = min(stepCells * LIGHT_STEP_GROWTH, LIGHT_MAX_STEP_IN_CELLS);
  }
  return depth;
}

// Half-resolution light volume:
//   x: key-light transmittance
//   y: sky transmittance
//   z: 1-texel dilated conservative occupancy bound (density & temperature) for empty-space skipping
//   w: pre-filtered local firelight radiant energy for internal volumetric illumination
@compute @workgroup_size(LIGHT_WG_X, LIGHT_WG_Y, LIGHT_WG_Z)
fn main(
  @builtin(global_invocation_id) id: vec3u,
  @builtin(local_invocation_id) localId: vec3u,
  @builtin(local_invocation_index) localIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3u,
) {
  let lightDims = textureDimensions(light);
  let lightSize = vec3f(lightDims);
  let invLightSize = 1.0 / lightSize;
  let baseX = i32(workgroupId.x * LIGHT_WG_X);
  let baseY = i32(workgroupId.y * LIGHT_WG_Y);
  let baseZ = i32(workgroupId.z * LIGHT_WG_Z);

  // Cooperatively cache interior + 6 face halos (skipping unused edge/corner slots) to cut global
  // scalars fetches for the 7-tap occupancy and inner-firelight stencil by 3.1x.
  for (var flat = localIndex; flat < LIGHT_TILE_COUNT; flat += LIGHT_THREADS) {
    let tx = flat % LIGHT_TILE_X;
    let rem = flat / LIGHT_TILE_X;
    let ty = rem % LIGHT_TILE_Y;
    let tz = rem / LIGHT_TILE_Y;
    let isHaloX = tx == 0u || tx == LIGHT_TILE_X - 1u;
    let isHaloY = ty == 0u || ty == LIGHT_TILE_Y - 1u;
    let isHaloZ = tz == 0u || tz == LIGHT_TILE_Z - 1u;
    if (u32(isHaloX) + u32(isHaloY) + u32(isHaloZ) > 1u) {
      continue;
    }

    let sampleCoord = vec3f(
      f32(baseX + i32(tx) - 1) + 0.5,
      f32(baseY + i32(ty) - 1) + 0.5,
      f32(baseZ + i32(tz) - 1) + 0.5,
    );
    tileScalars[flat] = textureSampleLevel(scalars, linearSampler, sampleCoord * invLightSize, 0.0).xy;
  }

  workgroupBarrier();

  if (any(id >= lightDims)) {
    return;
  }

  let uv = (vec3f(id) + 0.5) * invLightSize;
  let size = vec3f(textureDimensions(scalars));
  includeSmoke(id, vec3u(size));
  let invSize = 1.0 / size;
  let cellsPerUnit = size.y / (2.0 * view.boxExtent.y);
  let extinctionPerCell = view.extinction / cellsPerUnit;
  let boxCenter = vec3f(0.0, view.boxCenterY, 0.0);
  let worldPosition = boxCenter + (uv * 2.0 - 1.0) * view.boxExtent;

  let lx = localId.x + 1u;
  let ly = localId.y + 1u;
  let lz = localId.z + 1u;
  let c0 = tileScalars[lightTileIndex(lx, ly, lz)];
  let px = tileScalars[lightTileIndex(lx + 1u, ly, lz)];
  let nx = tileScalars[lightTileIndex(lx - 1u, ly, lz)];
  let py = tileScalars[lightTileIndex(lx, ly + 1u, lz)];
  let ny = tileScalars[lightTileIndex(lx, ly - 1u, lz)];
  let pz = tileScalars[lightTileIndex(lx, ly, lz + 1u)];
  let nz = tileScalars[lightTileIndex(lx, ly, lz - 1u)];

  let maxDensity = max(
    c0.x,
    max(max(px.x, nx.x), max(max(py.x, ny.x), max(pz.x, nz.x))),
  );
  let maxTemp = max(
    c0.y,
    max(max(px.y, nx.y), max(max(py.y, ny.y), max(pz.y, nz.y))),
  );
  let occupancy = max(maxDensity, maxTemp);

  // The floor and rays entering from outside the volume still need shadows in clear air.
  let isSurface = id.y == 0u || id.x == 0u || id.z == 0u || id.x + 1u == lightDims.x || id.z + 1u == lightDims.z;
  if (obstacles.count == 0u && !isSurface && occupancy < 0.00001) {
    textureStore(light, id, vec4f(1.0, 1.0, occupancy, 0.0));
    return;
  }

  let isLightBlocked = isOccludedByObstacles(worldPosition, view.lightDirection, OBSTACLE_SHADOW_MIN_T, OBSTACLE_SHADOW_MAX_T);
  var toLight = 0.0;
  if (!isLightBlocked) {
    toLight = exp(-opticalDepth(uv, view.lightDirection, invSize, extinctionPerCell));
  }

  let isSkyBlocked = isOccludedByObstacles(worldPosition, SKY_DIRECTION, OBSTACLE_SHADOW_MIN_T, OBSTACLE_SHADOW_MAX_T);
  let toSky = exp(-skyOpticalDepth(uv, invSize.y, extinctionPerCell)) * select(1.0, OBSTACLE_SKY_TRANSMITTANCE, isSkyBlocked);

  var fireLight = 0.0;
  if (view.glow > 0.0) {
    let centerFade = boundaryFade(uv);
    let fireInnerSum =
      fireRadiance(px.y) + fireRadiance(nx.y)
      + fireRadiance(py.y) + fireRadiance(ny.y)
      + fireRadiance(pz.y) + fireRadiance(nz.y);
    let wideStep = invSize * (2.0 * FIRE_OUTER_STEP_SCALE);
    let fireOuterSum =
      fireRadiance(textureSampleLevel(scalars, linearSampler, uv + vec3f(wideStep.x, 0.0, 0.0), 0.0).y)
      + fireRadiance(textureSampleLevel(scalars, linearSampler, uv - vec3f(wideStep.x, 0.0, 0.0), 0.0).y)
      + fireRadiance(textureSampleLevel(scalars, linearSampler, uv + vec3f(0.0, wideStep.y, 0.0), 0.0).y)
      + fireRadiance(textureSampleLevel(scalars, linearSampler, uv - vec3f(0.0, wideStep.y, 0.0), 0.0).y)
      + fireRadiance(textureSampleLevel(scalars, linearSampler, uv + vec3f(0.0, 0.0, wideStep.z), 0.0).y)
      + fireRadiance(textureSampleLevel(scalars, linearSampler, uv - vec3f(0.0, 0.0, wideStep.z), 0.0).y);
    fireLight = (
      fireRadiance(c0.y) * FIRE_CENTER_WEIGHT
        + fireInnerSum * FIRE_INNER_WEIGHT
        + fireOuterSum * FIRE_OUTER_WEIGHT
    ) * centerFade;
  }

  textureStore(light, id, vec4f(toLight, toSky, occupancy, fireLight));
}
