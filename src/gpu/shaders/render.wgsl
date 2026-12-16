@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var scalars: texture_3d<f32>;
@group(0) @binding(2) var light: texture_3d<f32>;
@group(0) @binding(3) var linearSampler: sampler;
@group(0) @binding(4) var<uniform> obstacles: ObstacleData;
@group(0) @binding(5) var floorAlbedo: texture_2d<f32>;
@group(0) @binding(6) var floorNormal: texture_2d<f32>;
@group(0) @binding(7) var floorRoughness: texture_2d<f32>;
@group(0) @binding(8) var floorSampler: sampler;
@group(0) @binding(9) var obstacleAlbedos: texture_2d_array<f32>;
@group(0) @binding(10) var obstacleNormals: texture_2d_array<f32>;
@group(0) @binding(11) var obstacleRoughnesses: texture_2d_array<f32>;

const ALBEDO = 0.92;
const AMBIENT_LIGHT = vec3f(0.035, 0.037, 0.042);
const SHADOW_STRENGTH = 0.85;
const PHASE_ASYMMETRY = 0.35;
const LIGHT_COLOR = vec3f(1.0, 0.94, 0.85);
const SKY_COLOR = vec3f(0.32, 0.4, 0.55);
const SKY_TOP = vec3f(0.1, 0.12, 0.16);
const SKY_BOTTOM = vec3f(0.02, 0.022, 0.028);
const FLOOR_FADE_PER_EXTENT = 0.14;
const SELECTION_COLOR = vec3f(0.95, 0.74, 0.42);
const OBSTACLE_RAY_MIN_T = 1.0e-4;
const OBSTACLE_SHADOW_BIAS = 1.0e-3;
const OBSTACLE_MAX_T = 1.0e6;
const OBSTACLE_MIN_ROUGHNESS = 0.25;
const OBSTACLE_F0 = 0.04;
const OBSTACLE_GRAZING_DENOM = 0.05;
const OBSTACLE_MATERIAL_COUNT = 4u;
// Treat 1 world unit as 4 m and each concrete tile as 2 m x 2 m.
const FLOOR_TILES_PER_UNIT = 2.0;
const FLOOR_DETAIL_SCALE = 0.61803399;
const FLOOR_DETAIL_COS = 0.60181502;
const FLOOR_DETAIL_SIN = 0.79863551;
const FLOOR_DETAIL_OFFSET = vec2f(0.37, 0.71);
const FLOOR_MEAN_ALBEDO = vec3f(0.118, 0.109, 0.098);
const FLOOR_ALBEDO_TINT = vec3f(0.68, 0.71, 0.76);
const FLOOR_NORMAL_STRENGTH = 1.25;
const FLOOR_MIN_ROUGHNESS = 0.35;
const FLOOR_F0 = 0.035;
const FLOOR_MACRO_FREQUENCY = 0.2;
const FLOOR_MACRO_AMPLITUDE = 0.12;
const FLOOR_BLEND_FREQUENCY = 0.31;
const EMPTY_DENSITY = 1.0e-3;
const EMPTY_STEP_SCALE = 2.0;
const MIN_TRANSMITTANCE = 0.004;
const MAX_STEPS = 2048u;
const PI = 3.14159265;

struct Varyings {
  @builtin(position) position: vec4f,
  @location(0) ndc: vec2f,
}

@vertex
fn vertexMain(@builtin(vertex_index) index: u32) -> Varyings {
  let ndc = vec2f(f32((index << 1u) & 2u), f32(index & 2u)) * 2.0 - 1.0;
  return Varyings(vec4f(ndc, 0.0, 1.0), ndc);
}

fn intersectBox(origin: vec3f, direction: vec3f, extent: vec3f) -> vec2f {
  let inverse = 1.0 / direction;
  let near = (-extent - origin) * inverse;
  let far = (extent - origin) * inverse;
  let entry = min(near, far);
  let exit = max(near, far);
  return vec2f(max(max(entry.x, entry.y), entry.z), min(min(exit.x, exit.y), exit.z));
}

fn henyeyGreenstein(cosine: f32, asymmetry: f32) -> f32 {
  let squared = asymmetry * asymmetry;
  return (1.0 - squared) / (4.0 * PI * pow(1.0 + squared - 2.0 * asymmetry * cosine, 1.5));
}

// Approximate black-body colour ramp for the hot core.
fn incandescence(temperature: f32) -> vec3f {
  let heat = clamp(temperature, 0.0, 2.0);
  return vec3f(heat * heat, pow(heat, 3.0) * 0.35, pow(heat, 5.0) * 0.06);
}

fn interleavedGradientNoise(pixel: vec2f) -> f32 {
  return fract(52.9829189 * fract(dot(pixel, vec2f(0.06711056, 0.00583715))));
}

fn getBoxCenter() -> vec3f {
  return vec3f(0.0, view.boxCenterY, 0.0);
}

fn toTextureCoordinate(position: vec3f) -> vec3f {
  return (position - getBoxCenter() + view.boxExtent) / (2.0 * view.boxExtent);
}

fn hash21(cell: vec2f) -> f32 {
  var folded = fract(vec3f(cell.x, cell.y, cell.x) * 0.1031);
  folded += dot(folded, folded.yzx + 33.33);
  return fract((folded.x + folded.y) * folded.z);
}

fn valueNoise2d(point: vec2f) -> f32 {
  let cell = floor(point);
  let fraction = fract(point);
  let smoothFraction = fraction * fraction * (3.0 - 2.0 * fraction);
  let bottomLeft = hash21(cell);
  let bottomRight = hash21(cell + vec2f(1.0, 0.0));
  let topLeft = hash21(cell + vec2f(0.0, 1.0));
  let topRight = hash21(cell + vec2f(1.0, 1.0));
  return mix(
    mix(bottomLeft, bottomRight, smoothFraction.x),
    mix(topLeft, topRight, smoothFraction.x),
    smoothFraction.y,
  );
}

fn background(origin: vec3f, rayVector: vec3f, direction: vec3f) -> vec3f {
  let sky = mix(SKY_BOTTOM, SKY_TOP, saturate(direction.y * 0.5 + 0.5));
  let floorY = view.boxCenterY - view.boxExtent.y;
  let planeParameter = (floorY - origin.y) / rayVector.y;
  if (rayVector.y >= 0.0 || planeParameter <= 0.0) {
    return sky;
  }

  let hit = origin + rayVector * planeParameter;
  let pixelScale = 2.0 * view.tanHalfFov / view.resolution.y;
  let dRayDx = view.cameraRight * pixelScale;
  let dRayDy = -view.cameraUp * pixelScale;
  let dHitDx = (dRayDx.xz - rayVector.xz * (dRayDx.y / rayVector.y)) * planeParameter;
  let dHitDy = (dRayDy.xz - rayVector.xz * (dRayDy.y / rayVector.y)) * planeParameter;

  let uvPrimary = hit.xz * FLOOR_TILES_PER_UNIT;
  let dUvPrimaryDx = dHitDx * FLOOR_TILES_PER_UNIT;
  let dUvPrimaryDy = dHitDy * FLOOR_TILES_PER_UNIT;

  let detailBasis = mat2x2f(
    vec2f(FLOOR_DETAIL_COS, FLOOR_DETAIL_SIN),
    vec2f(-FLOOR_DETAIL_SIN, FLOOR_DETAIL_COS),
  ) * FLOOR_DETAIL_SCALE;
  let uvDetail = detailBasis * uvPrimary + FLOOR_DETAIL_OFFSET;
  let dUvDetailDx = detailBasis * dUvPrimaryDx;
  let dUvDetailDy = detailBasis * dUvPrimaryDy;

  let blendWeight = mix(0.3, 0.7, valueNoise2d(hit.xz * FLOOR_BLEND_FREQUENCY));
  let varianceScale = inverseSqrt(
    blendWeight * blendWeight + (1.0 - blendWeight) * (1.0 - blendWeight),
  );
  let macroNoise = valueNoise2d(hit.xz * FLOOR_MACRO_FREQUENCY + vec2f(19.4, 7.2)) * 0.65
    + valueNoise2d(hit.xz * (FLOOR_MACRO_FREQUENCY * 2.3) + vec2f(4.7, 31.8)) * 0.35;
  let macroVariation = 1.0 + (macroNoise * 2.0 - 1.0) * FLOOR_MACRO_AMPLITUDE;

  let albedoPrimary = textureSampleGrad(floorAlbedo, floorSampler, uvPrimary, dUvPrimaryDx, dUvPrimaryDy).rgb;
  let albedoDetail = textureSampleGrad(floorAlbedo, floorSampler, uvDetail, dUvDetailDx, dUvDetailDy).rgb;
  let blendedAlbedo = mix(albedoPrimary, albedoDetail, blendWeight);
  let restoredAlbedo = max(
    FLOOR_MEAN_ALBEDO + (blendedAlbedo - FLOOR_MEAN_ALBEDO) * varianceScale,
    vec3f(0.01),
  );
  let albedo = restoredAlbedo * FLOOR_ALBEDO_TINT * macroVariation;

  let normalSamplePrimary = textureSampleGrad(floorNormal, floorSampler, uvPrimary, dUvPrimaryDx, dUvPrimaryDy).xyz * 2.0 - 1.0;
  let normalSampleDetail = textureSampleGrad(floorNormal, floorSampler, uvDetail, dUvDetailDx, dUvDetailDy).xyz * 2.0 - 1.0;
  let worldNormalPrimary = vec3f(normalSamplePrimary.x, normalSamplePrimary.z, -normalSamplePrimary.y);
  let worldNormalDetail = vec3f(
    FLOOR_DETAIL_COS * normalSampleDetail.x - FLOOR_DETAIL_SIN * normalSampleDetail.y,
    normalSampleDetail.z,
    -FLOOR_DETAIL_SIN * normalSampleDetail.x - FLOOR_DETAIL_COS * normalSampleDetail.y,
  );
  let blendedNormal = mix(worldNormalPrimary, worldNormalDetail, blendWeight);
  let normalScale = FLOOR_NORMAL_STRENGTH * varianceScale;
  let normal = normalize(
    vec3f(blendedNormal.x * normalScale, max(blendedNormal.y, 1.0e-3), blendedNormal.z * normalScale),
  );

  let roughnessPrimary = textureSampleGrad(floorRoughness, floorSampler, uvPrimary, dUvPrimaryDx, dUvPrimaryDy).r;
  let roughnessDetail = textureSampleGrad(floorRoughness, floorSampler, uvDetail, dUvDetailDx, dUvDetailDy).r;
  let roughness = clamp(mix(roughnessPrimary, roughnessDetail, blendWeight), FLOOR_MIN_ROUGHNESS, 1.0);

  let shadowRay = intersectBox(hit - getBoxCenter(), view.lightDirection, view.boxExtent);
  var shadow = 1.0;
  if (shadowRay.y > max(shadowRay.x, 0.0)) {
    let entry = hit + view.lightDirection * max(shadowRay.x, 0.0);
    shadow = textureSampleLevel(light, linearSampler, toTextureCoordinate(entry), 0.0).x;
  }
  if (isOccludedByObstacles(hit, view.lightDirection, OBSTACLE_SHADOW_BIAS, OBSTACLE_MAX_T)) {
    shadow = 0.0;
  }

  let viewDir = -direction;
  let nDotL = max(dot(normal, view.lightDirection), 0.0);
  let nDotV = max(dot(normal, viewDir), 1.0e-4);
  let halfVector = normalize(view.lightDirection + viewDir);
  let nDotH = max(dot(normal, halfVector), 0.0);
  let vDotH = max(dot(viewDir, halfVector), 0.0);

  let fresnel = FLOOR_F0 + (1.0 - FLOOR_F0) * pow(1.0 - vDotH, 5.0);
  let alpha = roughness * roughness;
  let alphaSquared = alpha * alpha;
  let ndfDenominator = nDotH * nDotH * (alphaSquared - 1.0) + 1.0;
  let ndf = alphaSquared / (PI * ndfDenominator * ndfDenominator);
  let smithK = (roughness + 1.0) * (roughness + 1.0) * 0.125;
  let visibility = 0.25 / ((nDotL * (1.0 - smithK) + smithK) * (nDotV * (1.0 - smithK) + smithK));
  let directDiffuse = albedo * ((1.0 - fresnel) / PI);
  let directSpecular = vec3f(ndf * visibility * fresnel);
  let direct = LIGHT_COLOR * (view.lightIntensity * mix(1.0, shadow, SHADOW_STRENGTH) * nDotL) * (directDiffuse + directSpecular);

  let skyDiffuse = albedo * SKY_COLOR * (0.25 * (0.5 + 0.5 * normal.y));
  let skyFresnel = FLOOR_F0 + (max(1.0 - roughness, FLOOR_F0) - FLOOR_F0) * pow(1.0 - nDotV, 5.0);
  let skySpecular = SKY_COLOR * (0.14 * skyFresnel * (1.0 - roughness * 0.6));
  let lit = direct + skyDiffuse + skySpecular + albedo * AMBIENT_LIGHT;

  let horizontalExtent = max(view.boxExtent.x, view.boxExtent.z);
  let fade = exp(-FLOOR_FADE_PER_EXTENT * length(hit.xz) / max(horizontalExtent, 1.0e-3));
  return mix(sky, lit, fade);
}

struct SurfaceSample {
  albedo: vec3f,
  normal: vec3f,
  roughness: f32,
}

struct ObstacleMaterialParams {
  tilesPerUnit: f32,
  normalStrength: f32,
  albedoTint: vec3f,
}

fn getObstacleMaterialParams(materialIndex: u32) -> ObstacleMaterialParams {
  // 0: Plaster001, 1: Bricks059 (1 m tile), 2: Concrete031, 3: Concrete048.
  if (materialIndex == 1u) {
    return ObstacleMaterialParams(4.0, 1.35, vec3f(0.45, 0.42, 0.42));
  }
  if (materialIndex == 2u) {
    return ObstacleMaterialParams(2.0, 1.25, vec3f(0.58, 0.59, 0.61));
  }
  if (materialIndex == 3u) {
    return ObstacleMaterialParams(2.0, 1.2, vec3f(0.42, 0.41, 0.4));
  }
  return ObstacleMaterialParams(2.0, 1.15, vec3f(0.32, 0.33, 0.35));
}

fn samplePlaneMaterial(
  position: vec3f,
  dPosDx: vec3f,
  dPosDy: vec3f,
  tangent: vec3f,
  bitangent: vec3f,
  surfaceNormal: vec3f,
  materialIndex: u32,
  params: ObstacleMaterialParams,
) -> SurfaceSample {
  let uv = vec2f(dot(position, tangent), dot(position, bitangent)) * params.tilesPerUnit;
  let dUvDx = vec2f(dot(dPosDx, tangent), dot(dPosDx, bitangent)) * params.tilesPerUnit;
  let dUvDy = vec2f(dot(dPosDy, tangent), dot(dPosDy, bitangent)) * params.tilesPerUnit;
  let albedo = textureSampleGrad(obstacleAlbedos, floorSampler, uv, materialIndex, dUvDx, dUvDy).rgb
    * params.albedoTint;
  let normalMap = textureSampleGrad(obstacleNormals, floorSampler, uv, materialIndex, dUvDx, dUvDy).xyz
    * 2.0 - 1.0;
  let mappedNormal = normalize(
    tangent * (normalMap.x * params.normalStrength)
      - bitangent * (normalMap.y * params.normalStrength)
      + surfaceNormal * max(normalMap.z, 1.0e-3),
  );
  let roughness = clamp(
    textureSampleGrad(obstacleRoughnesses, floorSampler, uv, materialIndex, dUvDx, dUvDy).r,
    OBSTACLE_MIN_ROUGHNESS,
    1.0,
  );
  return SurfaceSample(albedo, mappedNormal, roughness);
}

fn sampleObstacleSurface(
  obstacle: Obstacle,
  hitPosition: vec3f,
  geometricNormal: vec3f,
  dHitDx: vec3f,
  dHitDy: vec3f,
) -> SurfaceSample {
  let materialIndex = min(obstacle.materialIndex, OBSTACLE_MATERIAL_COUNT - 1u);
  let params = getObstacleMaterialParams(materialIndex);

  if (obstacle.kind == OBSTACLE_BOX) {
    let localPos = select(
      rotateY(hitPosition - obstacle.center, -obstacle.yaw),
      hitPosition,
      obstacle.yaw == 0.0,
    );
    let localNormal = rotateY(geometricNormal, -obstacle.yaw);
    let localDPosDx = rotateY(dHitDx, -obstacle.yaw);
    let localDPosDy = rotateY(dHitDy, -obstacle.yaw);

    var localTangent = vec3f(sign(localNormal.z), 0.0, 0.0);
    var localBitangent = vec3f(0.0, -1.0, 0.0);
    if (abs(localNormal.x) > 0.5) {
      localTangent = vec3f(0.0, 0.0, -sign(localNormal.x));
      localBitangent = vec3f(0.0, -1.0, 0.0);
    } else if (abs(localNormal.y) > 0.5) {
      localTangent = vec3f(1.0, 0.0, 0.0);
      localBitangent = vec3f(0.0, 0.0, sign(localNormal.y));
    }

    let localSample = samplePlaneMaterial(
      localPos,
      localDPosDx,
      localDPosDy,
      localTangent,
      localBitangent,
      localNormal,
      materialIndex,
      params,
    );
    return SurfaceSample(
      localSample.albedo,
      normalize(rotateY(localSample.normal, obstacle.yaw)),
      localSample.roughness,
    );
  }

  let localPos = hitPosition - obstacle.center;
  let sharpWeights = pow(abs(geometricNormal), vec3f(4.0));
  let weights = sharpWeights / max(sharpWeights.x + sharpWeights.y + sharpWeights.z, 1.0e-5);
  let signX = select(-1.0, 1.0, geometricNormal.x >= 0.0);
  let signY = select(-1.0, 1.0, geometricNormal.y >= 0.0);
  let signZ = select(-1.0, 1.0, geometricNormal.z >= 0.0);

  let sampleX = samplePlaneMaterial(
    localPos,
    dHitDx,
    dHitDy,
    vec3f(0.0, 0.0, -signX),
    vec3f(0.0, -1.0, 0.0),
    geometricNormal,
    materialIndex,
    params,
  );
  let sampleY = samplePlaneMaterial(
    localPos,
    dHitDx,
    dHitDy,
    vec3f(1.0, 0.0, 0.0),
    vec3f(0.0, 0.0, signY),
    geometricNormal,
    materialIndex,
    params,
  );
  let sampleZ = samplePlaneMaterial(
    localPos,
    dHitDx,
    dHitDy,
    vec3f(signZ, 0.0, 0.0),
    vec3f(0.0, -1.0, 0.0),
    geometricNormal,
    materialIndex,
    params,
  );

  let albedo = sampleX.albedo * weights.x + sampleY.albedo * weights.y + sampleZ.albedo * weights.z;
  let normal = normalize(
    sampleX.normal * weights.x + sampleY.normal * weights.y + sampleZ.normal * weights.z,
  );
  let roughness =
    sampleX.roughness * weights.x + sampleY.roughness * weights.y + sampleZ.roughness * weights.z;
  return SurfaceSample(albedo, normal, roughness);
}

fn shadeObstacle(
  hitPosition: vec3f,
  geometricNormal: vec3f,
  rayVector: vec3f,
  viewDirection: vec3f,
  hitDistance: f32,
  obstacleIndex: i32,
  cellsPerUnit: f32,
) -> vec3f {
  let obstacle = obstacles.items[u32(obstacleIndex)];
  let pixelScale = 2.0 * view.tanHalfFov / view.resolution.y;
  let dRayDx = view.cameraRight * pixelScale;
  let dRayDy = -view.cameraUp * pixelScale;
  let rayLength = length(rayVector);
  let rayParameter = hitDistance / rayLength;
  let denom = dot(rayVector, geometricNormal);
  let minDenom = OBSTACLE_GRAZING_DENOM * rayLength;
  let safeDenom = select(-max(-denom, minDenom), max(denom, minDenom), denom >= 0.0);
  let dHitDx = (dRayDx - rayVector * (dot(dRayDx, geometricNormal) / safeDenom)) * rayParameter;
  let dHitDy = (dRayDy - rayVector * (dot(dRayDy, geometricNormal) / safeDenom)) * rayParameter;
  let surface = sampleObstacleSurface(obstacle, hitPosition, geometricNormal, dHitDx, dHitDy);
  let albedo = surface.albedo;
  let normal = surface.normal;
  let roughness = surface.roughness;

  let lightSamplePos = hitPosition + geometricNormal * (2.5 / cellsPerUnit);
  let sampleCoord = toTextureCoordinate(lightSamplePos);
  let isInsideBox = all(sampleCoord >= vec3f(0.0)) && all(sampleCoord <= vec3f(1.0));
  var lightSample = vec2f(1.0, 1.0);
  if (isInsideBox) {
    lightSample = textureSampleLevel(light, linearSampler, sampleCoord, 0.0).xy;
  } else {
    let shadowRay = intersectBox(lightSamplePos - getBoxCenter(), view.lightDirection, view.boxExtent);
    if (shadowRay.y > max(shadowRay.x, 0.0)) {
      let entry = lightSamplePos + view.lightDirection * max(shadowRay.x, 0.0);
      lightSample.x = textureSampleLevel(light, linearSampler, toTextureCoordinate(entry), 0.0).x;
    }
  }
  let isShadowed = isOccludedByObstacles(
    hitPosition + geometricNormal * OBSTACLE_SHADOW_BIAS,
    view.lightDirection,
    OBSTACLE_SHADOW_BIAS,
    OBSTACLE_MAX_T,
  );
  let keyShadow = mix(1.0, select(lightSample.x, 0.0, isShadowed), SHADOW_STRENGTH);

  let viewDir = -viewDirection;
  let nDotL = max(dot(normal, view.lightDirection), 0.0);
  let nDotV = max(dot(normal, viewDir), 1.0e-4);
  let halfVector = normalize(view.lightDirection + viewDir);
  let nDotH = max(dot(normal, halfVector), 0.0);
  let vDotH = max(dot(viewDir, halfVector), 0.0);

  let fresnel = OBSTACLE_F0 + (1.0 - OBSTACLE_F0) * pow(1.0 - vDotH, 5.0);
  let alpha = roughness * roughness;
  let alphaSquared = alpha * alpha;
  let ndfDenominator = nDotH * nDotH * (alphaSquared - 1.0) + 1.0;
  let ndf = alphaSquared / (PI * ndfDenominator * ndfDenominator);
  let smithK = (roughness + 1.0) * (roughness + 1.0) * 0.125;
  let visibility = 0.25 / ((nDotL * (1.0 - smithK) + smithK) * (nDotV * (1.0 - smithK) + smithK));
  let directDiffuse = albedo * ((1.0 - fresnel) / PI);
  let directSpecular = vec3f(ndf * visibility * fresnel);
  let direct = LIGHT_COLOR * (view.lightIntensity * keyShadow * nDotL) * (directDiffuse + directSpecular);

  let hemisphere = normal.y * 0.5 + 0.5;
  let skyDiffuse = albedo * SKY_COLOR * (0.14 + 0.22 * hemisphere) * lightSample.y;
  let floorBounce = albedo * FLOOR_MEAN_ALBEDO * (0.18 * (1.0 - hemisphere));
  let skyFresnel = OBSTACLE_F0 + (max(1.0 - roughness, OBSTACLE_F0) - OBSTACLE_F0) * pow(1.0 - nDotV, 5.0);
  let skySpecular = SKY_COLOR * (0.14 * skyFresnel * (1.0 - roughness * 0.6)) * lightSample.y;

  let heatPos = hitPosition + geometricNormal * (1.5 / cellsPerUnit);
  let heatCoord = toTextureCoordinate(heatPos);
  let isHeatInside = all(heatCoord >= vec3f(0.0)) && all(heatCoord <= vec3f(1.0));
  let nearbyTemp = select(0.0, textureSampleLevel(scalars, linearSampler, heatCoord, 0.0).y, isHeatInside);
  let fireBounce = albedo * incandescence(nearbyTemp) * view.glow * 0.08;

  let selectionFresnel = pow(1.0 - max(dot(geometricNormal, viewDir), 0.0), 2.5);
  let selectionRim = select(
    vec3f(0.0),
    SELECTION_COLOR * (0.12 + 0.55 * selectionFresnel),
    obstacleIndex == obstacles.selectedIndex,
  );
  return direct + skyDiffuse + albedo * AMBIENT_LIGHT + floorBounce + skySpecular + fireBounce + selectionRim;
}

fn toneMap(color: vec3f) -> vec3f {
  let mapped = saturate((color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14));
  return select(1.055 * pow(mapped, vec3f(1.0 / 2.4)) - 0.055, mapped * 12.92, mapped <= vec3f(0.0031308));
}

@fragment
fn fragmentMain(input: Varyings) -> @location(0) vec4f {
  let aspect = view.resolution.x / view.resolution.y;
  let rayVector =
    view.cameraForward
      + view.cameraRight * input.ndc.x * aspect * view.tanHalfFov
      + view.cameraUp * input.ndc.y * view.tanHalfFov;
  let direction = normalize(rayVector);
  let origin = view.cameraPosition;
  let size = vec3f(textureDimensions(scalars));
  let cellsPerUnit = size.y / (2.0 * view.boxExtent.y);
  let floorY = view.boxCenterY - view.boxExtent.y;
  let floorDistance = (floorY - origin.y) / direction.y;
  let obstacleMaxT = select(OBSTACLE_MAX_T, floorDistance, direction.y < 0.0 && floorDistance > 0.0);
  let obstacleHit = intersectObstacles(origin, direction, OBSTACLE_RAY_MIN_T, obstacleMaxT);
  let span = intersectBox(origin - getBoxCenter(), direction, view.boxExtent);

  var surfaceColor = vec3f(0.0);
  var marchEnd = span.y;
  if (obstacleHit.index >= 0) {
    surfaceColor = shadeObstacle(
      origin + direction * obstacleHit.t,
      obstacleHit.normal,
      rayVector,
      direction,
      obstacleHit.t,
      obstacleHit.index,
      cellsPerUnit,
    );
    marchEnd = min(span.y, obstacleHit.t);
  } else {
    surfaceColor = background(origin, rayVector, direction);
  }

  let marchStart = max(span.x, 0.0);
  if (marchEnd <= marchStart) {
    return vec4f(toneMap(surfaceColor), 1.0);
  }

  let stepLength = view.stepSize / cellsPerUnit;
  let depthPerUnitDensity = view.extinction * stepLength;
  let phase = henyeyGreenstein(dot(direction, view.lightDirection), PHASE_ASYMMETRY);
  let keyLight = LIGHT_COLOR * view.lightIntensity * phase;
  let ambient = SKY_COLOR / (4.0 * PI);
  let jitter = interleavedGradientNoise(input.position.xy + view.noiseOffset * 5.588238);

  var distanceAlong = marchStart + jitter * min(stepLength, marchEnd - marchStart);
  var transmittance = 1.0;
  var radiance = vec3f(0.0);
  for (var stepIndex = 0u; stepIndex < MAX_STEPS; stepIndex++) {
    if (distanceAlong >= marchEnd || transmittance < MIN_TRANSMITTANCE) {
      break;
    }

    let step = min(stepLength, marchEnd - distanceAlong);
    let stepFraction = step / stepLength;
    let coordinate = toTextureCoordinate(origin + direction * distanceAlong);
    let fade = boundaryFade(coordinate);
    let rawSmoke = textureSampleLevel(scalars, linearSampler, coordinate, 0.0);
    let smoke = rawSmoke * fade;
    let emission = incandescence(smoke.y) * view.glow * step;
    radiance += transmittance * emission;
    if (smoke.x < EMPTY_DENSITY) {
      distanceAlong += stepLength * EMPTY_STEP_SCALE;
      continue;
    }

    let shadow = textureSampleLevel(light, linearSampler, coordinate, 0.0);
    let inScattered = (keyLight * shadow.x + ambient * shadow.y) * ALBEDO;
    let stepTransmittance = exp(-smoke.x * depthPerUnitDensity * stepFraction);
    radiance += transmittance * inScattered * (1.0 - stepTransmittance);
    transmittance *= stepTransmittance;
    distanceAlong += step;
  }

  return vec4f(toneMap(radiance + transmittance * surfaceColor), 1.0);
}
