@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var scalars: texture_3d<f32>;
@group(0) @binding(2) var light: texture_3d<f32>;
@group(0) @binding(3) var linearSampler: sampler;
@group(0) @binding(4) var<uniform> obstacles: ObstacleData;

const ALBEDO = 0.92;
const PHASE_ASYMMETRY = 0.35;
const LIGHT_COLOR = vec3f(1.0, 0.94, 0.85);
const SKY_COLOR = vec3f(0.32, 0.4, 0.55);
const SKY_TOP = vec3f(0.1, 0.12, 0.16);
const SKY_BOTTOM = vec3f(0.02, 0.022, 0.028);
const FLOOR_COLOR = vec3f(0.11, 0.105, 0.1);
const FLOOR_FADE_PER_EXTENT = 0.14;
const OBSTACLE_COLOR = vec3f(0.24, 0.25, 0.28);
const SELECTION_COLOR = vec3f(0.95, 0.74, 0.42);
const OBSTACLE_RAY_MIN_T = 1.0e-4;
const OBSTACLE_SHADOW_BIAS = 1.0e-3;
const OBSTACLE_MAX_T = 1.0e6;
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

fn toTextureCoordinate(position: vec3f) -> vec3f {
  return (position + view.boxExtent) / (2.0 * view.boxExtent);
}

fn background(origin: vec3f, direction: vec3f) -> vec3f {
  let sky = mix(SKY_BOTTOM, SKY_TOP, saturate(direction.y * 0.5 + 0.5));
  let floorDistance = (-view.boxExtent.y - origin.y) / direction.y;
  if (direction.y >= 0.0 || floorDistance <= 0.0) {
    return sky;
  }

  let hit = origin + direction * floorDistance;
  let shadowRay = intersectBox(hit, view.lightDirection, view.boxExtent);
  var shadow = 1.0;
  if (shadowRay.y > max(shadowRay.x, 0.0)) {
    let entry = hit + view.lightDirection * max(shadowRay.x, 0.0);
    shadow = textureSampleLevel(light, linearSampler, toTextureCoordinate(entry), 0.0).x;
  }
  if (isOccludedByObstacles(hit, view.lightDirection, OBSTACLE_SHADOW_BIAS, OBSTACLE_MAX_T)) {
    shadow = 0.0;
  }
  let diffuse = max(view.lightDirection.y, 0.0) * shadow * view.lightIntensity / PI;
  let lit = FLOOR_COLOR * (LIGHT_COLOR * diffuse + SKY_COLOR * 0.25);
  let horizontalExtent = max(view.boxExtent.x, view.boxExtent.z);
  let fade = exp(-FLOOR_FADE_PER_EXTENT * length(hit.xz) / max(horizontalExtent, 1.0e-3));
  return mix(sky, lit, fade);
}

fn shadeObstacle(
  hitPosition: vec3f,
  normal: vec3f,
  viewDirection: vec3f,
  obstacleIndex: i32,
  cellsPerUnit: f32,
) -> vec3f {
  let lightSamplePos = hitPosition + normal * (2.5 / cellsPerUnit);
  let sampleCoord = toTextureCoordinate(lightSamplePos);
  let isInsideBox = all(sampleCoord >= vec3f(0.0)) && all(sampleCoord <= vec3f(1.0));
  var lightSample = vec2f(1.0, 1.0);
  if (isInsideBox) {
    lightSample = textureSampleLevel(light, linearSampler, sampleCoord, 0.0).xy;
  } else {
    let shadowRay = intersectBox(lightSamplePos, view.lightDirection, view.boxExtent);
    if (shadowRay.y > max(shadowRay.x, 0.0)) {
      let entry = lightSamplePos + view.lightDirection * max(shadowRay.x, 0.0);
      lightSample.x = textureSampleLevel(light, linearSampler, toTextureCoordinate(entry), 0.0).x;
    }
  }
  let isShadowed = isOccludedByObstacles(
    hitPosition + normal * OBSTACLE_SHADOW_BIAS,
    view.lightDirection,
    OBSTACLE_SHADOW_BIAS,
    OBSTACLE_MAX_T,
  );
  let keyShadow = select(lightSample.x, 0.0, isShadowed);
  let nDotL = max(dot(normal, view.lightDirection), 0.0);
  let diffuse = LIGHT_COLOR * (nDotL * keyShadow * view.lightIntensity / PI);
  let halfVector = normalize(view.lightDirection - viewDirection);
  let specular = LIGHT_COLOR * (pow(max(dot(normal, halfVector), 0.0), 48.0) * 0.14 * keyShadow * view.lightIntensity / PI);
  let hemisphere = normal.y * 0.5 + 0.5;
  let ambient = SKY_COLOR * (0.14 + 0.22 * hemisphere) * lightSample.y + FLOOR_COLOR * (0.18 * (1.0 - hemisphere));
  let heatPos = hitPosition + normal * (1.5 / cellsPerUnit);
  let heatCoord = toTextureCoordinate(heatPos);
  let isHeatInside = all(heatCoord >= vec3f(0.0)) && all(heatCoord <= vec3f(1.0));
  let nearbyTemp = select(0.0, textureSampleLevel(scalars, linearSampler, heatCoord, 0.0).y, isHeatInside);
  let fireBounce = incandescence(nearbyTemp) * view.glow * 0.06;
  let fresnel = pow(1.0 - max(dot(normal, -viewDirection), 0.0), 2.5);
  let selectionRim = select(
    vec3f(0.0),
    SELECTION_COLOR * (0.12 + 0.55 * fresnel),
    obstacleIndex == obstacles.selectedIndex,
  );
  return OBSTACLE_COLOR * (diffuse + ambient + fireBounce) + specular + selectionRim;
}

fn toneMap(color: vec3f) -> vec3f {
  let mapped = saturate((color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14));
  return select(1.055 * pow(mapped, vec3f(1.0 / 2.4)) - 0.055, mapped * 12.92, mapped <= vec3f(0.0031308));
}

@fragment
fn fragmentMain(input: Varyings) -> @location(0) vec4f {
  let aspect = view.resolution.x / view.resolution.y;
  let direction = normalize(
    view.cameraForward
      + view.cameraRight * input.ndc.x * aspect * view.tanHalfFov
      + view.cameraUp * input.ndc.y * view.tanHalfFov,
  );
  let origin = view.cameraPosition;
  let size = vec3f(textureDimensions(scalars));
  let cellsPerUnit = size.y / (2.0 * view.boxExtent.y);
  let floorDistance = (-view.boxExtent.y - origin.y) / direction.y;
  let obstacleMaxT = select(OBSTACLE_MAX_T, floorDistance, direction.y < 0.0 && floorDistance > 0.0);
  let obstacleHit = intersectObstacles(origin, direction, OBSTACLE_RAY_MIN_T, obstacleMaxT);
  let span = intersectBox(origin, direction, view.boxExtent);

  var surfaceColor = vec3f(0.0);
  var marchEnd = span.y;
  if (obstacleHit.index >= 0) {
    surfaceColor = shadeObstacle(
      origin + direction * obstacleHit.t,
      obstacleHit.normal,
      direction,
      obstacleHit.index,
      cellsPerUnit,
    );
    marchEnd = min(span.y, obstacleHit.t);
  } else {
    surfaceColor = background(origin, direction);
  }

  let marchStart = max(span.x, 0.0);
  if (marchEnd <= marchStart) {
    return vec4f(toneMap(surfaceColor), 1.0);
  }

  let stepLength = view.stepSize / cellsPerUnit;
  let depthPerUnitDensity = view.extinction / size.y * view.stepSize;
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
    let smoke = textureSampleLevel(scalars, linearSampler, coordinate, 0.0);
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
