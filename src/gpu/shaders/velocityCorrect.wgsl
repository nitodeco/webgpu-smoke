@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var velocity: texture_3d<f32>;
@group(0) @binding(2) var forward: texture_3d<f32>;
@group(0) @binding(3) var centered: texture_3d<f32>;
@group(0) @binding(4) var linearSampler: sampler;
@group(0) @binding(5) var forces: texture_3d<f32>;
@group(0) @binding(6) var output: texture_storage_3d<rgba16float, write>;
@group(0) @binding(7) var solid: texture_3d<f32>;

const MIN_SPONGE_WIDTH_IN_CELLS = 2.0;
const SIDE_SPONGE_FRACTION = 0.1;
const TOP_SPONGE_FRACTION = 0.08;
const TOP_SPONGE_RATE_PER_SECOND = 8.0;
const SIDE_TANGENTIAL_SPONGE_RATE = 4.0;
const SIDE_INFLOW_SPONGE_RATE = 6.0;
const WIND_UPWIND_SPONGE_RATE = 10.0;
const EXCESS_SPEED_THRESHOLD = 1.5;
const EXCESS_SPEED_DAMPING = 4.0;

// Directional absorbing layer on all five open faces: outward normal flow is never damped so
// smoke exits freely through the sides and ceiling, while backflow, upwind inflow, and
// boundary-tangential swirl relax smoothly toward the ambient wind velocity.
fn spongeRelaxFactor(
  position: vec3f,
  size: vec3f,
  component: u32,
  velocityValue: f32,
  ambientValue: f32,
  dt: f32,
) -> f32 {
  let sideWidth = max(MIN_SPONGE_WIDTH_IN_CELLS, min(size.x, size.z) * SIDE_SPONGE_FRACTION);
  let topWidth = max(MIN_SPONGE_WIDTH_IN_CELLS, size.y * TOP_SPONGE_FRACTION);
  let lowX = saturate(1.0 - (position.x + 0.5) / sideWidth);
  let highX = saturate(1.0 - (size.x - 0.5 - position.x) / sideWidth);
  let lowZ = saturate(1.0 - (position.z + 0.5) / sideWidth);
  let highZ = saturate(1.0 - (size.z - 0.5 - position.z) / sideWidth);
  let topDepth = saturate(1.0 - (size.y - 0.5 - position.y) / topWidth);
  if (lowX + highX + lowZ + highZ + topDepth <= 0.0) {
    return 1.0;
  }

  var rate = 0.0;
  if (component == 0u || component == 2u) {
    let lowNormal = select(lowZ, lowX, component == 0u);
    let highNormal = select(highZ, highX, component == 0u);
    let sideTangential = select(max(lowX, highX), max(lowZ, highZ), component == 0u);
    let isUpwindLow = lowNormal > 0.0 && ambientValue > WIND_INFLOW_EPSILON;
    let isUpwindHigh = highNormal > 0.0 && ambientValue < -WIND_INFLOW_EPSILON;
    let isOutflowLow = lowNormal > 0.0 && !isUpwindLow && velocityValue < min(ambientValue, 0.0);
    let isOutflowHigh = highNormal > 0.0 && !isUpwindHigh && velocityValue > max(ambientValue, 0.0);
    if (isOutflowLow || isOutflowHigh) {
      return 1.0;
    }

    let upwindDepth = select(0.0, lowNormal, isUpwindLow) + select(0.0, highNormal, isUpwindHigh);
    let backflowDepth = select(0.0, lowNormal, lowNormal > 0.0 && !isUpwindLow && velocityValue > 0.0)
      + select(0.0, highNormal, highNormal > 0.0 && !isUpwindHigh && velocityValue < 0.0);
    let normalRate = max(
      WIND_UPWIND_SPONGE_RATE * upwindDepth * upwindDepth,
      SIDE_INFLOW_SPONGE_RATE * backflowDepth * backflowDepth,
    );
    rate = max(
      max(normalRate, SIDE_TANGENTIAL_SPONGE_RATE * sideTangential * sideTangential),
      TOP_SPONGE_RATE_PER_SECOND * topDepth * topDepth,
    );
  } else {
    if (topDepth > 0.0 && velocityValue > 0.0) {
      return 1.0;
    }

    let sideTangential = max(max(lowX, highX), max(lowZ, highZ));
    rate = max(
      TOP_SPONGE_RATE_PER_SECOND * topDepth * topDepth,
      SIDE_TANGENTIAL_SPONGE_RATE * sideTangential * sideTangential,
    );
  }
  if (rate <= 0.0) {
    return 1.0;
  }
  return exp(-rate * dt);
}

fn dampExcessSpeed(value: f32, ambient: f32, speedScale: f32, dt: f32) -> f32 {
  let relative = value - ambient;
  let excess = abs(relative) / max(speedScale, 1.0) - EXCESS_SPEED_THRESHOLD;
  if (excess <= 0.0) {
    return value;
  }
  return ambient + relative * exp(-EXCESS_SPEED_DAMPING * excess * excess * dt);
}

fn loadForce(cell: vec3i, size: vec3i) -> vec3f {
  return textureLoad(forces, clamp(cell, vec3i(0), size - 1), 0).xyz;
}

@compute @workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id >= textureDimensions(output))) {
    return;
  }

  let size = textureDimensions(centered);
  let sizeInt = vec3i(size);
  let sizeFloat = vec3f(size);
  let speedScale = characteristicSpeed(params, params.cellsPerUnit);
  let maxSpeed = maxAllowedSpeed(params, params.cellsPerUnit);
  let texel = vec3i(id);
  let original = textureLoad(velocity, texel, 0);
  let predicted = textureLoad(forward, texel, 0);
  let hasObstacles = params.hasObstacles != 0u;
  var solidPos = vec4f(0.0);
  if (hasObstacles) {
    solidPos = loadSolidSample(solid, texel, sizeInt);
  }
  let displacement = abs(original.xyz) * params.dt;
  let needsCorrection = any(displacement > vec3f(0.01));
  let forcePos = loadForce(texel, sizeInt);
  var result = vec4f(0.0);
  for (var component = 0u; component < 3u; component++) {
    if (!isFace(id, component, size) || isWallFace(id, component)) {
      continue;
    }

    if (hasObstacles) {
      let solidFace = getSolidFaceWithPos(solid, texel, component, sizeInt, solidPos);
      if (solidFace.isSolid) {
        result[component] = sanitize(solidFace.velocity, MAX_VELOCITY);
        continue;
      }
    }

    if (isInflowFace(id, component, size, params.windVelocity)) {
      result[component] = sanitize(params.windVelocity[component], MAX_VELOCITY);
      continue;
    }

    let position = facePosition(id, component);
    let offset = 0.5 * vec3f(axis(component));
    let ambient = params.windVelocity[component];
    var limited = predicted[component];
    if (needsCorrection) {
      let halfTravel = sampleCentered(centered, linearSampler, position) * (0.5 * params.dt);
      let source = position - params.dt * sampleCentered(centered, linearSampler, position - halfTravel);
      let reverseSource = position + params.dt * sampleCentered(centered, linearSampler, position + halfTravel);
      if (isInOpenDomain(source, sizeFloat) && isInOpenDomain(reverseSource, sizeFloat)) {
        let reversed = sampleFace(forward, linearSampler, reverseSource, component, params.windVelocity);
        let corrected = predicted[component] + 0.5 * (original[component] - reversed);
        let range = faceCornerRange(velocity, source + offset, sizeInt, component);
        limited = clamp(corrected, range.x, range.y);
      }
    }
    let force = 0.5 * (forcePos[component] + loadForce(texel - axis(component), sizeInt)[component]);
    let forced = limited + params.dt * force;
    let excessDamped = dampExcessSpeed(forced, ambient, speedScale, params.dt);
    let relaxFactor = spongeRelaxFactor(position, sizeFloat, component, excessDamped, ambient, params.dt);
    let damped = mix(ambient, excessDamped, relaxFactor);
    let emitted = mix(damped, params.emitterVelocity[component], emitterFalloff(params, position));
    result[component] = sanitize(emitted, maxSpeed);
  }
  textureStore(output, texel, result);
}
