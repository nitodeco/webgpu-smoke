@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var scalars: texture_3d<f32>;
@group(0) @binding(2) var forward: texture_3d<f32>;
@group(0) @binding(3) var centered: texture_3d<f32>;
@group(0) @binding(4) var linearSampler: sampler;
@group(0) @binding(5) var output: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var solid: texture_3d<f32>;

const FRINGE_RADIAL_START = 0.72;
const FRINGE_RADIAL_END = 1.0;
const FRINGE_TOP_START = 0.8;
const FRINGE_DOME_DROP = 0.08;
const FRINGE_DENSITY_DECAY_RATE = 4.5;
const FRINGE_TEMPERATURE_DECAY_RATE = 3.0;

// Smooth radial-and-dome open-atmosphere dilution in the outer halo so smoke dispersing beyond the
// core mixes into ambient air instead of accumulating along the rectangular grid faces.
fn openBoundaryFringe(uv: vec3f) -> f32 {
  let radial = length((uv.xz - 0.5) * 2.0);
  let radialDepth = smoothstep(FRINGE_RADIAL_START, FRINGE_RADIAL_END, radial);
  let domeTopStart = FRINGE_TOP_START - FRINGE_DOME_DROP * min(radial * radial, 1.0);
  let topDepth = smoothstep(domeTopStart, 1.0, uv.y);
  return max(radialDepth, topDepth);
}

@compute @workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(output);
  if (any(id >= size)) {
    return;
  }

  let cell = vec3i(id);
  let sizeInt = vec3i(size);
  let hasObstacles = params.hasObstacles != 0u;
  if (hasObstacles && isSolidCell(solid, cell, sizeInt)) {
    textureStore(output, cell, vec4f(0.0));
    return;
  }

  let position = vec3f(id);
  let predicted = textureLoad(forward, cell, 0);
  let current = textureLoad(scalars, cell, 0);
  let falloff = emitterFalloff(params, position);
  if (predicted.x <= 0.0 && predicted.y <= 0.0 && current.x <= 0.0 && current.y <= 0.0) {
    if (falloff <= 0.0) {
      textureStore(output, cell, vec4f(0.0));
      return;
    }
    let jitter = 0.6 + 0.8 * hash(vec4u(id, params.frame));
    let density = params.emitterDensity * falloff;
    let temperature = params.emitterTemperature * falloff * jitter;
    textureStore(
      output,
      cell,
      vec4f(max(sanitize(density, MAX_SCALAR), 0.0), max(sanitize(temperature, MAX_SCALAR), 0.0), 0.0, 0.0),
    );
    return;
  }

  let sizeFloat = vec3f(size);
  var forwardTrace: SolidTrace;
  if (hasObstacles) {
    forwardTrace = traceSolid(centered, solid, linearSampler, position, params.dt, sizeInt);
  } else {
    forwardTrace = SolidTrace(trace(centered, linearSampler, position, params.dt), false);
  }
  let source = forwardTrace.position;
  var limited = vec4f(0.0);
  if (isInOpenDomain(source, sizeFloat)) {
    var reverseTrace: SolidTrace;
    if (hasObstacles) {
      reverseTrace = traceSolid(centered, solid, linearSampler, position, -params.dt, sizeInt);
    } else {
      reverseTrace = SolidTrace(trace(centered, linearSampler, position, -params.dt), false);
    }
    let isCorrectable = isInOpenDomain(reverseTrace.position, sizeFloat)
      && !forwardTrace.hitSolid
      && !reverseTrace.hitSolid;
    if (isCorrectable) {
      let reversed = sampleScalars(forward, linearSampler, reverseTrace.position);
      let corrected = predicted + 0.5 * (current - reversed);
      let range = cornerRange(scalars, source);
      limited = clamp(corrected, range[0], range[1]);
    } else {
      limited = predicted;
    }
  }

  let jitter = 0.6 + 0.8 * hash(vec4u(id, params.frame));
  let fringe = openBoundaryFringe((position + 0.5) / sizeFloat);
  let fringeFactor = fringe * fringe;
  let effectiveDensityDecay = params.densityDecay + FRINGE_DENSITY_DECAY_RATE * fringeFactor;
  let effectiveTemperatureDecay =
    params.temperatureDecay + FRINGE_TEMPERATURE_DECAY_RATE * fringeFactor;
  let density = max(limited.x * exp(-effectiveDensityDecay * params.dt), params.emitterDensity * falloff);
  let temperature = max(
    limited.y * exp(-effectiveTemperatureDecay * params.dt),
    params.emitterTemperature * falloff * jitter,
  );
  textureStore(
    output,
    cell,
    vec4f(max(sanitize(density, MAX_SCALAR), 0.0), max(sanitize(temperature, MAX_SCALAR), 0.0), 0.0, 0.0),
  );
}
