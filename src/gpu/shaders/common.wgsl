struct Params {
  frame: u32,
  dt: f32,
  time: f32,
  vorticity: f32,
  buoyancy: f32,
  densityWeight: f32,
  densityDecay: f32,
  temperatureDecay: f32,
  emitterPosition: vec3f,
  emitterRadius: f32,
  emitterVelocity: vec3f,
  emitterDensity: f32,
  emitterTemperature: f32,
  cellsPerUnit: f32,
  hasObstacles: u32,
  windVelocity: vec3f,
}

const WORKGROUP_SIZE_X = 8;
const WORKGROUP_SIZE_Y = 4;
const WORKGROUP_SIZE_Z = 2;
const MAX_HALF_FLOAT = 32768.0;
const MAX_VELOCITY = 4096.0;
const MAX_PRESSURE = 1.0e6;
const MAX_SCALAR = 16.0;
const MIN_SPEED_HEIGHT_RATIO = 0.25;
const MAX_SPEED_MULTIPLIER = 2.5;
const FLOAT_EXPONENT_MASK = 0x7f800000u;

fn sanitize(value: f32, limit: f32) -> f32 {
  let isFinite = (bitcast<u32>(value) & FLOAT_EXPONENT_MASK) != FLOAT_EXPONENT_MASK;
  return select(0.0, clamp(value, -limit, limit), isFinite);
}

fn sanitizeVec3(value: vec3f, limit: f32) -> vec3f {
  return vec3f(
    sanitize(value.x, limit),
    sanitize(value.y, limit),
    sanitize(value.z, limit),
  );
}

fn characteristicSpeed(params: Params, cellsPerUnit: f32) -> f32 {
  let emitterSpeed = length(params.emitterVelocity);
  let windSpeed = length(params.windVelocity);
  let thermalLift = max(params.emitterTemperature, params.densityWeight * params.emitterDensity);
  let buoyancySpeed = sqrt(max(2.0 * abs(params.buoyancy) * max(thermalLift, 0.25) * cellsPerUnit, 0.0));
  return max(max(max(emitterSpeed, windSpeed), buoyancySpeed), MIN_SPEED_HEIGHT_RATIO * cellsPerUnit);
}

fn maxAllowedSpeed(params: Params, cellsPerUnit: f32) -> f32 {
  return min(MAX_SPEED_MULTIPLIER * characteristicSpeed(params, cellsPerUnit), MAX_VELOCITY);
}

fn axis(index: u32) -> vec3i {
  return vec3i(i32(index == 0u), i32(index == 1u), i32(index == 2u));
}

fn isInside(cell: vec3i, size: vec3i) -> bool {
  return all(cell >= vec3i(0)) && all(cell < size);
}

fn sampleCentered(centered: texture_3d<f32>, linearSampler: sampler, position: vec3f) -> vec3f {
  let size = vec3f(textureDimensions(centered));
  return textureSampleLevel(centered, linearSampler, (position + 0.5) / size, 0.0).xyz;
}

// Second-order (midpoint) characteristic trace through the cell-centred velocity.
fn trace(centered: texture_3d<f32>, linearSampler: sampler, position: vec3f, dt: f32) -> vec3f {
  let midpoint = position - 0.5 * dt * sampleCentered(centered, linearSampler, position);
  return position - dt * sampleCentered(centered, linearSampler, midpoint);
}

// Min and max of the eight texels around a continuous texel coordinate (MacCormack limiter).
fn cornerRange(field: texture_3d<f32>, texel: vec3f) -> array<vec4f, 2> {
  let maxIndex = vec3i(textureDimensions(field)) - 1;
  let base = vec3i(floor(texel));
  var low = vec4f(3.0e38);
  var high = vec4f(-3.0e38);
  for (var corner = 0; corner < 8; corner++) {
    let offset = vec3i(corner & 1, (corner >> 1u) & 1, corner >> 2u);
    let value = textureLoad(field, clamp(base + offset, vec3i(0), maxIndex), 0);
    low = min(low, value);
    high = max(high, value);
  }
  return array(low, high);
}

fn emitterFalloff(params: Params, position: vec3f) -> f32 {
  let distanceToEmitter = distance(position, params.emitterPosition);
  let radius = max(params.emitterRadius, 1.15);
  return 1.0 - smoothstep(0.6 * radius, radius, distanceToEmitter);
}

fn hash(value: vec4u) -> f32 {
  var state = value * 1664525u + 1013904223u;
  state.x += state.y * state.w;
  state.y += state.z * state.x;
  state.z += state.x * state.y;
  state.w += state.y * state.z;
  state ^= state >> vec4u(16u);
  return f32(state.x ^ state.y ^ state.z ^ state.w) / 4294967295.0;
}
