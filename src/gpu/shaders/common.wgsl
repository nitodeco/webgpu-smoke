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
}

const WORKGROUP_SIZE = 4;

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
  return 1.0 - smoothstep(0.6 * params.emitterRadius, params.emitterRadius, distanceToEmitter);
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
