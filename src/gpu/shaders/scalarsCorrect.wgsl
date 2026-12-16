@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var scalars: texture_3d<f32>;
@group(0) @binding(2) var forward: texture_3d<f32>;
@group(0) @binding(3) var centered: texture_3d<f32>;
@group(0) @binding(4) var linearSampler: sampler;
@group(0) @binding(5) var output: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(WORKGROUP_SIZE, WORKGROUP_SIZE, WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(output);
  if (any(id >= size)) {
    return;
  }

  let cell = vec3i(id);
  let position = vec3f(id);
  let sizeFloat = vec3f(size);
  let source = trace(centered, linearSampler, position, params.dt);
  let predicted = textureLoad(forward, cell, 0);
  var limited = vec4f(0.0);
  if (isInOpenDomain(source, sizeFloat)) {
    let reverseSource = trace(centered, linearSampler, position, -params.dt);
    if (isInOpenDomain(reverseSource, sizeFloat)) {
      let reversed = sampleScalars(forward, linearSampler, reverseSource);
      let corrected = predicted + 0.5 * (textureLoad(scalars, cell, 0) - reversed);
      let range = cornerRange(scalars, source);
      limited = clamp(corrected, range[0], range[1]);
    } else {
      limited = predicted;
    }
  }

  let falloff = emitterFalloff(params, position);
  let jitter = 0.6 + 0.8 * hash(vec4u(id, params.frame));
  let density = max(limited.x * exp(-params.densityDecay * params.dt), params.emitterDensity * falloff);
  let temperature = max(
    limited.y * exp(-params.temperatureDecay * params.dt),
    params.emitterTemperature * falloff * jitter,
  );
  textureStore(
    output,
    cell,
    vec4f(max(sanitize(density, MAX_SCALAR), 0.0), max(sanitize(temperature, MAX_SCALAR), 0.0), 0.0, 0.0),
  );
}
