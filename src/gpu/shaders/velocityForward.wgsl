@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var velocity: texture_3d<f32>;
@group(0) @binding(2) var centered: texture_3d<f32>;
@group(0) @binding(3) var linearSampler: sampler;
@group(0) @binding(4) var output: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id >= textureDimensions(output))) {
    return;
  }

  let size = textureDimensions(centered);
  var result = vec4f(0.0);
  for (var component = 0u; component < 3u; component++) {
    if (isFace(id, component, size) && !isWallFace(id, component)) {
      let source = trace(centered, linearSampler, facePosition(id, component), params.dt);
      result[component] = sampleFace(velocity, linearSampler, source, component, params.windVelocity);
    }
  }
  textureStore(output, id, result);
}
