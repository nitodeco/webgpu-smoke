@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var scalars: texture_3d<f32>;
@group(0) @binding(2) var centered: texture_3d<f32>;
@group(0) @binding(3) var linearSampler: sampler;
@group(0) @binding(4) var output: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(WORKGROUP_SIZE, WORKGROUP_SIZE, WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(output);
  if (any(id >= size)) {
    return;
  }

  let source = trace(centered, linearSampler, vec3f(id), params.dt);
  textureStore(output, id, sampleScalars(scalars, linearSampler, source));
}
