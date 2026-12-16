@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var scalars: texture_3d<f32>;
@group(0) @binding(2) var centered: texture_3d<f32>;
@group(0) @binding(3) var linearSampler: sampler;
@group(0) @binding(4) var output: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var solid: texture_3d<f32>;

@compute @workgroup_size(WORKGROUP_SIZE, WORKGROUP_SIZE, WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(output);
  if (any(id >= size)) {
    return;
  }

  let sizeInt = vec3i(size);
  if (isSolidCell(solid, vec3i(id), sizeInt)) {
    textureStore(output, id, vec4f(0.0));
    return;
  }

  let source = traceSolid(centered, solid, linearSampler, vec3f(id), params.dt, sizeInt).position;
  textureStore(output, id, sampleScalars(scalars, linearSampler, source));
}
