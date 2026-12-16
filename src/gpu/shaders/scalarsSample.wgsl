fn isInDomain(position: vec3f, size: vec3f) -> bool {
  return all(position >= vec3f(-0.5)) && all(position <= size - 0.5);
}

fn sampleScalars(field: texture_3d<f32>, linearSampler: sampler, position: vec3f) -> vec4f {
  let size = vec3f(textureDimensions(field));
  let value = textureSampleLevel(field, linearSampler, (position + 0.5) / size, 0.0);
  return select(vec4f(0.0), value, isInDomain(position, size));
}
