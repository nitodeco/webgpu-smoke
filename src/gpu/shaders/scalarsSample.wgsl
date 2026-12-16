// Open boundaries are the four sides and ceiling; the floor (y < -0.5) is a closed wall.
fn isInOpenDomain(position: vec3f, size: vec3f) -> bool {
  return position.x >= -0.5
    && position.x <= size.x - 0.5
    && position.y <= size.y - 0.5
    && position.z >= -0.5
    && position.z <= size.z - 0.5;
}

fn sampleScalars(field: texture_3d<f32>, linearSampler: sampler, position: vec3f) -> vec4f {
  let size = vec3f(textureDimensions(field));
  let value = textureSampleLevel(field, linearSampler, (position + 0.5) / size, 0.0);
  return select(vec4f(0.0), value, isInOpenDomain(position, size));
}
