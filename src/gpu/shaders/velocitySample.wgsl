// Velocity lives on a staggered (MAC) grid stored in one texture of size (n + 1):
// texel (i, j, k).x is the x-face at (i - 1/2, j, k), .y the y-face at (i, j - 1/2, k), and so on.
fn isFace(texel: vec3u, component: u32, size: vec3u) -> bool {
  return all(texel < size + vec3u(axis(component)));
}

fn facePosition(texel: vec3u, component: u32) -> vec3f {
  return vec3f(texel) - 0.5 * vec3f(axis(component));
}

// Open boundaries are the four sides and ceiling; the floor (y < -0.5) is a closed wall.
fn isInOpenDomain(position: vec3f, size: vec3f) -> bool {
  return position.x >= -0.5
    && position.x <= size.x - 0.5
    && position.y <= size.y - 0.5
    && position.z >= -0.5
    && position.z <= size.z - 0.5;
}

fn sampleFace(field: texture_3d<f32>, linearSampler: sampler, position: vec3f, component: u32) -> f32 {
  let size = vec3f(textureDimensions(field));
  let domainSize = size - 1.0;
  let coordinate = (position + 0.5 + 0.5 * vec3f(axis(component))) / size;
  let value = textureSampleLevel(field, linearSampler, coordinate, 0.0)[component];
  return select(0.0, value, isInOpenDomain(position, domainSize));
}
