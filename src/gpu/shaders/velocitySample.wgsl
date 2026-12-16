// Velocity lives on a staggered (MAC) grid stored in one texture of size (n + 1):
// texel (i, j, k).x is the x-face at (i - 1/2, j, k), .y the y-face at (i, j - 1/2, k), and so on.
fn isFace(texel: vec3u, component: u32, size: vec3u) -> bool {
  return all(texel < size + vec3u(axis(component)));
}

fn facePosition(texel: vec3u, component: u32) -> vec3f {
  return vec3f(texel) - 0.5 * vec3f(axis(component));
}

fn sampleFace(field: texture_3d<f32>, linearSampler: sampler, position: vec3f, component: u32) -> f32 {
  let size = vec3f(textureDimensions(field));
  let coordinate = (position + 0.5 + 0.5 * vec3f(axis(component))) / size;
  return textureSampleLevel(field, linearSampler, coordinate, 0.0)[component];
}
