// Velocity lives on a staggered (MAC) grid stored in one texture of size (n + 1):
// texel (i, j, k).x is the x-face at (i - 1/2, j, k), .y the y-face at (i, j - 1/2, k), and so on.
fn isFace(texel: vec3u, component: u32, size: vec3u) -> bool {
  return all(texel < size + vec3u(axis(component)));
}

fn facePosition(texel: vec3u, component: u32) -> vec3f {
  return vec3f(texel) - 0.5 * vec3f(axis(component));
}

fn faceMaxIndex(domainSize: vec3i, component: u32) -> vec3i {
  return domainSize - 1 + axis(component);
}

fn sampleFace(
  field: texture_3d<f32>,
  linearSampler: sampler,
  position: vec3f,
  component: u32,
  ambientVelocity: vec3f,
) -> f32 {
  let size = vec3f(textureDimensions(field));
  let domainSize = size - 1.0;
  if (!isInOpenDomain(position, domainSize)) {
    return ambientVelocity[component];
  }

  let maxTexel = vec3f(faceMaxIndex(vec3i(domainSize), component));
  let texelPosition = clamp(position + 0.5 * vec3f(axis(component)), vec3f(0.0), maxTexel);
  let coordinate = (texelPosition + 0.5) / size;
  return textureSampleLevel(field, linearSampler, coordinate, 0.0)[component];
}

fn faceCornerRange(field: texture_3d<f32>, texel: vec3f, domainSize: vec3i, component: u32) -> vec2f {
  let maxIndex = faceMaxIndex(domainSize, component);
  let base = vec3i(floor(texel));
  var low = 3.0e38;
  var high = -3.0e38;
  for (var corner = 0; corner < 8; corner++) {
    let offset = vec3i(corner & 1, (corner >> 1u) & 1, corner >> 2u);
    let value = textureLoad(field, clamp(base + offset, vec3i(0), maxIndex), 0)[component];
    low = min(low, value);
    high = max(high, value);
  }
  return vec2f(low, high);
}
