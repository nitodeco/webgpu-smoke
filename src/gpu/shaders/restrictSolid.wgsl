@group(0) @binding(0) var fineSolid: texture_3d<f32>;
@group(0) @binding(1) var coarseSolid: texture_storage_3d<rgba8unorm, write>;

@compute @workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let coarseSize = textureDimensions(coarseSolid);
  if (any(id >= coarseSize)) {
    return;
  }

  let fineSize = vec3i(textureDimensions(fineSolid));
  let ratio = vec3f(fineSize) / vec3f(coarseSize);
  let start = vec3f(id) * ratio;
  let end = vec3f(id + vec3u(1u)) * ratio;
  let low = vec3i(floor(start));
  let high = min(vec3i(ceil(end)) - vec3i(1), fineSize - vec3i(1));
  var solidVolume = 0.0;
  for (var z = low.z; z <= high.z; z++) {
    let wz = max(min(f32(z + 1), end.z) - max(f32(z), start.z), 0.0);
    for (var y = low.y; y <= high.y; y++) {
      let wy = max(min(f32(y + 1), end.y) - max(f32(y), start.y), 0.0);
      for (var x = low.x; x <= high.x; x++) {
        let wx = max(min(f32(x + 1), end.x) - max(f32(x), start.x), 0.0);
        if (isSolidCell(fineSolid, vec3i(x, y, z), fineSize)) {
          solidVolume += wx * wy * wz;
        }
      }
    }
  }
  let coarseVolume = ratio.x * ratio.y * ratio.z;
  let isMajoritySolid = solidVolume >= 0.5 * coarseVolume;
  textureStore(coarseSolid, id, vec4f(0.0, 0.0, 0.0, select(0.0, 1.0, isMajoritySolid)));
}
