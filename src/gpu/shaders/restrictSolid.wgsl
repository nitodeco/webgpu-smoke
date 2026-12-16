@group(0) @binding(0) var fineSolid: texture_3d<f32>;
@group(0) @binding(1) var coarseSolid: texture_storage_3d<rgba8unorm, write>;

const COARSE_SOLID_MAJORITY = 4u;

@compute @workgroup_size(WORKGROUP_SIZE, WORKGROUP_SIZE, WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id >= textureDimensions(coarseSolid))) {
    return;
  }

  let fineSize = vec3i(textureDimensions(fineSolid));
  var solidCount = 0u;
  for (var child = 0; child < 8; child++) {
    let cell = vec3i(id) * 2 + vec3i(child & 1, (child >> 1u) & 1, child >> 2u);
    if (isSolidCell(fineSolid, cell, fineSize)) {
      solidCount += 1u;
    }
  }
  textureStore(coarseSolid, id, vec4f(0.0, 0.0, 0.0, select(0.0, 1.0, solidCount >= COARSE_SOLID_MAJORITY)));
}
