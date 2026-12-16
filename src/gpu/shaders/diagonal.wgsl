@group(0) @binding(0) var<uniform> level: Level;
@group(0) @binding(1) var pressure: texture_storage_3d<r32float, write>;
@group(0) @binding(2) var diagonal: texture_storage_3d<r32float, write>;
@group(0) @binding(3) var solid: texture_3d<f32>;
@group(0) @binding(4) var<uniform> params: Params;

fn faceWeight(neighbor: vec3i, size: vec3i, component: u32, side: i32) -> f32 {
  if (!isInside(neighbor, size)) {
    return select(2.0, 0.0, isNeumannSide(component, side, params.windVelocity));
  }
  return select(1.0, 0.0, params.hasObstacles != 0u && isSolidCell(solid, neighbor, size));
}

@compute @workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec3i(textureDimensions(diagonal));
  let cell = vec3i(id);
  if (!isInside(cell, size)) {
    return;
  }
  var coefficient = 0.0;
  if (params.hasObstacles == 0u || !isSolidCell(solid, cell, size)) {
    for (var component = 0u; component < 3u; component++) {
      let offset = axis(component);
      let weights = faceWeight(cell - offset, size, component, -1)
        + faceWeight(cell + offset, size, component, 1);
      coefficient += weights * level.invCellSizeSquared[component];
    }
  }
  if (coefficient == 0.0) {
    textureStore(pressure, cell, vec4f(0.0));
  }
  textureStore(diagonal, cell, vec4f(coefficient));
}
