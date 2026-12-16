struct Level {
  invCellSizeSquared: vec3f,
}

const WIND_INFLOW_EPSILON = 1.0e-3;

fn isWallFace(texel: vec3u, component: u32) -> bool {
  return component == 1u && texel.y == 0u;
}

fn isInflowFace(texel: vec3u, component: u32, size: vec3u, wind: vec3f) -> bool {
  if (component == 0u) {
    return (texel.x == 0u && wind.x > WIND_INFLOW_EPSILON)
      || (texel.x == size.x && wind.x < -WIND_INFLOW_EPSILON);
  }
  if (component == 2u) {
    return (texel.z == 0u && wind.z > WIND_INFLOW_EPSILON)
      || (texel.z == size.z && wind.z < -WIND_INFLOW_EPSILON);
  }
  return false;
}

fn isNeumannSide(axisIndex: u32, side: i32, wind: vec3f) -> bool {
  if (axisIndex == 1u) {
    return side == -1;
  }
  if (axisIndex == 0u) {
    return (side == -1 && wind.x > WIND_INFLOW_EPSILON)
      || (side == 1 && wind.x < -WIND_INFLOW_EPSILON);
  }
  return (side == -1 && wind.z > WIND_INFLOW_EPSILON)
    || (side == 1 && wind.z < -WIND_INFLOW_EPSILON);
}

// Boundaries: the floor and upwind inflow faces are closed/Neumann (zero normal pressure
// gradient); every other open face has p = 0 on the face itself, so the ghost cell mirrors -p.
fn boundarySign(cell: vec3i, size: vec3i, wind: vec3f) -> f32 {
  let isDirichletLowX = cell.x < 0 && !isNeumannSide(0u, -1, wind);
  let isDirichletHighX = cell.x >= size.x && !isNeumannSide(0u, 1, wind);
  let isDirichletHighY = cell.y >= size.y;
  let isDirichletLowZ = cell.z < 0 && !isNeumannSide(2u, -1, wind);
  let isDirichletHighZ = cell.z >= size.z && !isNeumannSide(2u, 1, wind);
  let flips = i32(isDirichletLowX || isDirichletHighX)
    + i32(isDirichletHighY)
    + i32(isDirichletLowZ || isDirichletHighZ);
  return select(1.0, -1.0, (flips & 1) == 1);
}
