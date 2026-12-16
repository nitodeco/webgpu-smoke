struct Level {
  invCellSizeSquared: vec3f,
}

// Boundaries: the floor is a closed wall (zero normal pressure gradient), every other face is
// open with p = 0 on the face itself, so the ghost cell mirrors -p.
fn boundarySign(cell: vec3i, size: vec3i) -> f32 {
  let isOutsideLow = cell < vec3i(0);
  let isOutsideHigh = cell >= size;
  let flips = i32(isOutsideLow.x || isOutsideHigh.x) + i32(isOutsideHigh.y) + i32(isOutsideLow.z || isOutsideHigh.z);
  return select(1.0, -1.0, (flips & 1) == 1);
}

fn isWallFace(texel: vec3u, component: u32) -> bool {
  return component == 1u && texel.y == 0u;
}
