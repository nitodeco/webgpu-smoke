struct Level {
  cellSizeSquared: f32,
}

// Boundaries: the floor (y = 0) is a closed wall (zero normal pressure gradient), every
// other face is open with p = 0 on the face itself, so the ghost cell mirrors -p.
fn boundarySign(cell: vec3i, size: vec3i) -> f32 {
  let isOutsideLow = cell < vec3i(0);
  let isOutsideHigh = cell >= size;
  let flips = i32(isOutsideLow.x || isOutsideHigh.x) + i32(isOutsideHigh.y) + i32(isOutsideLow.z || isOutsideHigh.z);
  return select(1.0, -1.0, (flips & 1) == 1);
}

// Sum of in-domain neighbours and the matching diagonal of the 7-point Laplacian.
fn gatherNeighbors(cell: vec3i, size: vec3i) -> vec2f {
  var sum = 0.0;
  var diagonal = 0.0;
  for (var index = 0u; index < 3u; index++) {
    for (var side = -1; side <= 1; side += 2) {
      let neighbor = cell + axis(index) * side;
      if (isInside(neighbor, size)) {
        sum += textureLoad(pressure, neighbor).x;
        diagonal += 1.0;
      } else if (index != 1u || side != -1) {
        diagonal += 2.0;
      }
    }
  }
  return vec2f(sum, diagonal);
}
