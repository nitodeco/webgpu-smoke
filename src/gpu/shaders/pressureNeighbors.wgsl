// Sum of in-domain neighbours and the matching diagonal of the 7-point Laplacian.
fn gatherNeighbors(cell: vec3i, size: vec3i) -> vec2f {
  var sum = 0.0;
  var diagonal = 0.0;
  for (var index = 0u; index < 3u; index++) {
    for (var side = -1; side <= 1; side += 2) {
      let neighbor = cell + axis(index) * side;
      if (isInside(neighbor, size)) {
        if (!isSolidCell(solid, neighbor, size)) {
          sum += textureLoad(pressure, neighbor).x;
          diagonal += 1.0;
        }
      } else if (index != 1u || side != -1) {
        diagonal += 2.0;
      }
    }
  }
  return vec2f(sum, diagonal);
}
