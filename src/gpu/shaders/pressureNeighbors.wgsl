// Sum of in-domain neighbours and the matching diagonal of the 7-point Laplacian, scaled by 1 / h^2.
fn gatherNeighbors(cell: vec3i, size: vec3i, wind: vec3f) -> vec2f {
  var sum = 0.0;
  var diagonal = 0.0;
  for (var index = 0u; index < 3u; index++) {
    let weight = level.invCellSizeSquared[index];
    for (var side = -1; side <= 1; side += 2) {
      let neighbor = cell + axis(index) * side;
      if (isInside(neighbor, size)) {
        if (!isSolidCell(solid, neighbor, size)) {
          sum += textureLoad(pressure, neighbor).x * weight;
          diagonal += weight;
        }
      } else if (!isNeumannSide(index, side, wind)) {
        diagonal += 2.0 * weight;
      }
    }
  }
  return vec2f(sum, diagonal);
}
