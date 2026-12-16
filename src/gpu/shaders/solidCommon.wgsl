const SOLID_MASK_THRESHOLD = 0.5;
const MAX_SOLID_TRACE_STEPS = 32u;

struct SolidFace {
  isSolid: bool,
  velocity: f32,
}

struct SolidTrace {
  position: vec3f,
  hitSolid: bool,
}

fn isSolidCell(solid: texture_3d<f32>, cell: vec3i, size: vec3i) -> bool {
  if (!isInside(cell, size)) {
    return false;
  }
  return textureLoad(solid, cell, 0).w > SOLID_MASK_THRESHOLD;
}

fn loadSolidSample(solid: texture_3d<f32>, cell: vec3i, size: vec3i) -> vec4f {
  if (!isInside(cell, size)) {
    return vec4f(0.0);
  }
  return textureLoad(solid, cell, 0);
}

fn getSolidFaceWithPos(
  solid: texture_3d<f32>,
  texel: vec3i,
  component: u32,
  size: vec3i,
  samplePos: vec4f,
) -> SolidFace {
  let sampleNeg = loadSolidSample(solid, texel - axis(component), size);
  let isSolidPos = samplePos.w > SOLID_MASK_THRESHOLD;
  let isSolidNeg = sampleNeg.w > SOLID_MASK_THRESHOLD;
  if (isSolidPos && isSolidNeg) {
    return SolidFace(true, 0.5 * (samplePos[component] + sampleNeg[component]));
  }
  if (isSolidPos) {
    return SolidFace(true, samplePos[component]);
  }
  if (isSolidNeg) {
    return SolidFace(true, sampleNeg[component]);
  }
  return SolidFace(false, 0.0);
}

fn getSolidFace(solid: texture_3d<f32>, texel: vec3i, component: u32, size: vec3i) -> SolidFace {
  return getSolidFaceWithPos(solid, texel, component, size, loadSolidSample(solid, texel, size));
}

fn traceSolid(
  centered: texture_3d<f32>,
  solid: texture_3d<f32>,
  linearSampler: sampler,
  start: vec3f,
  dt: f32,
  size: vec3i,
) -> SolidTrace {
  let traced = trace(centered, linearSampler, start, dt);
  let delta = traced - start;
  let stepCount = clamp(u32(ceil(length(delta) * 2.0)), 1u, MAX_SOLID_TRACE_STEPS);
  let invStepCount = 1.0 / f32(stepCount);
  // Callers exclude solid starting cells, so deduplicating against the start cell also skips
  // redundant solid lookups on short traces that stay within the same cell.
  var prevCell = vec3i(round(start));
  for (var step = 1u; step <= stepCount; step++) {
    let candidate = start + delta * (f32(step) * invStepCount);
    let cell = vec3i(round(candidate));
    if (all(cell == prevCell)) {
      continue;
    }
    prevCell = cell;
    if (isSolidCell(solid, cell, size)) {
      return SolidTrace(vec3f(cell), true);
    }
  }
  return SolidTrace(traced, false);
}
