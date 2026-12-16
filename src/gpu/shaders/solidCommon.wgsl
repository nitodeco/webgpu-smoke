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

fn getSolidFace(solid: texture_3d<f32>, texel: vec3i, component: u32, size: vec3i) -> SolidFace {
  let cellPos = texel;
  let cellNeg = texel - axis(component);
  let hasPos = isInside(cellPos, size);
  let hasNeg = isInside(cellNeg, size);
  let samplePos = select(vec4f(0.0), textureLoad(solid, clamp(cellPos, vec3i(0), size - 1), 0), hasPos);
  let sampleNeg = select(vec4f(0.0), textureLoad(solid, clamp(cellNeg, vec3i(0), size - 1), 0), hasNeg);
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

fn traceSolid(
  centered: texture_3d<f32>,
  solid: texture_3d<f32>,
  linearSampler: sampler,
  start: vec3f,
  dt: f32,
  size: vec3i,
) -> SolidTrace {
  let target = trace(centered, linearSampler, start, dt);
  let delta = target - start;
  let stepCount = clamp(u32(ceil(length(delta) * 2.0)), 1u, MAX_SOLID_TRACE_STEPS);
  for (var step = 1u; step <= stepCount; step++) {
    let candidate = start + delta * (f32(step) / f32(stepCount));
    let cell = vec3i(round(candidate));
    if (isSolidCell(solid, cell, size)) {
      return SolidTrace(vec3f(cell), true);
    }
  }
  return SolidTrace(target, false);
}
