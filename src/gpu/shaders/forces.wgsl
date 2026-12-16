@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var curl: texture_3d<f32>;
@group(0) @binding(2) var scalars: texture_3d<f32>;
@group(0) @binding(3) var forces: texture_storage_3d<rgba16float, write>;

const MIN_CONFINEMENT_FADE_IN_CELLS = 2.0;
const CONFINEMENT_FADE_FRACTION = 0.06;
const CONFINEMENT_RADIAL_START = 0.74;
const CONFINEMENT_RADIAL_END = 1.0;
const CONFINEMENT_SMOKE_SCALE = 8.0;
const CONFINEMENT_CURL_RATIO = 0.25;
const MAX_CONFINEMENT_RATE = 4.0;

fn magnitude(cell: vec3i, size: vec3i) -> f32 {
  return textureLoad(curl, clamp(cell, vec3i(0), size - 1), 0).w;
}

@compute @workgroup_size(WORKGROUP_SIZE, WORKGROUP_SIZE, WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec3i(textureDimensions(forces));
  let cell = vec3i(id);
  if (!isInside(cell, size)) {
    return;
  }

  let gradient = 0.5 * vec3f(
    magnitude(cell + axis(0u), size) - magnitude(cell - axis(0u), size),
    magnitude(cell + axis(1u), size) - magnitude(cell - axis(1u), size),
    magnitude(cell + axis(2u), size) - magnitude(cell - axis(2u), size),
  );
  let normal = gradient / (length(gradient) + 1.0e-5);
  let minDimension = f32(min(size.x, min(size.y, size.z)));
  let fadeWidth = max(MIN_CONFINEMENT_FADE_IN_CELLS, minDimension * CONFINEMENT_FADE_FRACTION);
  let uv = (vec3f(cell) + 0.5) / vec3f(size);
  let radial = length((uv.xz - 0.5) * 2.0);
  let radialFade = 1.0 - smoothstep(CONFINEMENT_RADIAL_START, CONFINEMENT_RADIAL_END, radial);
  let verticalDistance = f32(min(cell.y, size.y - 1 - cell.y));
  let verticalFade = saturate(verticalDistance / fadeWidth);
  let boundaryFade = radialFade * verticalFade;
  let smoke = textureLoad(scalars, cell, 0);
  let smokeFade = saturate((smoke.x + smoke.y) * CONFINEMENT_SMOKE_SCALE);
  let vorticitySample = textureLoad(curl, cell, 0);
  let speedScale = characteristicSpeed(params, params.cellsPerUnit);
  let curlReference = max(CONFINEMENT_CURL_RATIO * speedScale, 1.0);
  let curlRatio = vorticitySample.w / curlReference;
  // Attenuate confinement on grid-scale spikes and softly cap total acceleration.
  let curlFade = 1.0 / (1.0 + curlRatio * curlRatio);
  let rawConfinement = params.vorticity * boundaryFade * smokeFade * curlFade * cross(normal, vorticitySample.xyz);
  let rawMagnitude = length(rawConfinement);
  let maxAcceleration = MAX_CONFINEMENT_RATE * speedScale;
  let confinement = rawConfinement * (maxAcceleration / (maxAcceleration + rawMagnitude));
  let lift = params.buoyancy * (smoke.y - params.densityWeight * smoke.x);
  textureStore(forces, cell, vec4f(sanitizeVec3(confinement + vec3f(0.0, lift, 0.0), MAX_HALF_FLOAT), 0.0));
}
