struct View {
  cameraPosition: vec3f,
  extinction: f32,
  cameraRight: vec3f,
  glow: f32,
  cameraUp: vec3f,
  tanHalfFov: f32,
  cameraForward: vec3f,
  stepSize: f32,
  lightDirection: vec3f,
  lightIntensity: f32,
  boxExtent: vec3f,
  noiseOffset: f32,
  resolution: vec2f,
  boxCenterY: f32,
  _pad0: f32,
}

const LIGHT_STEP_IN_CELLS = 1.5;
const MAX_OPTICAL_DEPTH = 8.0;
const SKY_DIRECTION = vec3f(0.0, 1.0, 0.0);
const TOP_FADE_FRACTION = 0.22;
const RADIAL_FADE_START = 0.76;
const RADIAL_FADE_END = 1.0;
const DOME_DROP_FRACTION = 0.1;

fn boundaryFade(uv: vec3f) -> f32 {
  let radial = length((uv.xz - 0.5) * 2.0);
  let radialFade = 1.0 - smoothstep(RADIAL_FADE_START, RADIAL_FADE_END, radial);
  let domeTop = 1.0 - DOME_DROP_FRACTION * min(radial * radial, 1.0);
  let topFade = smoothstep(0.0, TOP_FADE_FRACTION, domeTop - uv.y);
  return topFade * radialFade;
}

fn opticalDensity(smoke: vec4f) -> f32 {
  let phase = smoke.zw / max(smoke.x, 0.004);
  let folds = sin(phase * vec2f(13.0, 19.0));
  let variation = 1.0 + dot(folds, vec2f(0.48, 0.32));
  return smoke.x * mix(0.35, 1.0, smoothstep(0.0, 0.06, smoke.x)) * variation;
}
