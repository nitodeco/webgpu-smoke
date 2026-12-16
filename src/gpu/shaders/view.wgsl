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
}

const LIGHT_STEP_IN_CELLS = 1.5;
const MAX_OPTICAL_DEPTH = 8.0;
const SKY_DIRECTION = vec3f(0.0, 1.0, 0.0);
