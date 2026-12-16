export const AUTO_RESOLUTION = "auto";
export const RESOLUTIONS = [AUTO_RESOLUTION, 48, 64, 96, 128, 192] as const;

export type Resolution = (typeof RESOLUTIONS)[number];

export type Settings = {
  resolution: Resolution;
  isPaused: boolean;
  pressureCycles: number;
  timeScale: number;
  vorticity: number;
  buoyancy: number;
  densityWeight: number;
  densityDecay: number;
  cooling: number;
  windSpeed: number;
  windAzimuth: number;
  windGustiness: number;
  emitterRadius: number;
  emitterSpeed: number;
  emitterTemperature: number;
  extinction: number;
  glow: number;
  lightIntensity: number;
  lightAzimuth: number;
  lightElevation: number;
  stepSize: number;
  renderScale: number;
};

export type NumericSetting = {
  [Key in keyof Settings]: Settings[Key] extends number ? Key : never;
}[keyof Settings];

export type SliderDefinition = {
  key: Exclude<NumericSetting, "resolution">;
  label: string;
  min: number;
  max: number;
  step: number;
};

export const DEFAULT_SETTINGS: Settings = {
  resolution: AUTO_RESOLUTION,
  isPaused: false,
  pressureCycles: 3,
  timeScale: 1,
  vorticity: 10,
  buoyancy: 2,
  densityWeight: 0.05,
  densityDecay: 0.25,
  cooling: 0.25,
  windSpeed: 0,
  windAzimuth: 0,
  windGustiness: 0.25,
  emitterRadius: 0.07,
  emitterSpeed: 0.35,
  emitterTemperature: 1,
  extinction: 45,
  glow: 4,
  lightIntensity: 11,
  lightAzimuth: 30,
  lightElevation: 45,
  stepSize: 0.6,
  renderScale: 1,
};

export const SLIDER_GROUPS: ReadonlyArray<{ title: string; sliders: SliderDefinition[] }> = [
  {
    title: "Simulation",
    sliders: [
      { key: "timeScale", label: "Time scale", min: 0.1, max: 2, step: 0.05 },
      { key: "pressureCycles", label: "Multigrid V-cycles", min: 1, max: 6, step: 1 },
      { key: "vorticity", label: "Vorticity confinement", min: 0, max: 40, step: 0.5 },
      { key: "buoyancy", label: "Buoyancy", min: 0, max: 5, step: 0.05 },
      { key: "densityWeight", label: "Smoke weight", min: 0, max: 2, step: 0.05 },
      { key: "densityDecay", label: "Smoke dissipation", min: 0, max: 1, step: 0.01 },
      { key: "cooling", label: "Cooling", min: 0, max: 4, step: 0.05 },
    ],
  },
  {
    title: "Wind",
    sliders: [
      { key: "windSpeed", label: "Wind speed", min: 0, max: 2, step: 0.05 },
      { key: "windAzimuth", label: "Wind direction", min: -180, max: 180, step: 1 },
      { key: "windGustiness", label: "Gustiness", min: 0, max: 1, step: 0.05 },
    ],
  },
  {
    title: "Emitter",
    sliders: [
      { key: "emitterRadius", label: "Radius", min: 0.02, max: 0.25, step: 0.005 },
      { key: "emitterSpeed", label: "Speed", min: 0, max: 1.5, step: 0.01 },
      { key: "emitterTemperature", label: "Temperature", min: 0, max: 2, step: 0.05 },
    ],
  },
  {
    title: "Rendering",
    sliders: [
      { key: "extinction", label: "Density", min: 1, max: 200, step: 1 },
      { key: "glow", label: "Glow", min: 0, max: 20, step: 0.1 },
      { key: "lightIntensity", label: "Light", min: 0, max: 30, step: 0.1 },
      { key: "lightAzimuth", label: "Light azimuth", min: -180, max: 180, step: 1 },
      { key: "lightElevation", label: "Light elevation", min: -10, max: 90, step: 1 },
      { key: "stepSize", label: "Ray step (cells)", min: 0.25, max: 2, step: 0.05 },
      { key: "renderScale", label: "Render scale", min: 0.25, max: 2, step: 0.05 },
    ],
  },
];
