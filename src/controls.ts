import { SLIDER_GROUPS, type SliderDefinition } from "./settings";

const ESSENTIAL_KEYS: ReadonlySet<SliderDefinition["key"]> = new Set([
  "buoyancy",
  "vorticity",
  "windSpeed",
  "emitterSpeed",
  "extinction",
]);

const ALL_SLIDERS = SLIDER_GROUPS.flatMap((group) => group.sliders);

export const ESSENTIAL_SLIDERS = ALL_SLIDERS.filter((slider) => ESSENTIAL_KEYS.has(slider.key));

export const ADVANCED_GROUPS = SLIDER_GROUPS.map((group) => ({
  title: group.title,
  sliders: group.sliders.filter((slider) => !ESSENTIAL_KEYS.has(slider.key)),
})).filter((group) => group.sliders.length > 0);
