export const MIN_AUTO_RESOLUTION = 32;
export const MAX_AUTO_RESOLUTION = 256;
export const AUTO_RESOLUTION_STEP = 16;
export const INITIAL_AUTO_RESOLUTION = 64;

export const TARGET_FRAME_TIME_IN_MS = 28;
export const SHRINK_THRESHOLD_IN_MS = 31;
export const GROW_THRESHOLD_IN_MS = 20;
export const SMOOTHING_ALPHA = 0.15;
export const SHRINK_SUSTAIN_IN_MS = 750;
export const GROW_SUSTAIN_IN_MS = 2_000;
export const SHRINK_COOLDOWN_IN_MS = 1_500;
export const GROW_COOLDOWN_IN_MS = 3_000;
export const MAX_GROW_COOLDOWN_IN_MS = 30_000;
export const GROW_BACKOFF_FACTOR = 2;
export const MIN_SAMPLES_FOR_CHANGE = 6;
export const MAX_GROW_STEP = 32;

const MIN_VALID_SAMPLE_IN_MS = 0.1;
const MAX_VALID_SAMPLE_IN_MS = 250;

type ControllerState = {
  maybeSmoothedInMs: number | undefined;
  maybeShrinkWindowStartInMs: number | undefined;
  shrinkSampleCount: number;
  maybeGrowWindowStartInMs: number | undefined;
  growSampleCount: number;
  cooldownUntilInMs: number;
  growCooldownUntilInMs: number;
  growCooldownInMs: number;
  wasLastChangeGrow: boolean;
};

export type AutoResolutionController = {
  recordSample: (frameTimeInMs: number, timestampInMs: number, currentResolution: number) => number;
  reset: (cooldownInMs?: number, timestampInMs?: number) => void;
};

const quantizeResolution = (resolution: number): number =>
  Math.floor(resolution / AUTO_RESOLUTION_STEP) * AUTO_RESOLUTION_STEP;

const clampResolution = (resolution: number): number =>
  Math.min(MAX_AUTO_RESOLUTION, Math.max(MIN_AUTO_RESOLUTION, resolution));

const getEstimatedResolution = (currentResolution: number, frameTimeInMs: number): number =>
  currentResolution * Math.cbrt(TARGET_FRAME_TIME_IN_MS / frameTimeInMs);

const getShrinkTarget = (currentResolution: number, smoothedInMs: number): number => {
  const estimated = quantizeResolution(getEstimatedResolution(currentResolution, smoothedInMs));
  const maxAllowed = currentResolution - AUTO_RESOLUTION_STEP;

  return clampResolution(Math.min(estimated, maxAllowed));
};

const getGrowTarget = (currentResolution: number, smoothedInMs: number): number => {
  const estimated = quantizeResolution(getEstimatedResolution(currentResolution, smoothedInMs));
  const maxAllowed = currentResolution + MAX_GROW_STEP;

  return clampResolution(Math.min(estimated, maxAllowed));
};

const clearWindows = (controllerState: ControllerState) => {
  controllerState.maybeShrinkWindowStartInMs = undefined;
  controllerState.shrinkSampleCount = 0;
  controllerState.maybeGrowWindowStartInMs = undefined;
  controllerState.growSampleCount = 0;
};

const resetControllerState = (
  controllerState: ControllerState,
  cooldownInMs: number,
  timestampInMs: number,
) => {
  controllerState.maybeSmoothedInMs = undefined;
  clearWindows(controllerState);
  controllerState.cooldownUntilInMs = timestampInMs + cooldownInMs;
};

export const createAutoResolutionController = (): AutoResolutionController => {
  const controllerState: ControllerState = {
    maybeSmoothedInMs: undefined,
    maybeShrinkWindowStartInMs: undefined,
    shrinkSampleCount: 0,
    maybeGrowWindowStartInMs: undefined,
    growSampleCount: 0,
    cooldownUntilInMs: 0,
    growCooldownUntilInMs: 0,
    growCooldownInMs: GROW_COOLDOWN_IN_MS,
    wasLastChangeGrow: false,
  };

  return {
    recordSample: (frameTimeInMs, timestampInMs, currentResolution) => {
      if (timestampInMs < controllerState.cooldownUntilInMs) {
        return currentResolution;
      }

      const sampleInMs = Math.min(
        MAX_VALID_SAMPLE_IN_MS,
        Math.max(MIN_VALID_SAMPLE_IN_MS, frameTimeInMs),
      );
      const smoothedInMs =
        controllerState.maybeSmoothedInMs === undefined
          ? sampleInMs
          : controllerState.maybeSmoothedInMs +
            SMOOTHING_ALPHA * (sampleInMs - controllerState.maybeSmoothedInMs);
      controllerState.maybeSmoothedInMs = smoothedInMs;

      if (smoothedInMs > SHRINK_THRESHOLD_IN_MS) {
        controllerState.maybeGrowWindowStartInMs = undefined;
        controllerState.growSampleCount = 0;
        const shrinkStartInMs = controllerState.maybeShrinkWindowStartInMs ?? timestampInMs;
        controllerState.maybeShrinkWindowStartInMs = shrinkStartInMs;
        controllerState.shrinkSampleCount += 1;

        if (
          timestampInMs - shrinkStartInMs >= SHRINK_SUSTAIN_IN_MS &&
          controllerState.shrinkSampleCount >= MIN_SAMPLES_FOR_CHANGE
        ) {
          const target = getShrinkTarget(currentResolution, smoothedInMs);

          if (target < currentResolution) {
            const nextGrowCooldownInMs = controllerState.wasLastChangeGrow
              ? Math.min(
                  MAX_GROW_COOLDOWN_IN_MS,
                  controllerState.growCooldownInMs * GROW_BACKOFF_FACTOR,
                )
              : GROW_COOLDOWN_IN_MS;
            controllerState.growCooldownInMs = nextGrowCooldownInMs;
            controllerState.growCooldownUntilInMs = timestampInMs + nextGrowCooldownInMs;
            controllerState.wasLastChangeGrow = false;
            resetControllerState(controllerState, SHRINK_COOLDOWN_IN_MS, timestampInMs);

            return target;
          }
        }

        return currentResolution;
      }

      if (smoothedInMs < GROW_THRESHOLD_IN_MS) {
        controllerState.maybeShrinkWindowStartInMs = undefined;
        controllerState.shrinkSampleCount = 0;

        if (timestampInMs < controllerState.growCooldownUntilInMs) {
          controllerState.maybeGrowWindowStartInMs = undefined;
          controllerState.growSampleCount = 0;

          return currentResolution;
        }

        const growStartInMs = controllerState.maybeGrowWindowStartInMs ?? timestampInMs;
        controllerState.maybeGrowWindowStartInMs = growStartInMs;
        controllerState.growSampleCount += 1;

        if (
          timestampInMs - growStartInMs >= GROW_SUSTAIN_IN_MS &&
          controllerState.growSampleCount >= MIN_SAMPLES_FOR_CHANGE
        ) {
          const target = getGrowTarget(currentResolution, smoothedInMs);

          if (target > currentResolution) {
            controllerState.wasLastChangeGrow = true;
            controllerState.growCooldownUntilInMs =
              timestampInMs + controllerState.growCooldownInMs;
            resetControllerState(controllerState, controllerState.growCooldownInMs, timestampInMs);

            return target;
          }
        }

        return currentResolution;
      }

      clearWindows(controllerState);

      return currentResolution;
    },
    reset: (cooldownInMs = 0, timestampInMs = 0) => {
      controllerState.growCooldownInMs = GROW_COOLDOWN_IN_MS;
      controllerState.growCooldownUntilInMs = timestampInMs + cooldownInMs;
      controllerState.wasLastChangeGrow = false;
      resetControllerState(controllerState, cooldownInMs, timestampInMs);
    },
  };
};
