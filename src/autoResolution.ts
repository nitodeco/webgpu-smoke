export const MIN_AUTO_RESOLUTION = 48;
export const MAX_AUTO_RESOLUTION = 192;
export const AUTO_RESOLUTION_STEP = 1;
export const INITIAL_AUTO_RESOLUTION = 96;

export const TARGET_FRAME_TIME_IN_MS = 13.5;
export const SHRINK_THRESHOLD_IN_MS = 15;
export const GROW_THRESHOLD_IN_MS = 12;
export const SMOOTHING_ALPHA = 0.15;
export const SHRINK_SUSTAIN_IN_MS = 750;
export const GROW_SUSTAIN_IN_MS = 1_500;
export const SHRINK_COOLDOWN_IN_MS = 1_500;
export const GROW_COOLDOWN_IN_MS = 2_000;
export const MAX_GROW_COOLDOWN_IN_MS = 30_000;
export const GROW_BACKOFF_FACTOR = 2;
export const MIN_SAMPLES_FOR_CHANGE = 6;
export const MAX_GROW_STEP = 24;
export const GROW_DAMPING = 0.6;
export const DEFAULT_FIXED_OVERHEAD_IN_MS = 3;
export const MAX_FIXED_OVERHEAD_IN_MS = 10;
export const FIXED_OVERHEAD_BLEND = 0.25;

const GRID_ALIGNMENT = 4;
const MIN_VALID_SAMPLE_IN_MS = 0.1;
const MAX_VALID_SAMPLE_IN_MS = 120;
const MIN_VARIABLE_TIME_IN_MS = 1;
const MAX_FIXED_OVERHEAD_RATIO = 0.45;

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
  fixedOverheadInMs: number;
  maybeLastSampledResolution: number | undefined;
  maybeLastSampledTimeInMs: number | undefined;
};

export type AutoResolutionController = {
  recordSample: (frameTimeInMs: number, timestampInMs: number, currentResolution: number) => number;
  reset: (cooldownInMs?: number, timestampInMs?: number) => void;
};

const quantizeResolution = (resolution: number): number =>
  Math.round(resolution / AUTO_RESOLUTION_STEP) * AUTO_RESOLUTION_STEP;

const clampResolution = (resolution: number): number =>
  Math.min(MAX_AUTO_RESOLUTION, Math.max(MIN_AUTO_RESOLUTION, resolution));

const getUpdatedFixedOverheadInMs = (
  currentFixedInMs: number,
  previousResolution: number,
  previousTimeInMs: number,
  currentResolution: number,
  currentTimeInMs: number,
): number => {
  const previousVolume = previousResolution ** 3;
  const currentVolume = currentResolution ** 3;
  const deltaVolume = currentVolume - previousVolume;
  const deltaTimeInMs = currentTimeInMs - previousTimeInMs;

  if (deltaVolume === 0 || deltaTimeInMs / deltaVolume <= 0) {
    return currentFixedInMs;
  }

  const timePerCellInMs = deltaTimeInMs / deltaVolume;
  const impliedFixedInMs = currentTimeInMs - timePerCellInMs * currentVolume;
  const clampedFixedInMs = Math.min(
    MAX_FIXED_OVERHEAD_IN_MS,
    TARGET_FRAME_TIME_IN_MS * MAX_FIXED_OVERHEAD_RATIO,
    Math.max(0, impliedFixedInMs),
  );

  return currentFixedInMs + FIXED_OVERHEAD_BLEND * (clampedFixedInMs - currentFixedInMs);
};

const getEstimatedResolution = (
  currentResolution: number,
  frameTimeInMs: number,
  fixedOverheadInMs: number,
): number => {
  const effectiveFixedInMs = Math.min(fixedOverheadInMs, frameTimeInMs * MAX_FIXED_OVERHEAD_RATIO);
  const variableTimeInMs = Math.max(MIN_VARIABLE_TIME_IN_MS, frameTimeInMs - effectiveFixedInMs);
  const targetVariableInMs = Math.max(
    MIN_VARIABLE_TIME_IN_MS,
    TARGET_FRAME_TIME_IN_MS - effectiveFixedInMs,
  );

  return currentResolution * Math.cbrt(targetVariableInMs / variableTimeInMs);
};

const getShrinkTarget = (
  currentResolution: number,
  smoothedInMs: number,
  fixedOverheadInMs: number,
): number => {
  const estimated = quantizeResolution(
    getEstimatedResolution(currentResolution, smoothedInMs, fixedOverheadInMs),
  );
  const maxAllowed = currentResolution - AUTO_RESOLUTION_STEP;

  return clampResolution(Math.min(estimated, maxAllowed));
};

const getGrowTarget = (
  currentResolution: number,
  smoothedInMs: number,
  fixedOverheadInMs: number,
): number => {
  const estimated = getEstimatedResolution(currentResolution, smoothedInMs, fixedOverheadInMs);
  const dampedDelta = (estimated - currentResolution) * GROW_DAMPING;
  const quantizedStep = Math.max(
    AUTO_RESOLUTION_STEP,
    Math.min(MAX_GROW_STEP, Math.floor(dampedDelta / AUTO_RESOLUTION_STEP) * AUTO_RESOLUTION_STEP),
  );

  const target = currentResolution + quantizedStep;

  return clampResolution(
    quantizedStep < GRID_ALIGNMENT ? target : Math.round(target / GRID_ALIGNMENT) * GRID_ALIGNMENT,
  );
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

const updateCostModel = (
  controllerState: ControllerState,
  currentResolution: number,
  smoothedInMs: number,
) => {
  const { maybeLastSampledResolution, maybeLastSampledTimeInMs } = controllerState;

  if (maybeLastSampledResolution !== undefined && maybeLastSampledTimeInMs !== undefined) {
    controllerState.fixedOverheadInMs = getUpdatedFixedOverheadInMs(
      controllerState.fixedOverheadInMs,
      maybeLastSampledResolution,
      maybeLastSampledTimeInMs,
      currentResolution,
      smoothedInMs,
    );
  }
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
    fixedOverheadInMs: DEFAULT_FIXED_OVERHEAD_IN_MS,
    maybeLastSampledResolution: undefined,
    maybeLastSampledTimeInMs: undefined,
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
          updateCostModel(controllerState, currentResolution, smoothedInMs);
          const target = getShrinkTarget(
            currentResolution,
            smoothedInMs,
            controllerState.fixedOverheadInMs,
          );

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
            controllerState.maybeLastSampledResolution = currentResolution;
            controllerState.maybeLastSampledTimeInMs = smoothedInMs;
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
          updateCostModel(controllerState, currentResolution, smoothedInMs);
          const target = getGrowTarget(
            currentResolution,
            smoothedInMs,
            controllerState.fixedOverheadInMs,
          );

          if (target > currentResolution) {
            controllerState.wasLastChangeGrow = true;
            controllerState.growCooldownUntilInMs =
              timestampInMs + controllerState.growCooldownInMs;
            controllerState.maybeLastSampledResolution = currentResolution;
            controllerState.maybeLastSampledTimeInMs = smoothedInMs;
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
      controllerState.fixedOverheadInMs = DEFAULT_FIXED_OVERHEAD_IN_MS;
      controllerState.maybeLastSampledResolution = undefined;
      controllerState.maybeLastSampledTimeInMs = undefined;
      resetControllerState(controllerState, cooldownInMs, timestampInMs);
    },
  };
};
