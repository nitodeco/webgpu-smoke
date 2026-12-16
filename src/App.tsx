import { createEffect, createMemo, createSignal, createStore, For, Show } from "solid-js";

import type { Vector } from "./gpu/camera";
import type { MainMessage, Stats, WorkerMessage } from "./protocol";
import { ADVANCED_GROUPS, ESSENTIAL_SLIDERS } from "./controls";
import {
  DEFAULT_OBSTACLE_SIZE,
  MAX_BOX_HORIZONTAL_HALF_EXTENT,
  MAX_BOX_VERTICAL_HALF_EXTENT,
  MAX_OBSTACLES,
  MAX_OBSTACLE_SIZE,
  MIN_BOX_HALF_EXTENT,
  MIN_OBSTACLE_SIZE,
  OBSTACLE_SIZE_STEP,
  type BoxObstacle,
  type Obstacle,
  type ObstacleKind,
} from "./obstacles";
import {
  DEFAULT_SCENE_ID,
  getSceneById,
  getSceneSettings,
  isSceneId,
  SCENES,
  type SceneId,
} from "./scenes";
import {
  AUTO_RESOLUTION,
  DEFAULT_SETTINGS,
  RESOLUTIONS,
  type Settings,
  type SliderDefinition,
} from "./settings";

const DECIMALS_BY_STEP_BELOW_ONE = 2;
const MEGA = 1_000_000;
const DEGREES_PER_RADIAN = 180 / Math.PI;
const RADIANS_PER_DEGREE = Math.PI / 180;
const MIN_YAW_IN_DEGREES = -180;
const MAX_YAW_IN_DEGREES = 180;
const YAW_STEP_IN_DEGREES = 1;

const LABEL_BY_OBSTACLE_KIND: Record<ObstacleKind, string> = {
  sphere: "Sphere",
  box: "Box",
};

const getNormalizedPointer = (event: PointerEvent & { currentTarget: HTMLCanvasElement }) => {
  const rect = event.currentTarget.getBoundingClientRect();
  const width = Math.max(rect.width, 1);
  const height = Math.max(rect.height, 1);
  const ndcX = ((event.clientX - rect.left) / width) * 2 - 1;
  const ndcY = 1 - ((event.clientY - rect.top) / height) * 2;

  return { ndcX, ndcY };
};

const formatValue = (value: number, step: number) =>
  value.toFixed(step < 1 ? DECIMALS_BY_STEP_BELOW_ONE : 0);

const formatStats = (maybeStats: Stats | undefined) => {
  if (!maybeStats) {
    return "Starting…";
  }

  const { framesPerSecond, maybeGpuTimeInMs, cellCount, resolution, isAutoResolution } = maybeStats;
  const gpuTime = maybeGpuTimeInMs === undefined ? "" : ` · GPU ${maybeGpuTimeInMs.toFixed(1)} ms`;
  const autoLabel = isAutoResolution ? ` · auto ${resolution}` : "";

  return `${framesPerSecond.toFixed(0)} fps${gpuTime}${autoLabel} · ${(cellCount / MEGA).toFixed(2)}M cells`;
};

type RangeProps = {
  label: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (value: number) => void;
};

const RangeControl = (props: RangeProps) => (
  <label class="slider">
    <span>{props.label}</span>
    <output>{formatValue(props.value, props.step)}</output>
    <input
      type="range"
      min={props.min}
      max={props.max}
      step={props.step}
      value={props.value}
      onInput={(event) => {
        props.onChange(event.currentTarget.valueAsNumber);
      }}
    />
  </label>
);

type BoxControlsProps = {
  obstacle: BoxObstacle;
  onChangeHalfExtents: (halfExtents: Vector) => void;
  onChangeYaw: (yawInRadians: number) => void;
};

const BoxControls = (props: BoxControlsProps) => (
  <>
    <RangeControl
      label="Width"
      min={MIN_BOX_HALF_EXTENT}
      max={MAX_BOX_HORIZONTAL_HALF_EXTENT}
      step={OBSTACLE_SIZE_STEP}
      value={props.obstacle.halfExtents.at(0) ?? DEFAULT_OBSTACLE_SIZE}
      onChange={(value) => {
        const [, hy, hz] = props.obstacle.halfExtents;
        props.onChangeHalfExtents([value, hy, hz]);
      }}
    />
    <RangeControl
      label="Height"
      min={MIN_BOX_HALF_EXTENT}
      max={MAX_BOX_VERTICAL_HALF_EXTENT}
      step={OBSTACLE_SIZE_STEP}
      value={props.obstacle.halfExtents.at(1) ?? DEFAULT_OBSTACLE_SIZE}
      onChange={(value) => {
        const [hx, , hz] = props.obstacle.halfExtents;
        props.onChangeHalfExtents([hx, value, hz]);
      }}
    />
    <RangeControl
      label="Depth"
      min={MIN_BOX_HALF_EXTENT}
      max={MAX_BOX_HORIZONTAL_HALF_EXTENT}
      step={OBSTACLE_SIZE_STEP}
      value={props.obstacle.halfExtents.at(2) ?? DEFAULT_OBSTACLE_SIZE}
      onChange={(value) => {
        const [hx, hy] = props.obstacle.halfExtents;
        props.onChangeHalfExtents([hx, hy, value]);
      }}
    />
    <RangeControl
      label="Rotation"
      min={MIN_YAW_IN_DEGREES}
      max={MAX_YAW_IN_DEGREES}
      step={YAW_STEP_IN_DEGREES}
      value={Math.round(props.obstacle.yawInRadians * DEGREES_PER_RADIAN)}
      onChange={(value) => {
        props.onChangeYaw(value * RADIANS_PER_DEGREE);
      }}
    />
  </>
);

type SliderProps = {
  slider: SliderDefinition;
  value: number;
  onChange: (value: number) => void;
};

const Slider = (props: SliderProps) => (
  <label class="slider">
    <span>{props.slider.label}</span>
    <output>{formatValue(props.value, props.slider.step)}</output>
    <input
      type="range"
      min={props.slider.min}
      max={props.slider.max}
      step={props.slider.step}
      value={props.value}
      onInput={(event) => {
        props.onChange(event.currentTarget.valueAsNumber);
      }}
    />
  </label>
);

const worker = new Worker(new URL("worker.ts", import.meta.url), { type: "module" });

const send = (message: MainMessage, transfer: Transferable[] = []) => {
  worker.postMessage(message, transfer);
};

const attachCanvas = (canvas: HTMLCanvasElement, settings: Settings) => {
  const offscreen = canvas.transferControlToOffscreen();
  const observer = new ResizeObserver(([maybeEntry]) => {
    if (maybeEntry) {
      send({
        type: "resize",
        width: maybeEntry.contentRect.width,
        height: maybeEntry.contentRect.height,
      });
    }
  });
  observer.observe(canvas);
  send(
    {
      type: "init",
      canvas: offscreen,
      settings,
      width: canvas.clientWidth,
      height: canvas.clientHeight,
    },
    [offscreen],
  );
};

export const App = () => {
  const [settings, setSettings] = createStore<Settings>({ ...DEFAULT_SETTINGS });
  const [maybeStats, setStats] = createSignal<Stats>();
  const [maybeError, setError] = createSignal<string>();
  const [obstacles, setObstacles] = createSignal<Obstacle[]>([]);
  const [maybeSelectedObstacleId, setSelectedObstacleId] = createSignal<number>();
  const [sceneId, setSceneId] = createSignal<SceneId>(DEFAULT_SCENE_ID);

  const movableObstacles = createMemo(() => obstacles().filter((obstacle) => !obstacle.isFixed));
  const maybeSelectedObstacle = createMemo(() =>
    movableObstacles().find((obstacle) => obstacle.id === maybeSelectedObstacleId()),
  );
  const maybeSelectedSphere = createMemo(() => {
    const maybeObstacle = maybeSelectedObstacle();

    return maybeObstacle?.kind === "sphere" ? maybeObstacle : undefined;
  });
  const maybeSelectedBox = createMemo(() => {
    const maybeObstacle = maybeSelectedObstacle();

    return maybeObstacle?.kind === "box" ? maybeObstacle : undefined;
  });

  worker.addEventListener("message", (event: MessageEvent<WorkerMessage>) => {
    const message = event.data;

    if (message.type === "stats") {
      setStats(message.stats);
    } else if (message.type === "obstacles") {
      setObstacles(message.obstacles);
      setSelectedObstacleId(message.maybeSelectedId);
    } else {
      setError((maybePrevious) => maybePrevious ?? message.message);
    }
  });

  createEffect(
    () => ({ ...settings }),
    (snapshot) => {
      send({ type: "settings", settings: snapshot });
    },
    { defer: true },
  );

  const update = <Key extends keyof Settings>(key: Key, value: Settings[Key]) => {
    setSettings((draft) => {
      draft[key] = value;
    });
  };

  return (
    <>
      <canvas
        ref={(canvas) => {
          queueMicrotask(() => {
            attachCanvas(canvas, { ...DEFAULT_SETTINGS });
          });
        }}
        onPointerDown={(event) => {
          if (event.button !== 0) {
            return;
          }

          event.currentTarget.setPointerCapture(event.pointerId);
          const { ndcX, ndcY } = getNormalizedPointer(event);
          send({ type: "pointerDown", ndcX, ndcY, isShiftKey: event.shiftKey });
        }}
        onPointerMove={(event) => {
          if (event.buttons > 0) {
            const { ndcX, ndcY } = getNormalizedPointer(event);
            send({
              type: "pointerMove",
              ndcX,
              ndcY,
              deltaX: event.movementX,
              deltaY: event.movementY,
              isShiftKey: event.shiftKey,
            });
          }
        }}
        onPointerUp={() => {
          send({ type: "pointerUp" });
        }}
        onPointerCancel={() => {
          send({ type: "pointerUp" });
        }}
        onWheel={(event) => {
          event.preventDefault();
          send({ type: "zoom", delta: event.deltaY });
        }}
      />
      <details class="panel" open>
        <summary>
          <span class="heading">
            <span class="title">WebGPU Smoke</span>
            <span class="stats">{formatStats(maybeStats())}</span>
          </span>
          <span class="toggle" aria-hidden="true" />
        </summary>
        <label class="scene-select">
          <span>Scene</span>
          <select
            value={sceneId()}
            onChange={(event) => {
              const nextValue = event.currentTarget.value;

              if (!isSceneId(nextValue)) {
                return;
              }

              setSceneId(nextValue);
              const nextSettings = getSceneSettings(getSceneById(nextValue), { ...settings });
              setSettings((draft) => {
                Object.assign(draft, nextSettings);
              });
              send({ type: "selectScene", sceneId: nextValue });
            }}
          >
            <For each={SCENES}>{(scene) => <option value={scene.id}>{scene.name}</option>}</For>
          </select>
        </label>
        <div class="segmented" role="group" aria-label="Grid resolution">
          <For each={RESOLUTIONS}>
            {(resolution) => (
              <button
                type="button"
                aria-pressed={settings.resolution === resolution ? "true" : "false"}
                onClick={() => {
                  update("resolution", resolution);
                }}
              >
                {resolution === AUTO_RESOLUTION ? "Auto" : resolution}
              </button>
            )}
          </For>
        </div>
        <div class="row">
          <button
            type="button"
            aria-pressed={settings.isPaused ? "true" : "false"}
            onClick={() => {
              update("isPaused", !settings.isPaused);
            }}
          >
            {settings.isPaused ? "Resume" : "Pause"}
          </button>
          <button
            type="button"
            onClick={() => {
              send({ type: "reset" });
            }}
          >
            Reset
          </button>
        </div>
        <For each={ESSENTIAL_SLIDERS}>
          {(slider) => (
            <Slider
              slider={slider}
              value={settings[slider.key]}
              onChange={(value) => {
                update(slider.key, value);
              }}
            />
          )}
        </For>
        <details class="group" open>
          <summary>Objects</summary>
          <div class="row">
            <button
              type="button"
              disabled={obstacles().length >= MAX_OBSTACLES}
              onClick={() => {
                send({ type: "addObstacle", kind: "sphere" });
              }}
            >
              Add sphere
            </button>
            <button
              type="button"
              disabled={obstacles().length >= MAX_OBSTACLES}
              onClick={() => {
                send({ type: "addObstacle", kind: "box" });
              }}
            >
              Add box
            </button>
          </div>
          <Show when={movableObstacles().length > 0}>
            <div class="object-list">
              <For each={movableObstacles()}>
                {(obstacle) => (
                  <div class="object-row">
                    <button
                      type="button"
                      aria-pressed={maybeSelectedObstacleId() === obstacle.id ? "true" : "false"}
                      onClick={() => {
                        send({ type: "selectObstacle", maybeId: obstacle.id });
                      }}
                    >
                      {`${LABEL_BY_OBSTACLE_KIND[obstacle.kind]} ${obstacle.id}`}
                    </button>
                    <button
                      type="button"
                      class="remove-button"
                      aria-label={`Remove ${LABEL_BY_OBSTACLE_KIND[obstacle.kind]} ${obstacle.id}`}
                      onClick={() => {
                        send({ type: "removeObstacle", id: obstacle.id });
                      }}
                    >
                      Remove
                    </button>
                  </div>
                )}
              </For>
            </div>
          </Show>
          <Show when={maybeSelectedSphere()}>
            {(sphere) => (
              <RangeControl
                label="Size"
                min={MIN_OBSTACLE_SIZE}
                max={MAX_OBSTACLE_SIZE}
                step={OBSTACLE_SIZE_STEP}
                value={sphere().size}
                onChange={(value) => {
                  send({ type: "updateObstacle", id: sphere().id, size: value });
                }}
              />
            )}
          </Show>
          <Show when={maybeSelectedBox()}>
            {(box) => (
              <BoxControls
                obstacle={box()}
                onChangeHalfExtents={(halfExtents) => {
                  send({ type: "updateObstacle", id: box().id, halfExtents });
                }}
                onChangeYaw={(yawInRadians) => {
                  send({ type: "updateObstacle", id: box().id, yawInRadians });
                }}
              />
            )}
          </Show>
          <p class="hint">
            Drag object to move · Shift-drag object vertically · Shift-drag background to raise or
            lower camera
          </p>
        </details>
        <For each={ADVANCED_GROUPS}>
          {(group) => (
            <details class="group">
              <summary>{group.title}</summary>
              <For each={group.sliders}>
                {(slider) => (
                  <Slider
                    slider={slider}
                    value={settings[slider.key]}
                    onChange={(value) => {
                      update(slider.key, value);
                    }}
                  />
                )}
              </For>
            </details>
          )}
        </For>
      </details>
      <Show when={maybeError()}>{(message) => <div class="error">{message()}</div>}</Show>
    </>
  );
};
