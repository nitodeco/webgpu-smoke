import { createEffect, createSignal, createStore, For, Show } from "solid-js";

import type { MainMessage, Stats, WorkerMessage } from "./protocol";
import { ADVANCED_GROUPS, ESSENTIAL_SLIDERS } from "./controls";
import { DEFAULT_SETTINGS, RESOLUTIONS, type Settings, type SliderDefinition } from "./settings";

const DECIMALS_BY_STEP_BELOW_ONE = 2;
const MEGA = 1_000_000;

const formatValue = (value: number, step: number) =>
  value.toFixed(step < 1 ? DECIMALS_BY_STEP_BELOW_ONE : 0);

const formatStats = (maybeStats: Stats | undefined) => {
  if (!maybeStats) {
    return "Starting…";
  }

  const { framesPerSecond, maybeGpuTimeInMs, cellCount } = maybeStats;
  const gpuTime = maybeGpuTimeInMs === undefined ? "" : ` · GPU ${maybeGpuTimeInMs.toFixed(1)} ms`;

  return `${framesPerSecond.toFixed(0)} fps${gpuTime} · ${(cellCount / MEGA).toFixed(2)}M cells`;
};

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

  worker.addEventListener("message", (event: MessageEvent<WorkerMessage>) => {
    const message = event.data;

    if (message.type === "stats") {
      setStats(message.stats);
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
          event.currentTarget.setPointerCapture(event.pointerId);
        }}
        onPointerMove={(event) => {
          if (event.buttons > 0) {
            send({ type: "orbit", deltaX: event.movementX, deltaY: event.movementY });
          }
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
                {resolution}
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
