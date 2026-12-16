import { createEffect, createSignal, createStore, For, Show } from "solid-js";

import type { MainMessage, Stats, WorkerMessage } from "./protocol";
import { DEFAULT_SETTINGS, RESOLUTIONS, SLIDER_GROUPS, type Settings } from "./settings";

const DECIMALS_BY_STEP_BELOW_ONE = 2;
const MEGA = 1_000_000;

const formatValue = (value: number, step: number) =>
  value.toFixed(step < 1 ? DECIMALS_BY_STEP_BELOW_ONE : 0);

const formatStats = (maybeStats: Stats | undefined) => {
  if (!maybeStats) {
    return "Starting…";
  }

  const stats = maybeStats;
  const gpuTime =
    stats.maybeGpuTimeInMs === undefined ? "" : ` · GPU ${stats.maybeGpuTimeInMs.toFixed(1)} ms`;

  return `${stats.framesPerSecond.toFixed(0)} fps${gpuTime} · ${(stats.cellCount / MEGA).toFixed(2)}M cells`;
};

const getDevicePixelSize = (entry: ResizeObserverEntry): [number, number] => {
  const [maybeDeviceSize] = entry.devicePixelContentBoxSize;

  if (maybeDeviceSize) {
    return [maybeDeviceSize.inlineSize, maybeDeviceSize.blockSize];
  }

  return [
    Math.round(entry.contentRect.width * devicePixelRatio),
    Math.round(entry.contentRect.height * devicePixelRatio),
  ];
};

const worker = new Worker(new URL("worker.ts", import.meta.url), { type: "module" });

const send = (message: MainMessage, transfer: Transferable[] = []) => {
  worker.postMessage(message, transfer);
};

const attachCanvas = (canvas: HTMLCanvasElement, settings: Settings) => {
  const offscreen = canvas.transferControlToOffscreen();
  const observer = new ResizeObserver(([maybeEntry]) => {
    if (maybeEntry) {
      const [width, height] = getDevicePixelSize(maybeEntry);
      send({ type: "resize", width, height });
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
      <aside class="panel">
        <h1>WebGPU Smoke</h1>
        <div class="stats">
{formatStats(maybeStats())}
        </div>
        <h2>Grid</h2>
        <div class="row">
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
        <div class="row" style={{ "margin-top": "6px" }}>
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
        <For each={SLIDER_GROUPS}>
          {(group) => (
            <>
              <h2>{group.title}</h2>
              <For each={group.sliders}>
                {(slider) => (
                  <label class="slider">
                    <span>{slider.label}</span>
                    <output>{formatValue(settings[slider.key], slider.step)}</output>
                    <input
                      type="range"
                      min={slider.min}
                      max={slider.max}
                      step={slider.step}
                      value={settings[slider.key]}
                      onInput={(event) => {
                        update(slider.key, event.currentTarget.valueAsNumber);
                      }}
                    />
                  </label>
                )}
              </For>
            </>
          )}
        </For>
      </aside>
      <Show when={maybeError()}>{(message) => <div class="error">{message()}</div>}</Show>
    </>
  );
};
