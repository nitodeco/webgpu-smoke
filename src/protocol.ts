import type { Settings } from "./settings";

export type Stats = {
  framesPerSecond: number;
  maybeGpuTimeInMs: number | undefined;
  cellCount: number;
};

export type MainMessage =
  | { type: "init"; canvas: OffscreenCanvas; settings: Settings; width: number; height: number }
  | { type: "settings"; settings: Settings }
  | { type: "resize"; width: number; height: number }
  | { type: "orbit"; deltaX: number; deltaY: number }
  | { type: "zoom"; delta: number }
  | { type: "reset" };

export type WorkerMessage = { type: "stats"; stats: Stats } | { type: "error"; message: string };
