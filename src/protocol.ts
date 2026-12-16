import type { Vector } from "./gpu/camera";
import type { Obstacle, ObstacleKind } from "./obstacles";
import type { SceneId } from "./scenes";
import type { Settings } from "./settings";

export type Stats = {
  framesPerSecond: number;
  maybeGpuTimeInMs: number | undefined;
  cellCount: number;
  resolution: number;
  isAutoResolution: boolean;
};

export type MainMessage =
  | { type: "init"; canvas: OffscreenCanvas; settings: Settings; width: number; height: number }
  | { type: "settings"; settings: Settings }
  | { type: "resize"; width: number; height: number }
  | { type: "pointerDown"; ndcX: number; ndcY: number; isShiftKey: boolean }
  | {
      type: "pointerMove";
      ndcX: number;
      ndcY: number;
      deltaX: number;
      deltaY: number;
      isShiftKey: boolean;
    }
  | { type: "pointerUp" }
  | { type: "zoom"; delta: number }
  | { type: "addObstacle"; kind: ObstacleKind }
  | { type: "removeObstacle"; id: number }
  | { type: "selectObstacle"; maybeId: number | undefined }
  | {
      type: "updateObstacle";
      id: number;
      size?: number;
      halfExtents?: Vector;
      yawInRadians?: number;
    }
  | { type: "selectScene"; sceneId: SceneId }
  | { type: "reset" };

export type WorkerMessage =
  | { type: "stats"; stats: Stats }
  | { type: "obstacles"; obstacles: Obstacle[]; maybeSelectedId: number | undefined }
  | { type: "error"; message: string };
