import { getShaderSource } from "./shaders";
import type { Vector } from "./camera";
import type { SceneTextures } from "./textures";
import {
  createBindGroup,
  createComputePipeline,
  createVolume,
  dispatch,
  type GridSize,
} from "./compute";

export type ViewParams = {
  cameraPosition: Vector;
  cameraRight: Vector;
  cameraUp: Vector;
  cameraForward: Vector;
  tanHalfFov: number;
  lightDirection: Vector;
  lightIntensity: number;
  extinction: number;
  glow: number;
  stepSize: number;
  boxExtent: Vector;
  boxCenterY: number;
  noiseOffset: number;
  resolution: readonly [number, number];
};

export type Renderer = {
  writeView: (params: ViewParams) => void;
  setSceneTextures: (sceneTextures: SceneTextures) => void;
  encodeLight: (pass: GPUComputePassEncoder, stateIndex: 0 | 1) => void;
  encodeRender: (pass: GPURenderPassEncoder, stateIndex: 0 | 1) => void;
  destroy: () => void;
};

const VIEW_BYTE_SIZE = 112;
const FLOOR_MAX_ANISOTROPY = 4;
const EMPTY_BOUNDS = new Uint32Array(6);
const LIGHT_WORKGROUP_SIZE: GridSize = [8, 4, 4];

const createRenderBindGroups = (
  device: GPUDevice,
  renderPipeline: GPURenderPipeline,
  view: GPUBufferBinding,
  scalars: readonly [GPUTexture, GPUTexture],
  lightView: GPUTextureView,
  linearSampler: GPUSampler,
  obstacles: GPUBufferBinding,
  sceneTextures: SceneTextures,
  surfaceSampler: GPUSampler,
  bounds: GPUBufferBinding,
) => {
  const floorAlbedoView = sceneTextures.floor.albedo.createView();
  const floorNormalView = sceneTextures.floor.normal.createView();
  const floorRoughnessView = sceneTextures.floor.roughness.createView();
  const obstacleAlbedoView = sceneTextures.obstacles.albedo.createView({ dimension: "2d-array" });
  const obstacleNormalView = sceneTextures.obstacles.normal.createView({ dimension: "2d-array" });
  const obstacleRoughnessView = sceneTextures.obstacles.roughness.createView({
    dimension: "2d-array",
  });

  return scalars.map((texture) =>
    createBindGroup(device, renderPipeline, [
      view,
      texture.createView(),
      lightView,
      linearSampler,
      obstacles,
      floorAlbedoView,
      floorNormalView,
      floorRoughnessView,
      surfaceSampler,
      obstacleAlbedoView,
      obstacleNormalView,
      obstacleRoughnessView,
      bounds,
    ]),
  );
};

const packView = (params: ViewParams) =>
  new Float32Array([
    ...params.cameraPosition,
    params.extinction,
    ...params.cameraRight,
    params.glow,
    ...params.cameraUp,
    params.tanHalfFov,
    ...params.cameraForward,
    params.stepSize,
    ...params.lightDirection,
    params.lightIntensity,
    ...params.boxExtent,
    params.noiseOffset,
    ...params.resolution,
    params.boxCenterY,
    0,
  ]);

export const createRenderer = (
  device: GPUDevice,
  format: GPUTextureFormat,
  scalars: readonly [GPUTexture, GPUTexture],
  obstaclesBuffer: GPUBuffer,
  [width, height, depth]: GridSize,
  initialSceneTextures: SceneTextures,
): Renderer => {
  const lightSize: GridSize = [Math.ceil(width / 2), Math.ceil(height / 2), Math.ceil(depth / 2)];
  const light = createVolume(device, lightSize, "rgba16float");
  const lightView = light.createView();
  const linearSampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
  const floorSampler = device.createSampler({
    addressModeU: "repeat",
    addressModeV: "repeat",
    magFilter: "linear",
    minFilter: "linear",
    mipmapFilter: "linear",
    maxAnisotropy: FLOOR_MAX_ANISOTROPY,
  });
  const viewBuffer = device.createBuffer({
    size: VIEW_BYTE_SIZE,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const bounds = {
    buffer: device.createBuffer({
      size: EMPTY_BOUNDS.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    }),
  };
  const view = { buffer: viewBuffer };
  const obstacles = { buffer: obstaclesBuffer };
  const rendererHeader = `${getShaderSource("view")}\n${getShaderSource("obstaclesCommon")}`;
  const lightPipeline = createComputePipeline(
    device,
    `${rendererHeader}\n${getShaderSource("light")}`,
  );
  const renderModule = device.createShaderModule({
    code: `${rendererHeader}\n${getShaderSource("render")}`,
  });
  const renderPipeline = device.createRenderPipeline({
    layout: "auto",
    vertex: { module: renderModule },
    fragment: { module: renderModule, targets: [{ format }] },
  });
  const lightBindGroups = scalars.map((texture) =>
    createBindGroup(device, lightPipeline, [
      view,
      texture.createView(),
      linearSampler,
      lightView,
      obstacles,
      bounds,
    ]),
  );
  const bindingState = {
    renderBindGroups: createRenderBindGroups(
      device,
      renderPipeline,
      view,
      scalars,
      lightView,
      linearSampler,
      obstacles,
      initialSceneTextures,
      floorSampler,
      bounds,
    ),
  };
  const lightWorkgroups = dispatch(lightSize, LIGHT_WORKGROUP_SIZE);

  return {
    writeView: (params) => {
      device.queue.writeBuffer(bounds.buffer, 0, EMPTY_BOUNDS);
      device.queue.writeBuffer(viewBuffer, 0, packView(params));
    },
    setSceneTextures: (sceneTextures) => {
      bindingState.renderBindGroups = createRenderBindGroups(
        device,
        renderPipeline,
        view,
        scalars,
        lightView,
        linearSampler,
        obstacles,
        sceneTextures,
        floorSampler,
        bounds,
      );
    },
    encodeLight: (pass, stateIndex) => {
      const maybeBindGroup = lightBindGroups.at(stateIndex);

      if (maybeBindGroup) {
        pass.setPipeline(lightPipeline);
        pass.setBindGroup(0, maybeBindGroup);
        pass.dispatchWorkgroups(...lightWorkgroups);
      }
    },
    encodeRender: (pass, stateIndex) => {
      const maybeBindGroup = bindingState.renderBindGroups.at(stateIndex);

      if (maybeBindGroup) {
        pass.setPipeline(renderPipeline);
        pass.setBindGroup(0, maybeBindGroup);
        pass.draw(3);
      }
    },
    destroy: () => {
      bounds.buffer.destroy();
      light.destroy();
      viewBuffer.destroy();
    },
  };
};
