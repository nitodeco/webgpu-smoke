import { getShaderSource } from "./shaders";
import type { Vector } from "./camera";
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
  noiseOffset: number;
  resolution: readonly [number, number];
};

export type Renderer = {
  writeView: (params: ViewParams) => void;
  encodeLight: (pass: GPUComputePassEncoder, stateIndex: 0 | 1) => void;
  encodeRender: (pass: GPURenderPassEncoder, stateIndex: 0 | 1) => void;
  destroy: () => void;
};

const VIEW_BYTE_SIZE = 112;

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
    0,
    0,
  ]);

export const createRenderer = (
  device: GPUDevice,
  format: GPUTextureFormat,
  scalars: readonly [GPUTexture, GPUTexture],
  obstaclesBuffer: GPUBuffer,
  [width, height, depth]: GridSize,
): Renderer => {
  const lightSize: GridSize = [width / 2, height / 2, depth / 2];
  const light = createVolume(device, lightSize, "rgba16float");
  const linearSampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
  const viewBuffer = device.createBuffer({
    size: VIEW_BYTE_SIZE,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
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
      light.createView(),
      obstacles,
    ]),
  );
  const renderBindGroups = scalars.map((texture) =>
    createBindGroup(device, renderPipeline, [
      view,
      texture.createView(),
      light.createView(),
      linearSampler,
      obstacles,
    ]),
  );
  const lightWorkgroups = dispatch(lightSize);

  return {
    writeView: (params) => {
      device.queue.writeBuffer(viewBuffer, 0, packView(params));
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
      const maybeBindGroup = renderBindGroups.at(stateIndex);

      if (maybeBindGroup) {
        pass.setPipeline(renderPipeline);
        pass.setBindGroup(0, maybeBindGroup);
        pass.draw(3);
      }
    },
    destroy: () => {
      light.destroy();
      viewBuffer.destroy();
    },
  };
};
