export type GridSize = readonly [number, number, number];

export type ComputeCommand = {
  pipeline: GPUComputePipeline;
  bindGroup: GPUBindGroup;
  workgroups: GridSize;
};

const WORKGROUP_SIZE = 4;

export const dispatch = ([width, height, depth]: GridSize): GridSize => [
  Math.ceil(width / WORKGROUP_SIZE),
  Math.ceil(height / WORKGROUP_SIZE),
  Math.ceil(depth / WORKGROUP_SIZE),
];

export const createVolume = (device: GPUDevice, size: GridSize, format: GPUTextureFormat) =>
  device.createTexture({
    dimension: "3d",
    size: [...size],
    format,
    usage:
      GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
  });

export const createComputePipeline = (
  device: GPUDevice,
  code: string,
  constants?: Record<string, number>,
) =>
  device.createComputePipeline({
    layout: "auto",
    compute: { module: device.createShaderModule({ code }), ...(constants ? { constants } : {}) },
  });

export const createBindGroup = (
  device: GPUDevice,
  pipeline: GPUComputePipeline | GPURenderPipeline,
  resources: readonly GPUBindingResource[],
) =>
  device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: resources.map((resource, binding) => ({ binding, resource })),
  });
