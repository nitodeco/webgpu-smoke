export type GridSize = readonly [number, number, number];

export type ComputeCommand = {
  pipeline: GPUComputePipeline;
  bindGroup: GPUBindGroup;
  workgroups: GridSize;
};

const WORKGROUP_SIZE: GridSize = [8, 4, 2];

export const dispatch = (
  [width, height, depth]: GridSize,
  [workgroupWidth, workgroupHeight, workgroupDepth]: GridSize = WORKGROUP_SIZE,
): GridSize => [
  Math.ceil(width / workgroupWidth),
  Math.ceil(height / workgroupHeight),
  Math.ceil(depth / workgroupDepth),
];

export const createVolume = (device: GPUDevice, size: GridSize, format: GPUTextureFormat) =>
  device.createTexture({
    dimension: "3d",
    size: [...size],
    format,
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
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
