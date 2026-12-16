import { createBindGroup, dispatch, type GridSize } from "./compute";
import { getShaderSource } from "./shaders";

export type Resampler = {
  encode: (
    pass: GPUComputePassEncoder,
    sourceScalars: GPUTexture,
    sourceVelocity: GPUTexture,
    targetScalars: GPUTexture,
    targetVelocity: GPUTexture,
    targetSize: GridSize,
  ) => void;
};

export const createResampler = (device: GPUDevice): Resampler => {
  const module = device.createShaderModule({ code: getShaderSource("resample") });
  const linearSampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
  const scalarsPipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module, entryPoint: "resampleScalars" },
  });
  const velocityPipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module, entryPoint: "resampleVelocity" },
  });

  return {
    encode: (pass, sourceScalars, sourceVelocity, targetScalars, targetVelocity, targetSize) => {
      const [width, height, depth] = targetSize;
      const faceSize: GridSize = [width + 1, height + 1, depth + 1];
      const scalarsBindGroup = createBindGroup(device, scalarsPipeline, [
        sourceScalars.createView(),
        linearSampler,
        targetScalars.createView(),
      ]);
      const velocityBindGroup = createBindGroup(device, velocityPipeline, [
        sourceVelocity.createView(),
        linearSampler,
        targetVelocity.createView(),
      ]);

      pass.setPipeline(scalarsPipeline);
      pass.setBindGroup(0, scalarsBindGroup);
      pass.dispatchWorkgroups(...dispatch(targetSize));

      pass.setPipeline(velocityPipeline);
      pass.setBindGroup(0, velocityBindGroup);
      pass.dispatchWorkgroups(...dispatch(faceSize));
    },
  };
};
