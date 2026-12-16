export type GpuTimer = {
  computeWrites: GPUComputePassTimestampWrites;
  renderWrites: GPURenderPassTimestampWrites;
  resolve: (encoder: GPUCommandEncoder) => void;
  read: (onTime: (timeInMs: number) => void) => void;
};

const TIMESTAMP_COUNT = 4;
const TIMESTAMP_BYTE_SIZE = 8;
const NANOSECONDS_PER_MILLISECOND = 1_000_000;

const readTimestamps = async (readBuffer: GPUBuffer) => {
  await readBuffer.mapAsync(GPUMapMode.READ);
  const [computeStart = 0n, computeEnd = 0n, renderStart = 0n, renderEnd = 0n] = new BigInt64Array(
    readBuffer.getMappedRange(),
  );
  readBuffer.unmap();

  return (
    Number(computeEnd - computeStart + (renderEnd - renderStart)) / NANOSECONDS_PER_MILLISECOND
  );
};

export const createGpuTimer = (device: GPUDevice): GpuTimer | undefined => {
  if (!device.features.has("timestamp-query")) {
    return undefined;
  }

  const querySet = device.createQuerySet({ type: "timestamp", count: TIMESTAMP_COUNT });
  const resolveBuffer = device.createBuffer({
    size: TIMESTAMP_COUNT * TIMESTAMP_BYTE_SIZE,
    usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
  });
  const readBuffer = device.createBuffer({
    size: TIMESTAMP_COUNT * TIMESTAMP_BYTE_SIZE,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const state = { isReading: false, isPending: false };

  return {
    computeWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
    renderWrites: { querySet, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 },
    resolve: (encoder) => {
      encoder.resolveQuerySet(querySet, 0, TIMESTAMP_COUNT, resolveBuffer, 0);

      if (!state.isReading) {
        encoder.copyBufferToBuffer(resolveBuffer, 0, readBuffer, 0, readBuffer.size);
        state.isPending = true;
      }
    },
    read: (onTime) => {
      if (state.isReading || !state.isPending) {
        return;
      }

      state.isReading = true;
      state.isPending = false;
      void readTimestamps(readBuffer).then((timeInMs) => {
        state.isReading = false;
        onTime(timeInMs);

        return timeInMs;
      });
    },
  };
};
