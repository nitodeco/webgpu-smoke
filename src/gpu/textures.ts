export type MaterialTextures = {
  albedo: GPUTexture;
  normal: GPUTexture;
  roughness: GPUTexture;
  destroy: () => void;
};

export type SceneTextures = {
  floor: MaterialTextures;
  obstacles: MaterialTextures;
  destroy: () => void;
};

type RgbaBytes = readonly [number, number, number, number];

type MaterialAssetSpec = {
  id: string;
  placeholderAlbedoSrgb: RgbaBytes;
};

const TEXTURES_BASE = `${import.meta.env.BASE_URL}textures/`;

const FLOOR_ASSET_ID = "Concrete042A";

// Order must match MATERIAL_INDEX_BY_MATERIAL in src/obstacles.ts.
const OBSTACLE_MATERIAL_SPECS: readonly MaterialAssetSpec[] = [
  { id: "Plaster001", placeholderAlbedoSrgb: [198, 195, 192, 255] },
  { id: "Bricks059", placeholderAlbedoSrgb: [138, 86, 68, 255] },
  { id: "Concrete031", placeholderAlbedoSrgb: [104, 102, 97, 255] },
  { id: "Concrete048", placeholderAlbedoSrgb: [168, 159, 144, 255] },
];

// Matches the fallback flat floor linear albedo (0.11, 0.105, 0.1) encoded as sRGB.
const PLACEHOLDER_FLOOR_ALBEDO_SRGB_BYTES: RgbaBytes = [93, 91, 89, 255];
const PLACEHOLDER_NORMAL_BYTES: RgbaBytes = [128, 128, 255, 255];
const PLACEHOLDER_ROUGHNESS_BYTES: RgbaBytes = [255, 255, 255, 255];
const PLACEHOLDER_OBSTACLE_ROUGHNESS_BYTES: RgbaBytes = [220, 220, 220, 255];
const BYTES_PER_PIXEL = 4;
const FULLSCREEN_TRIANGLE_VERTEX_COUNT = 3;

const MIPMAP_SHADER = `
@group(0) @binding(0) var sourceTexture: texture_2d<f32>;
@group(0) @binding(1) var linearSampler: sampler;

struct Varyings {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
}

@vertex
fn vertexMain(@builtin(vertex_index) index: u32) -> Varyings {
  let uv = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
  return Varyings(vec4f(uv * 2.0 - 1.0, 0.0, 1.0), vec2f(uv.x, 1.0 - uv.y));
}

@fragment
fn fragmentMain(input: Varyings) -> @location(0) vec4f {
  return textureSample(sourceTexture, linearSampler, input.uv);
}
`;

const getTexturePath = (assetId: string, mapSuffix: "Color" | "NormalGL" | "Roughness"): string =>
  `${TEXTURES_BASE}${assetId}/${assetId}_${mapSuffix}.jpg`;

const getMipLevelCount = (widthInPixels: number, heightInPixels: number): number =>
  Math.floor(Math.log2(Math.max(widthInPixels, heightInPixels))) + 1;

const createSolidTexture = (
  device: GPUDevice,
  format: GPUTextureFormat,
  pixelBytes: RgbaBytes,
): GPUTexture => {
  const texture = device.createTexture({
    size: [1, 1, 1],
    format,
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture(
    { texture },
    new Uint8Array(pixelBytes),
    { bytesPerRow: BYTES_PER_PIXEL },
    [1, 1, 1],
  );

  return texture;
};

const createSolidTextureArray = (
  device: GPUDevice,
  format: GPUTextureFormat,
  layerPixelBytes: readonly RgbaBytes[],
): GPUTexture => {
  const layerCount = layerPixelBytes.length;
  const texture = device.createTexture({
    size: [1, 1, layerCount],
    format,
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  const packedBytes = new Uint8Array(layerCount * BYTES_PER_PIXEL);

  for (const [layerIndex, pixelBytes] of layerPixelBytes.entries()) {
    packedBytes.set(pixelBytes, layerIndex * BYTES_PER_PIXEL);
  }

  device.queue.writeTexture(
    { texture },
    packedBytes,
    { bytesPerRow: BYTES_PER_PIXEL, rowsPerImage: 1 },
    [1, 1, layerCount],
  );

  return texture;
};

const createMaterialTexturesHandle = (
  albedo: GPUTexture,
  normal: GPUTexture,
  roughness: GPUTexture,
): MaterialTextures => ({
  albedo,
  normal,
  roughness,
  destroy: () => {
    albedo.destroy();
    normal.destroy();
    roughness.destroy();
  },
});

export const createPlaceholderSceneTextures = (device: GPUDevice): SceneTextures => {
  const floor = createMaterialTexturesHandle(
    createSolidTexture(device, "rgba8unorm-srgb", PLACEHOLDER_FLOOR_ALBEDO_SRGB_BYTES),
    createSolidTexture(device, "rgba8unorm", PLACEHOLDER_NORMAL_BYTES),
    createSolidTexture(device, "rgba8unorm", PLACEHOLDER_ROUGHNESS_BYTES),
  );
  const obstacles = createMaterialTexturesHandle(
    createSolidTextureArray(
      device,
      "rgba8unorm-srgb",
      OBSTACLE_MATERIAL_SPECS.map((spec) => spec.placeholderAlbedoSrgb),
    ),
    createSolidTextureArray(
      device,
      "rgba8unorm",
      OBSTACLE_MATERIAL_SPECS.map(() => PLACEHOLDER_NORMAL_BYTES),
    ),
    createSolidTextureArray(
      device,
      "rgba8unorm",
      OBSTACLE_MATERIAL_SPECS.map(() => PLACEHOLDER_OBSTACLE_ROUGHNESS_BYTES),
    ),
  );

  return {
    floor,
    obstacles,
    destroy: () => {
      floor.destroy();
      obstacles.destroy();
    },
  };
};

const createMipmapPipeline = (
  device: GPUDevice,
  module: GPUShaderModule,
  format: GPUTextureFormat,
): GPURenderPipeline =>
  device.createRenderPipeline({
    layout: "auto",
    vertex: { module },
    fragment: { module, targets: [{ format }] },
  });

const encodeMipmapsForLayer = (
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  pipeline: GPURenderPipeline,
  sampler: GPUSampler,
  texture: GPUTexture,
  mipLevelCount: number,
  layerIndex: number,
) => {
  const layout = pipeline.getBindGroupLayout(0);

  for (const level of Array.from({ length: mipLevelCount - 1 }, (_, index) => index + 1)) {
    const bindGroup = device.createBindGroup({
      layout,
      entries: [
        {
          binding: 0,
          resource: texture.createView({
            dimension: "2d",
            baseMipLevel: level - 1,
            mipLevelCount: 1,
            baseArrayLayer: layerIndex,
            arrayLayerCount: 1,
          }),
        },
        { binding: 1, resource: sampler },
      ],
    });
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: texture.createView({
            dimension: "2d",
            baseMipLevel: level,
            mipLevelCount: 1,
            baseArrayLayer: layerIndex,
            arrayLayerCount: 1,
          }),
          loadOp: "clear",
          storeOp: "store",
        },
      ],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(FULLSCREEN_TRIANGLE_VERTEX_COUNT);
    pass.end();
  }
};

const fetchImageBitmap = async (path: string): Promise<ImageBitmap> => {
  const url = new URL(path, self.location.href);
  const response = await fetch(url);

  if (!response.ok) {
    throw new Error(`Failed to fetch texture ${url.pathname} (${response.status})`);
  }

  const blob = await response.blob();

  return createImageBitmap(blob, { colorSpaceConversion: "none" });
};

const uploadMipmappedTexture = (
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  pipeline: GPURenderPipeline,
  sampler: GPUSampler,
  bitmap: ImageBitmap,
  format: GPUTextureFormat,
): GPUTexture => {
  const mipLevelCount = getMipLevelCount(bitmap.width, bitmap.height);
  const texture = device.createTexture({
    size: [bitmap.width, bitmap.height, 1],
    mipLevelCount,
    format,
    usage:
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_DST |
      GPUTextureUsage.RENDER_ATTACHMENT,
  });
  device.queue.copyExternalImageToTexture({ source: bitmap }, { texture }, [
    bitmap.width,
    bitmap.height,
  ]);
  encodeMipmapsForLayer(device, encoder, pipeline, sampler, texture, mipLevelCount, 0);

  return texture;
};

const uploadMipmappedTextureArray = (
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  pipeline: GPURenderPipeline,
  sampler: GPUSampler,
  bitmaps: readonly ImageBitmap[],
  format: GPUTextureFormat,
): GPUTexture => {
  const [maybeFirstBitmap] = bitmaps;

  if (!maybeFirstBitmap) {
    throw new Error("Cannot upload an empty texture array.");
  }

  const widthInPixels = maybeFirstBitmap.width;
  const heightInPixels = maybeFirstBitmap.height;
  const mipLevelCount = getMipLevelCount(widthInPixels, heightInPixels);
  const texture = device.createTexture({
    size: [widthInPixels, heightInPixels, bitmaps.length],
    mipLevelCount,
    format,
    usage:
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_DST |
      GPUTextureUsage.RENDER_ATTACHMENT,
  });

  for (const [layerIndex, bitmap] of bitmaps.entries()) {
    device.queue.copyExternalImageToTexture(
      { source: bitmap },
      { texture, origin: [0, 0, layerIndex] },
      [widthInPixels, heightInPixels],
    );
    encodeMipmapsForLayer(device, encoder, pipeline, sampler, texture, mipLevelCount, layerIndex);
  }

  return texture;
};

export const loadSceneTextures = async (device: GPUDevice): Promise<SceneTextures> => {
  const [
    floorAlbedoBitmap,
    floorNormalBitmap,
    floorRoughnessBitmap,
    obstacleAlbedoBitmaps,
    obstacleNormalBitmaps,
    obstacleRoughnessBitmaps,
  ] = await Promise.all([
    fetchImageBitmap(getTexturePath(FLOOR_ASSET_ID, "Color")),
    fetchImageBitmap(getTexturePath(FLOOR_ASSET_ID, "NormalGL")),
    fetchImageBitmap(getTexturePath(FLOOR_ASSET_ID, "Roughness")),
    Promise.all(
      OBSTACLE_MATERIAL_SPECS.map((spec) => fetchImageBitmap(getTexturePath(spec.id, "Color"))),
    ),
    Promise.all(
      OBSTACLE_MATERIAL_SPECS.map((spec) => fetchImageBitmap(getTexturePath(spec.id, "NormalGL"))),
    ),
    Promise.all(
      OBSTACLE_MATERIAL_SPECS.map((spec) => fetchImageBitmap(getTexturePath(spec.id, "Roughness"))),
    ),
  ]);

  try {
    const mipmapModule = device.createShaderModule({ code: MIPMAP_SHADER });
    const mipmapSampler = device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
      addressModeU: "repeat",
      addressModeV: "repeat",
    });
    const srgbPipeline = createMipmapPipeline(device, mipmapModule, "rgba8unorm-srgb");
    const unormPipeline = createMipmapPipeline(device, mipmapModule, "rgba8unorm");
    const encoder = device.createCommandEncoder();
    const floor = createMaterialTexturesHandle(
      uploadMipmappedTexture(
        device,
        encoder,
        srgbPipeline,
        mipmapSampler,
        floorAlbedoBitmap,
        "rgba8unorm-srgb",
      ),
      uploadMipmappedTexture(
        device,
        encoder,
        unormPipeline,
        mipmapSampler,
        floorNormalBitmap,
        "rgba8unorm",
      ),
      uploadMipmappedTexture(
        device,
        encoder,
        unormPipeline,
        mipmapSampler,
        floorRoughnessBitmap,
        "rgba8unorm",
      ),
    );
    const obstacles = createMaterialTexturesHandle(
      uploadMipmappedTextureArray(
        device,
        encoder,
        srgbPipeline,
        mipmapSampler,
        obstacleAlbedoBitmaps,
        "rgba8unorm-srgb",
      ),
      uploadMipmappedTextureArray(
        device,
        encoder,
        unormPipeline,
        mipmapSampler,
        obstacleNormalBitmaps,
        "rgba8unorm",
      ),
      uploadMipmappedTextureArray(
        device,
        encoder,
        unormPipeline,
        mipmapSampler,
        obstacleRoughnessBitmaps,
        "rgba8unorm",
      ),
    );
    device.queue.submit([encoder.finish()]);

    return {
      floor,
      obstacles,
      destroy: () => {
        floor.destroy();
        obstacles.destroy();
      },
    };
  } finally {
    floorAlbedoBitmap.close();
    floorNormalBitmap.close();
    floorRoughnessBitmap.close();

    for (const bitmap of [
      ...obstacleAlbedoBitmaps,
      ...obstacleNormalBitmaps,
      ...obstacleRoughnessBitmaps,
    ]) {
      bitmap.close();
    }
  }
};
