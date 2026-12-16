export type FloorTextures = {
  albedo: GPUTexture;
  normal: GPUTexture;
  roughness: GPUTexture;
  destroy: () => void;
};

type RgbaBytes = readonly [number, number, number, number];

type TextureAsset = {
  path: string;
  format: GPUTextureFormat;
};

const FLOOR_TEXTURE_BASE = `${import.meta.env.BASE_URL}textures/Concrete042A/`;

const FLOOR_ASSETS = {
  albedo: {
    path: `${FLOOR_TEXTURE_BASE}Concrete042A_Color.jpg`,
    format: "rgba8unorm-srgb",
  },
  normal: {
    path: `${FLOOR_TEXTURE_BASE}Concrete042A_NormalGL.jpg`,
    format: "rgba8unorm",
  },
  roughness: {
    path: `${FLOOR_TEXTURE_BASE}Concrete042A_Roughness.jpg`,
    format: "rgba8unorm",
  },
} as const satisfies Record<"albedo" | "normal" | "roughness", TextureAsset>;

// Matches the fallback flat floor linear albedo (0.11, 0.105, 0.1) encoded as sRGB.
const PLACEHOLDER_ALBEDO_SRGB_BYTES: RgbaBytes = [93, 91, 89, 255];
const PLACEHOLDER_NORMAL_BYTES: RgbaBytes = [128, 128, 255, 255];
const PLACEHOLDER_ROUGHNESS_BYTES: RgbaBytes = [255, 255, 255, 255];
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

export const createPlaceholderFloorTextures = (device: GPUDevice): FloorTextures => {
  const albedo = createSolidTexture(device, "rgba8unorm-srgb", PLACEHOLDER_ALBEDO_SRGB_BYTES);
  const normal = createSolidTexture(device, "rgba8unorm", PLACEHOLDER_NORMAL_BYTES);
  const roughness = createSolidTexture(device, "rgba8unorm", PLACEHOLDER_ROUGHNESS_BYTES);

  return {
    albedo,
    normal,
    roughness,
    destroy: () => {
      albedo.destroy();
      normal.destroy();
      roughness.destroy();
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

const encodeMipmaps = (
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  pipeline: GPURenderPipeline,
  sampler: GPUSampler,
  texture: GPUTexture,
  mipLevelCount: number,
) => {
  const layout = pipeline.getBindGroupLayout(0);

  for (const level of Array.from({ length: mipLevelCount - 1 }, (_, index) => index + 1)) {
    const bindGroup = device.createBindGroup({
      layout,
      entries: [
        {
          binding: 0,
          resource: texture.createView({ baseMipLevel: level - 1, mipLevelCount: 1 }),
        },
        { binding: 1, resource: sampler },
      ],
    });
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: texture.createView({ baseMipLevel: level, mipLevelCount: 1 }),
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
  encodeMipmaps(device, encoder, pipeline, sampler, texture, mipLevelCount);

  return texture;
};

export const loadFloorTextures = async (device: GPUDevice): Promise<FloorTextures> => {
  const [albedoBitmap, normalBitmap, roughnessBitmap] = await Promise.all([
    fetchImageBitmap(FLOOR_ASSETS.albedo.path),
    fetchImageBitmap(FLOOR_ASSETS.normal.path),
    fetchImageBitmap(FLOOR_ASSETS.roughness.path),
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
    const albedo = uploadMipmappedTexture(
      device,
      encoder,
      srgbPipeline,
      mipmapSampler,
      albedoBitmap,
      FLOOR_ASSETS.albedo.format,
    );
    const normal = uploadMipmappedTexture(
      device,
      encoder,
      unormPipeline,
      mipmapSampler,
      normalBitmap,
      FLOOR_ASSETS.normal.format,
    );
    const roughness = uploadMipmappedTexture(
      device,
      encoder,
      unormPipeline,
      mipmapSampler,
      roughnessBitmap,
      FLOOR_ASSETS.roughness.format,
    );
    device.queue.submit([encoder.finish()]);

    return {
      albedo,
      normal,
      roughness,
      destroy: () => {
        albedo.destroy();
        normal.destroy();
        roughness.destroy();
      },
    };
  } finally {
    albedoBitmap.close();
    normalBitmap.close();
    roughnessBitmap.close();
  }
};
