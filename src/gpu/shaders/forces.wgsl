@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var curl: texture_3d<f32>;
@group(0) @binding(2) var scalars: texture_3d<f32>;
@group(0) @binding(3) var forces: texture_storage_3d<rgba16float, write>;

const CONFINEMENT_FADE_IN_CELLS = 4.0;

fn magnitude(cell: vec3i, size: vec3i) -> f32 {
  return textureLoad(curl, clamp(cell, vec3i(0), size - 1), 0).w;
}

@compute @workgroup_size(WORKGROUP_SIZE, WORKGROUP_SIZE, WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec3i(textureDimensions(forces));
  let cell = vec3i(id);
  if (!isInside(cell, size)) {
    return;
  }

  let gradient = 0.5 * vec3f(
    magnitude(cell + axis(0u), size) - magnitude(cell - axis(0u), size),
    magnitude(cell + axis(1u), size) - magnitude(cell - axis(1u), size),
    magnitude(cell + axis(2u), size) - magnitude(cell - axis(2u), size),
  );
  let normal = gradient / (length(gradient) + 1.0e-5);
  let distanceToBoundary = f32(min(min(cell, size - 1 - cell).x, min(min(cell, size - 1 - cell).y, min(cell, size - 1 - cell).z)));
  let boundaryFade = saturate(distanceToBoundary / CONFINEMENT_FADE_IN_CELLS);
  let confinement = params.vorticity * boundaryFade * cross(normal, textureLoad(curl, cell, 0).xyz);
  let smoke = textureLoad(scalars, cell, 0);
  let lift = params.buoyancy * (smoke.y - params.densityWeight * smoke.x);
  textureStore(forces, cell, vec4f(confinement + vec3f(0.0, lift, 0.0), 0.0));
}
