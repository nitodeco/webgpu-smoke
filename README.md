# WebGPU Smoke

Real-time 3D smoke simulation and volumetric renderer running entirely on the GPU through WebGPU compute shaders.

## Features

- Incompressible Euler solver on a staggered (MAC) grid, so divergence and pressure gradient are exactly consistent
- Second-order MacCormack advection with a min/max limiter and midpoint (RK2) characteristic tracing
- Geometric multigrid pressure projection (red-black Gauss-Seidel smoothing, fused residual restriction, trilinear prolongation) warm-started every step
- Buoyancy from temperature and smoke weight, vorticity confinement, closed floor, open sides and ceiling with an absorbing sponge layer
- Volumetric ray marching with Henyey-Greenstein single scattering, a precomputed half-resolution light volume (key light and sky), incandescence from temperature and smoke shadows on the floor
- Simulation and rendering run in a Web Worker on an `OffscreenCanvas`, keeping the UI thread free
- GPU timings through `timestamp-query` when the adapter supports it

## Requirements

A browser with WebGPU and `OffscreenCanvas` in workers, such as current Chrome, Edge or Safari.

## Development

```sh
pnpm install
pnpm dev      # start the dev server
pnpm check    # format, lint and type-check
pnpm build    # production build into dist/
```

Tooling is [Vite+](https://viteplus.dev) (`vp`), which bundles Vite, Oxlint and Oxfmt. The UI uses Solid 2.

## Controls

- Drag to orbit, scroll to zoom
- The panel adjusts grid resolution, solver iterations, physical parameters and rendering quality

## Layout

```
src/
  App.tsx            Solid UI, forwards input and settings to the worker
  worker.ts          WebGPU device, frame loop, camera and uniforms
  gpu/simulation.ts  Simulation resources and the per-step dispatch list
  gpu/renderer.ts    Light volume and ray-marching passes
  gpu/shaders/       WGSL for every pass
```

## Credits

- Ground concrete texture: [Concrete 042 A](https://ambientcg.com/a/Concrete042A) from [ambientCG](https://ambientcg.com), licensed under [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/).
- Scene obstacle textures: [Plaster 001](https://ambientcg.com/a/Plaster001), [Bricks 059](https://ambientcg.com/a/Bricks059), [Concrete 031](https://ambientcg.com/a/Concrete031) and [Concrete 048](https://ambientcg.com/a/Concrete048) from [ambientCG](https://ambientcg.com), licensed under [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/).

## License

[MIT](LICENSE)
