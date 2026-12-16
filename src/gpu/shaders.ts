const SOURCE_BY_PATH = import.meta.glob<string>("./shaders/*.wgsl", {
  query: "?raw",
  import: "default",
  eager: true,
});

export const getShaderSource = (name: string) => {
  const maybeSource = SOURCE_BY_PATH[`./shaders/${name}.wgsl`];

  if (maybeSource === undefined) {
    throw new Error(`Unknown shader "${name}"`);
  }

  return maybeSource;
};
