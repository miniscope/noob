import { mergeConfig } from "vite";
import { resolve } from "node:path";

import baseConfig from "./vite.config.base.ts";

// The npm package: dependencies stay imports for the consumer's bundler to resolve.
export default mergeConfig(baseConfig, {
  build: {
    lib: {
      entry: resolve(__dirname, "src/main.tsx"),
      fileName: "index",
      cssFileName: "style",
    },
    outDir: resolve(__dirname, "dist"),
    rolldownOptions: {
      external: [
        /^react($|\/)/,
        /^react-dom($|\/)/,
        /^@xyflow\//,
        /^elkjs($|\/)/,
        /^@noob-js\//,
      ],
    },
  },
});
