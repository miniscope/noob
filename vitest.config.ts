import { defaultServerConditions } from "vite";
import { defineConfig } from "vitest/config";

export default defineConfig({
  ssr: {
    resolve: {
      conditions: ["@noob-js/source", ...defaultServerConditions],
    },
  },
  test: {
    include: ["packages/noob-js-*/tests/**/*.test.ts"],
  },
});
