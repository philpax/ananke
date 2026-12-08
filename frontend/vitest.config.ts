import { defineConfig } from "vitest/config";

// Minimal Vitest config. Component tests run in jsdom and Vitest transforms
// their TSX, so the react/tailwind plugins in `vite.config.ts` (the app
// build) aren't repeated here. Vitest takes Vite as a peer dependency, so it
// uses the project's Vite rather than a bundled copy.
export default defineConfig({
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    include: ["src/**/*.test.{ts,tsx}"],
    // The token tests read `tokens.css?raw` and `theme.css?raw`; Vitest
    // stubs CSS to an empty string unless the file is let through.
    css: { include: [/styles\/tokens\.css/, /styles\/theme\.css/] },
  },
});
