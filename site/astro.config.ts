import { satteri } from "@astrojs/markdown-satteri";
import starlight from "@astrojs/starlight";
import { defineConfig } from "astro/config";
import { fileURLToPath } from "node:url";
import starlightLinksValidator from "starlight-links-validator";

import { repositoryLinks } from "./src/repository/links.ts";
import { changelog, sections } from "./src/repository/pages.ts";
import { codeStyles, codeTheme } from "./src/styles/code-theme.ts";

const base = "/ananke";
const repository = new URL("../", import.meta.url);

export default defineConfig({
  site: "https://philpax.github.io",
  base,
  trailingSlash: "always",
  markdown: {
    processor: satteri({
      mdastPlugins: [repositoryLinks({ repository, base })],
      // GitHub renders these files too, and does not turn `--` into a dash.
      features: { smartPunctuation: false },
    }),
  },
  // The documents, the web UI's styles, and its fonts are outside `site/`.
  vite: { server: { fs: { allow: [fileURLToPath(repository)] } } },
  integrations: [
    starlight({
      title: "ananke",
      description:
        "ananke is a GPU/CPU-aware model proxy daemon for running multiple LLMs and other AI tools on one machine.",
      logo: { src: "../frontend/public/favicon.svg", alt: "" },
      social: [
        {
          icon: "github",
          label: "GitHub",
          href: "https://github.com/philpax/ananke",
        },
      ],
      customCss: ["./src/styles/site.css"],
      expressiveCode: {
        themes: [codeTheme],
        styleOverrides: codeStyles,
        defaultProps: { frame: "none" },
        // The checker cannot read variables, so nothing enforces a minimum here.
        // The web UI tests some of these tokens, and the chart ones only at 3:1.
        minSyntaxHighlightingColorContrast: 0,
      },
      // Starlight adds heading links and the like only below its own content
      // directory unless told about others.
      markdown: { processedDirs: [".."] },
      sidebar: [
        ...sections
          .filter((section) => section.pages.length > 0)
          .map((section) => ({
            label: section.label,
            items: section.pages.map((page) => page.slug),
          })),
        changelog.slug,
      ],
      plugins: [starlightLinksValidator()],
    }),
  ],
});
