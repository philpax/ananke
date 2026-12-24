import type { StarlightExpressiveCodeOptions } from "@astrojs/starlight/expressive-code";

type CodeTheme = NonNullable<StarlightExpressiveCodeOptions["themes"]>[number];

/// The web UI's syntax colours, following `frontend/src/styles/highlight.css`.
/// The variables hold a value for each colour scheme, so one theme covers both.
/// Comments use the muted colour instead of the faint one, which is too low in
/// contrast for the comments in the config examples.
export const codeTheme: CodeTheme = {
  name: "ananke",
  type: "dark",
  tokenColors: [
    // The colour of everything that no scope below matches.
    { settings: { foreground: "var(--text-body)" } },
    {
      scope: ["comment", "punctuation.definition.comment"],
      settings: { foreground: "var(--text-muted)" },
    },
    {
      scope: ["keyword", "storage", "constant.language", "support.type"],
      settings: { foreground: "var(--syntax-keyword)" },
    },
    {
      scope: ["string", "punctuation.definition.string"],
      settings: { foreground: "var(--syntax-string)" },
    },
    {
      scope: ["constant.numeric"],
      settings: { foreground: "var(--code-number)" },
    },
    {
      scope: [
        "entity.name",
        "entity.other.attribute-name",
        "support.type.property-name",
        "support.function",
        "variable.other",
      ],
      settings: { foreground: "var(--syntax-property)" },
    },
    {
      scope: ["punctuation", "keyword.operator"],
      settings: { foreground: "var(--syntax-punct)" },
    },
  ],
};

/// The parts of a code block around the code. The theme cannot carry these,
/// because it accepts variables only for the syntax colours.
export const codeStyles: StarlightExpressiveCodeOptions["styleOverrides"] = {
  borderColor: "var(--line)",
  borderRadius: "0",
  codeBackground: "var(--tone-panel)",
  codeForeground: "var(--text-body)",
  focusBorder: "var(--accent)",
  frames: {
    frameBoxShadowCssValue: "none",
    inlineButtonBorder: "var(--line-control)",
    inlineButtonForeground: "var(--text-body)",
    tooltipSuccessBackground: "var(--status-ok-bg)",
    tooltipSuccessForeground: "var(--status-ok)",
  },
};
