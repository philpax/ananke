/// A document in the repository and the page that shows it.
export type RepositoryPage = {
  /// The path from the repository root.
  readonly source: string;
  /// The path of the page below the site's base, without outer slashes.
  readonly slug: string;
};

export type Section = {
  readonly label: string;
  readonly pages: readonly RepositoryPage[];
};

/// The four Diátaxis kinds, in sidebar order. A section with no pages is left
/// out of the sidebar. Every Markdown file in `docs/` has to be listed.
export const sections: readonly Section[] = [
  { label: "Tutorials", pages: [] },
  { label: "How-to guides", pages: [] },
  {
    label: "Reference",
    pages: [
      { source: "docs/configuration.md", slug: "reference/configuration" },
      { source: "docs/api.md", slug: "reference/api" },
    ],
  },
  {
    label: "Explanation",
    pages: [
      { source: "docs/auto-restart.md", slug: "explanation/auto-restart" },
      { source: "docs/memory-model.md", slug: "explanation/memory-model" },
    ],
  },
];

export const changelog: RepositoryPage = {
  source: "CHANGELOG.md",
  slug: "changelog",
};

export const repositoryPages: readonly RepositoryPage[] = [
  ...sections.flatMap((section) => section.pages),
  changelog,
];
