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

/// The four Diátaxis kinds, in sidebar order. Every Markdown file in `docs/`
/// has to be listed.
export const sections: readonly Section[] = [
  { label: "Tutorials", pages: [page("tutorials/first-model")] },
  {
    label: "How-to guides",
    pages: [
      page("how-to/containers"),
      page("how-to/nixos"),
      page("how-to/moe-offload"),
      page("how-to/share-settings"),
      page("how-to/rename-service"),
      page("how-to/failed-start"),
    ],
  },
  {
    label: "Reference",
    pages: [
      page("reference/configuration"),
      page("reference/services"),
      page("reference/llama-cpp"),
      page("reference/command"),
      page("reference/containers"),
      page("reference/auto-restart"),
      page("reference/api"),
      page("reference/anankectl"),
    ],
  },
  {
    label: "Explanation",
    pages: [
      page("explanation/memory-model"),
      page("explanation/eviction"),
      page("explanation/auto-restart"),
      page("explanation/containers"),
      page("explanation/comparison"),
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

/// The page for a file in `docs/`, at the same path on the site.
function page(slug: string): RepositoryPage {
  return { source: `docs/${slug}.md`, slug };
}
