import type { SatteriProcessorOptions } from "@astrojs/markdown-satteri";
import { statSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { repositoryPages } from "./pages.ts";

const repositoryUrl = "https://github.com/philpax/ananke";

type RepositoryLinksOptions = {
  readonly repository: URL;
  /// The site's base path, without a trailing slash.
  readonly base: string;
};

type MdastPlugin = NonNullable<SatteriProcessorOptions["mdastPlugins"]>[number];

/// Points the relative links in the repository's documents at the page for the
/// target, or at GitHub when the target has no page. A target that does not
/// exist fails the build. Fragments on pages are left to the link validator.
export function repositoryLinks({
  repository,
  base,
}: RepositoryLinksOptions): MdastPlugin {
  const slugs = new Map(
    repositoryPages.map((page) => [
      new URL(page.source, repository).pathname,
      page.slug,
    ]),
  );

  function rewrite(url: string, document: URL): string {
    if (URL.canParse(url) || /^[#/]/.test(url)) {
      return url;
    }
    const target = new URL(url, document);
    const slug = slugs.get(target.pathname);
    if (slug !== undefined) {
      return `${base}/${slug}/${target.hash}`;
    }
    const path = target.pathname.slice(repository.pathname.length);
    const stats = target.pathname.startsWith(repository.pathname)
      ? statSync(fileURLToPath(target), { throwIfNoEntry: false })
      : undefined;
    if (stats === undefined) {
      throw new Error(
        `${fileURLToPath(document)}: the link to ${url} does not match a file in the repository`,
      );
    }
    const view = stats.isDirectory() ? "tree" : "blob";
    return `${repositoryUrl}/${view}/main/${path}${target.hash}`;
  }

  return ({ fileURL }) => {
    if (fileURL === undefined) {
      return undefined;
    }
    return {
      name: "repository-links",
      link(node, context) {
        context.setField(node, "url", rewrite(node.url, fileURL));
      },
      definition(node, context) {
        context.setField(node, "url", rewrite(node.url, fileURL));
      },
    };
  };
}
