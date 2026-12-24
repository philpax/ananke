import { docsLoader } from "@astrojs/starlight/loaders";
import type { Loader, LoaderContext } from "astro/loaders";
import { readFile, readdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";

import { repositoryPages, type RepositoryPage } from "./pages.ts";

/// Loads Starlight's own content directory, then the documents that live
/// elsewhere in the repository, which are read in place rather than copied.
export function repositoryDocsLoader(): Loader {
  return {
    name: "repository-docs-loader",
    load: async (context) => {
      const repository = new URL("../", context.config.root);
      await docsLoader().load(context);
      await checkEveryDocumentIsListed(repository);
      for (const page of repositoryPages) {
        await loadPage(context, repository, page);
      }
      watchPages(context, repository);
    },
  };
}

async function checkEveryDocumentIsListed(repository: URL): Promise<void> {
  const listed = new Set(repositoryPages.map((page) => page.source));
  const files = await readdir(new URL("docs/", repository), {
    recursive: true,
  });
  const missing = files
    .filter((file) => file.endsWith(".md"))
    .map((file) => `docs/${file}`)
    .filter((source) => !listed.has(source));
  if (missing.length > 0) {
    throw new Error(
      `documents missing from site/src/repository/pages.ts: ${missing.join(", ")}`,
    );
  }
}

async function loadPage(
  context: LoaderContext,
  repository: URL,
  { source, slug }: RepositoryPage,
): Promise<void> {
  const fileURL = new URL(source, repository);
  const contents = await readFile(fileURL, "utf-8");
  const { title, body } = splitTitle(source, contents);
  const data = await context.parseData({
    id: slug,
    data: { title },
    filePath: fileURLToPath(fileURL),
  });
  // The link validator derives a page's address from its path below Starlight's
  // content directory unless the frontmatter has a slug.
  const rendered = await context.renderMarkdown(
    `---\nslug: ${slug}\n---${body}`,
    { fileURL },
  );
  context.store.set({
    id: slug,
    data,
    body,
    filePath: `../${source}`,
    digest: context.generateDigest(contents),
    rendered,
    // Astro resolves only the images listed here. Without the list, an image
    // renders with no `src`, and a missing file goes unnoticed.
    assetImports: rendered.metadata?.imagePaths ?? [],
  });
}

/// Starlight renders the title itself, so the document's own heading comes out
/// of the body. The line break after it stays, which keeps the line numbers in
/// link errors correct.
function splitTitle(
  source: string,
  contents: string,
): { readonly title: string; readonly body: string } {
  const match = /^# (?<title>.+)(?<body>\n[^]*)$/.exec(contents);
  const title = match?.groups?.["title"];
  const body = match?.groups?.["body"];
  if (title === undefined || body === undefined) {
    throw new Error(`${source}: the first line has to be a "# " heading`);
  }
  return { title, body };
}

function watchPages(context: LoaderContext, repository: URL): void {
  const { watcher } = context;
  if (watcher === undefined) {
    return;
  }
  const pages = new Map(
    repositoryPages.map((page) => [
      fileURLToPath(new URL(page.source, repository)),
      page,
    ]),
  );
  watcher.add([...pages.keys()]);
  watcher.on("change", (path) => {
    const page = pages.get(path);
    if (page !== undefined) {
      loadPage(context, repository, page).catch((error: unknown) => {
        context.logger.error(`failed to reload ${page.source}: ${error}`);
      });
    }
  });
}
