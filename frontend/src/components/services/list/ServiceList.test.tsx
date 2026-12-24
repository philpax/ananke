import { act, fireEvent, screen, within } from "@testing-library/react";
import { Route, Routes } from "react-router-dom";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";

import { toggleFavourite } from "../../../api/favourites.ts";
import {
  installLiveFakes,
  renderLive,
  service,
  setServices,
} from "../../../test/renderLive.tsx";
import { ServiceList } from "./ServiceList.tsx";

beforeEach(() => {
  installLiveFakes();
  localStorage.clear();
});
afterEach(() => vi.unstubAllGlobals());

const services = [
  service("qwen", "running", { description: "Code model" }),
  service("bge", "idle", { modality: "embedding" }),
  service("llama", "idle", { listed: false }),
  service("broken", "disabled", {
    disabled_reason: "oom",
    fit_verdict: { kind: "does_not_fit", shortfalls: [] },
  }),
];

function renderList(route = "/") {
  return renderLive(<ServiceList selected={undefined} />, {
    route,
    services,
  });
}

describe("ServiceList", () => {
  it("groups services by state", () => {
    renderList();
    const idle = screen.getByRole("list", { name: "idle" });
    expect(within(idle).getAllByRole("listitem")).toHaveLength(2);
    expect(
      screen
        .getByRole("list", { name: "running" })
        .compareDocumentPosition(idle),
    ).toBe(Node.DOCUMENT_POSITION_FOLLOWING);
  });

  it("shows a disabled service's reason instead of its fit verdict", () => {
    renderList();
    const row = within(screen.getByRole("list", { name: "disabled" }));
    expect(row.getByText("out of memory")).toBeInTheDocument();
    expect(row.queryByText("won't fit")).not.toBeInTheDocument();
  });

  it("shows an unlisted service and marks it", () => {
    renderList();
    const marked = screen
      .getAllByRole("listitem")
      .filter((row) => within(row).queryByText("unlisted") !== null);
    expect(marked).toHaveLength(1);
    expect(
      within(marked[0]!).getByRole("link", { name: "llama" }),
    ).toBeInTheDocument();
  });

  it("tells a fault from an operator's choice by more than colour", () => {
    renderLive(<ServiceList selected={undefined} />, {
      route: "/",
      services: [
        service("broken", "disabled", { disabled_reason: "health_timeout" }),
        service("parked", "disabled", { disabled_reason: "user_disabled" }),
      ],
    });
    expect(screen.getByText("health timeout")).not.toHaveClass("sr-only");
    expect(screen.getByText("by operator")).toHaveClass("sr-only");
    const icon = (label: string) =>
      screen.getByText(label).closest("span:has(svg)")?.querySelector("svg")
        ?.innerHTML;
    expect(icon("health timeout")).toBeDefined();
    expect(icon("by operator")).toBeDefined();
    expect(icon("health timeout")).not.toBe(icon("by operator"));
  });

  it("filters by search and favourites", () => {
    renderList();
    fireEvent.change(
      screen.getByRole("searchbox", { name: "Search services" }),
      {
        target: { value: "code" },
      },
    );
    expect(screen.getAllByRole("listitem")).toHaveLength(1);
    expect(screen.getByRole("link", { name: "qwen" })).toBeInTheDocument();

    fireEvent.change(
      screen.getByRole("searchbox", { name: "Search services" }),
      {
        target: { value: "" },
      },
    );
    act(() => screen.getByRole("button", { name: "Favourite llama" }).click());
    act(() =>
      screen.getByRole("checkbox", { name: "Favourites only" }).click(),
    );
    expect(screen.getAllByRole("listitem")).toHaveLength(1);
    expect(screen.getByRole("link", { name: "llama" })).toBeInTheDocument();
  });

  it("has one tab stop that the arrow keys move", () => {
    renderList();
    const links = screen.getAllByRole("link");
    expect(links.filter((l) => l.tabIndex === 0)).toHaveLength(1);
    const first = links[0]!;
    first.focus();
    fireEvent.keyDown(first, { key: "ArrowDown" });
    expect(document.activeElement).toBe(links[1]);
    expect(links[1]).toHaveAttribute("tabindex", "0");
    fireEvent.keyDown(links[1]!, { key: "End" });
    expect(document.activeElement).toBe(links.at(-1));
  });

  it("navigates on a plain row click, and the controls do not", () => {
    renderLive(
      <>
        <ServiceList selected={undefined} />
        <Routes>
          <Route path="/services/qwen" element={<p>probe</p>} />
        </Routes>
      </>,
      { route: "/", services },
    );
    act(() => screen.getByRole("button", { name: "Favourite qwen" }).click());
    expect(screen.queryByText("probe")).not.toBeInTheDocument();

    const row = screen.getByRole("link", { name: "qwen" }).closest("li");
    act(() => row?.click());
    expect(screen.getByText("probe")).toBeInTheDocument();
  });

  it("colour-codes the memory that won't fit instead of badgeing it", () => {
    renderLive(<ServiceList selected={undefined} />, {
      route: "/",
      services: [
        service("tight", "idle", {
          footprint_devices: [
            { device: "cpu", bytes: 1024 },
            { device: "gpu:0", bytes: 2048 },
          ],
          fit_verdict: {
            kind: "does_not_fit",
            shortfalls: [
              {
                device: "gpu:0",
                available_bytes: 1024,
                requested_bytes: 2048,
              },
            ],
          },
        }),
      ],
    });
    const row = screen.getByRole("link", { name: "tight" }).closest("li");
    expect(screen.queryByText("won't fit")).not.toBeInTheDocument();
    expect(screen.queryByText("needs eviction")).not.toBeInTheDocument();

    const gpu = within(row ?? document.body).getByText("gpu:0");
    const gpuEntry = gpu.parentElement?.parentElement ?? document.body;
    expect(gpuEntry).toHaveClass("text-danger");
    const cpu = within(row ?? document.body).getByText("cpu");
    const cpuEntry = cpu.parentElement?.parentElement ?? document.body;
    expect(cpuEntry).not.toHaveClass("text-danger");
  });

  it("offers no grouping switch when no service has a group", () => {
    renderList();
    expect(
      screen.queryByRole("group", { name: "Grouping" }),
    ).not.toBeInTheDocument();
  });

  it("describes a row's verdict only when the service cannot start freely", () => {
    renderLive(<ServiceList selected={undefined} />, {
      route: "/",
      services: [
        service("fitting", "idle", { fit_verdict: { kind: "fits" } }),
        service("evicting", "idle", {
          fit_verdict: { kind: "needs_eviction", shortfalls: [] },
        }),
        service("blocked", "idle", {
          fit_verdict: { kind: "does_not_fit", shortfalls: [] },
        }),
      ],
    });
    const row = (name: string) => screen.getByRole("link", { name });
    expect(row("fitting")).not.toHaveAccessibleDescription();
    expect(row("evicting")).toHaveAccessibleDescription("needs eviction");
    expect(row("blocked")).toHaveAccessibleDescription(
      "No placement is possible under current conditions.",
    );
    expect(screen.getAllByText("needs eviction")).toHaveLength(1);
  });

  it("carries the time range into service links", () => {
    renderList("/?range=6h");
    expect(screen.getByRole("link", { name: "qwen" })).toHaveAttribute(
      "href",
      "/services/qwen?range=6h",
    );
  });
});

describe("ServiceList with groups", () => {
  // `useStoredValue` mirrors its writes in memory, which clearing the storage
  // does not reach, so a group one test collapses is opened here.
  beforeEach(() => localStorage.setItem("ananke-collapsed-groups", "[]"));

  const grouped = [
    service("base", "running", { group: "Qwen4" }),
    service("long", "idle", { group: "Qwen4/Long context" }),
    service("deep", "failed", { group: "Qwen4/Long context/Experimental" }),
    service("muse", "idle", { group: "Muse" }),
    service("loose", "running"),
  ];
  const renderGrouped = (selected?: string) =>
    renderLive(<ServiceList selected={selected} />, {
      route: "/",
      services: grouped,
    });
  const header = (name: RegExp) => screen.getByRole("button", { name });
  const items = () =>
    [...document.querySelectorAll("[data-list-item]")].map((el) =>
      el.getAttribute("data-list-item"),
    );
  // Favourites live outside the component, so a test hands them back.
  const favourite = (name: string) => {
    toggleFavourite(name);
    onTestFinished(() => act(() => toggleFavourite(name)));
  };
  const search = (value: string) =>
    fireEvent.change(
      screen.getByRole("searchbox", { name: "Search services" }),
      { target: { value } },
    );

  it("nests the groups, with ungrouped services last", () => {
    renderGrouped();
    expect(items()).toEqual([
      "group:Muse",
      "service:muse",
      "group:Qwen4",
      "service:base",
      "group:Qwen4/Long context",
      "service:long",
      "group:Qwen4/Long context/Experimental",
      "service:deep",
      "group:",
      "service:loose",
    ]);
    expect(header(/^Qwen4/)).toHaveTextContent("1 of 3 running");
    expect(header(/^Ungrouped/)).toHaveTextContent("1 of 1 running");
  });

  it("names each row's state, which the headings no longer do", () => {
    renderGrouped();
    expect(screen.getByText("failed")).toBeVisible();
    expect(
      screen.getByRole("link", { name: "deep" }),
    ).toHaveAccessibleDescription("failed");
    // A title on the dot would make a screen reader say the state twice.
    expect(screen.queryByTitle("failed")).not.toBeInTheDocument();
  });

  it("shows a group's fault, its reason, and an unlisted mark in one row", () => {
    renderLive(<ServiceList selected={undefined} />, {
      route: "/",
      services: [
        service("broken", "disabled", {
          group: "Qwen4",
          listed: false,
          disabled_reason: "launch_failed",
        }),
      ],
    });
    const list = screen.getByRole("list", { name: "Qwen4" });
    const row = within(within(list).getByRole("listitem"));
    expect(row.getByText("disabled")).toBeVisible();
    expect(row.getByText("launch failed")).not.toHaveClass("sr-only");
    expect(row.getByText("unlisted")).toBeInTheDocument();
  });

  it("switches to the state groups and remembers it", () => {
    const { unmount } = renderGrouped();
    act(() => screen.getByRole("button", { name: "By state" }).click());
    expect(screen.getByRole("list", { name: "running" })).toBeInTheDocument();
    unmount();
    renderGrouped();
    expect(screen.getByRole("list", { name: "running" })).toBeInTheDocument();
    act(() => screen.getByRole("button", { name: "By group" }).click());
    expect(screen.getByRole("list", { name: "Qwen4" })).toBeInTheDocument();
  });

  it("collapses a group with everything inside it and remembers it", () => {
    const { unmount } = renderGrouped();
    act(() => header(/^Qwen4/).click());
    unmount();
    renderGrouped();
    expect(header(/^Qwen4/)).toHaveAttribute("aria-expanded", "false");
    expect(header(/^Qwen4/)).toHaveTextContent("1 of 3 running");
    expect(items()).toEqual([
      "group:Muse",
      "service:muse",
      "group:Qwen4",
      "group:",
      "service:loose",
    ]);
  });

  it("counts the services that need attention in a collapsed group", () => {
    renderLive(<ServiceList selected={undefined} />, {
      route: "/",
      services: [
        ...grouped,
        service("broken", "disabled", {
          group: "Qwen4",
          disabled_reason: "oom",
        }),
        service("off", "disabled", {
          group: "Muse",
          disabled_reason: "user_disabled",
        }),
      ],
    });
    // Open, the rows say it themselves, except those in the groups that are
    // still collapsed.
    expect(header(/^Qwen4/)).toHaveAccessibleName("Qwen4 1 of 4 running");
    act(() => header(/^Long context/).click());
    expect(header(/^Long context/)).toHaveAccessibleName(
      "Long context 1 service needs attention 0 of 2 running",
    );
    expect(header(/^Qwen4/)).toHaveAccessibleName("Qwen4 1 of 4 running");

    act(() => header(/^Qwen4/).click());
    expect(header(/^Qwen4/)).toHaveAccessibleName(
      "Qwen4 2 services need attention 1 of 4 running",
    );
    act(() => header(/^Muse/).click());
    expect(header(/^Muse/)).toHaveAccessibleName("Muse 0 of 2 running");
  });

  it("opens collapsed groups for a search and closes them after it", () => {
    renderGrouped();
    act(() => header(/^Qwen4/).click());
    search("o");
    expect(items()).toEqual([
      "group:Qwen4",
      "group:Qwen4/Long context",
      "service:long",
      "group:",
      "service:loose",
    ]);
    act(() => header(/^Qwen4/).click());
    expect(items()).toEqual(["group:Qwen4", "group:", "service:loose"]);
    search("lo");
    expect(items()).toContain("service:long");
    search("");
    expect(header(/^Qwen4/)).toHaveAttribute("aria-expanded", "false");
  });

  it("combines search and favourites within the groups", () => {
    favourite("long");
    renderGrouped();
    act(() =>
      screen.getByRole("checkbox", { name: "Favourites only" }).click(),
    );
    search("o");
    expect(items()).toEqual([
      "group:Qwen4",
      "group:Qwen4/Long context",
      "service:long",
    ]);
    expect(header(/^Qwen4/)).toHaveTextContent("0 of 1 running");
  });

  it("moves the arrow keys over headers and past collapsed groups", () => {
    renderGrouped();
    act(() => header(/^Qwen4/).click());
    const press = (key: string) => {
      fireEvent.keyDown(document.activeElement ?? document.body, { key });
      return document.activeElement?.getAttribute("data-list-item");
    };
    screen.getByRole("link", { name: "muse" }).focus();
    expect(press("ArrowDown")).toBe("group:Qwen4");
    expect(press("ArrowDown")).toBe("group:");
    expect(press("End")).toBe("service:loose");
    expect(press("ArrowDown")).toBe("service:loose");
    expect(press("Home")).toBe("group:Muse");
    expect(
      document.querySelectorAll('[data-list-item][tabindex="0"]'),
    ).toHaveLength(1);
  });

  it("puts the tab stop on the collapsed group around the selection", () => {
    localStorage.setItem("ananke-collapsed-groups", '["Qwen4/Long context"]');
    renderGrouped("deep");
    expect(header(/^Long context/)).toHaveAttribute("tabindex", "0");
    expect(header(/^Long context/)).toHaveAttribute("aria-current", "true");
    act(() => header(/^Long context/).click());
    expect(header(/^Long context/)).not.toHaveAttribute("aria-current");
    expect(screen.getByRole("link", { name: "deep" })).toHaveAttribute(
      "aria-current",
      "page",
    );
  });

  it("does not mark a header for a selection that is filtered out", () => {
    localStorage.setItem("ananke-collapsed-groups", '["Qwen4"]');
    favourite("long");
    renderGrouped("deep");
    expect(header(/^Qwen4/)).toHaveAttribute("aria-current", "true");
    act(() =>
      screen.getByRole("checkbox", { name: "Favourites only" }).click(),
    );
    expect(items()).toEqual(["group:Qwen4"]);
    expect(header(/^Qwen4/)).not.toHaveAttribute("aria-current");
  });

  it("scrolls to what stands for the selection once the list loads", async () => {
    // jsdom lays nothing out, so it has no `scrollIntoView` to spy on.
    const scrolled: unknown[] = [];
    Element.prototype.scrollIntoView = function (this: Element) {
      scrolled.push(this);
    };
    onTestFinished(() => {
      Reflect.deleteProperty(Element.prototype, "scrollIntoView");
    });

    const first = renderLive(<ServiceList selected="deep" />);
    expect(scrolled).toEqual([]);
    await setServices(first.client, grouped);
    // The whole row, whose state and footprint are below the name.
    const row = screen.getByRole("link", { name: "deep" }).closest("li");
    expect(scrolled).toEqual([row]);
    expect(within(row!).getByText("failed")).toBeVisible();
    first.unmount();

    localStorage.setItem("ananke-collapsed-groups", '["Qwen4"]');
    const second = renderLive(<ServiceList selected="deep" />);
    await setServices(second.client, grouped);
    expect(scrolled).toEqual([row, header(/^Qwen4/)]);
  });

  it("moves the tab stop to whatever was clicked last", () => {
    renderGrouped();
    // A browser focuses what it clicks; jsdom's `click` does not.
    const click = (element: HTMLElement) =>
      act(() => {
        element.focus();
        element.click();
      });
    const tabStops = () =>
      [...document.querySelectorAll('[data-list-item][tabindex="0"]')].map(
        (el) => el.getAttribute("data-list-item"),
      );
    click(header(/^Qwen4/));
    expect(tabStops()).toEqual(["group:Qwen4"]);
    click(screen.getByRole("link", { name: "muse" }));
    expect(tabStops()).toEqual(["service:muse"]);

    // The rest of a row is not focusable, so the click hands focus over.
    const loose = screen.getByRole("link", { name: "loose" });
    act(() => loose.closest("li")?.click());
    expect(loose).toHaveFocus();
    expect(tabStops()).toEqual(["service:loose"]);
  });
});
