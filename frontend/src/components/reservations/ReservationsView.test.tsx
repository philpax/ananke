import { act, fireEvent, screen, within } from "@testing-library/react";
import type { QueryClient } from "@tanstack/react-query";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { DeviceSummary, ReservationsResponse } from "../../api/client.ts";
import { installLiveFakes, renderLive } from "../../test/renderLive.tsx";
import { ReservationsView } from "./ReservationsView.tsx";

beforeEach(installLiveFakes);

const GIB = 1024 ** 3;

const devices: DeviceSummary[] = [
  {
    id: "gpu:0",
    name: "RTX 3090",
    total_bytes: 24 * GIB,
    free_bytes: 6 * GIB,
    reservations: [
      { service: "qwen", bytes: 4 * GIB, elastic: false },
      {
        service: "reservation:3",
        reservation: 3,
        bytes: 12 * GIB,
        elastic: false,
      },
    ],
  },
];

const reservations: ReservationsResponse = {
  manual: [
    {
      id: 3,
      label: "train",
      created_at_ms: Date.now() - 60_000,
      devices: { "gpu:0": 12 * GIB },
    },
  ],
  services: [
    {
      service: "qwen",
      state: "running",
      inflight_count: 0,
      devices: { "gpu:0": 4 * GIB },
    },
  ],
};

/// Answers requests of `method` with `body`; every other request hangs.
function answer(method: string, status: number, body: unknown) {
  vi.mocked(fetch).mockImplementation((_, init) =>
    init?.method === method
      ? Promise.resolve(
          new Response(status === 204 ? null : JSON.stringify(body), {
            status,
          }),
        )
      : new Promise<never>(() => {}),
  );
}

/// How many requests of `method` were sent.
function sent(method: string): number {
  return vi.mocked(fetch).mock.calls.filter(([, i]) => i?.method === method)
    .length;
}

async function click(name: string) {
  const button = screen.getByRole("button", { name });
  // A pointer focuses the button it presses, and `click` alone does not.
  await act(async () => {
    button.focus();
    button.click();
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

async function setReservations(
  { client }: { readonly client: QueryClient },
  data: ReservationsResponse,
) {
  await act(async () => {
    client.setQueryData(["reservations"], data);
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

async function renderView(data: ReservationsResponse = reservations) {
  const view = renderLive(<ReservationsView />, {
    route: "/reservations",
    devices,
  });
  await act(async () => {
    view.client.setQueryData(["reservations"], data);
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
  return view;
}

function panel(heading: string): HTMLElement {
  const section = screen
    .getByRole("heading", { name: heading })
    .closest("section");
  if (!section) throw new Error(`no panel headed ${heading}`);
  return section;
}

describe("ReservationsView", () => {
  it("shows each device's split and both kinds of reservation", async () => {
    await renderView();
    const split =
      "4.00 GiB services · 12.00 GiB reserved · 8.00 GiB unreserved of 24.00 GiB";
    expect(panel("Devices")).toHaveTextContent(split);
    const bar = screen.getByRole("img", { name: `gpu:0: ${split}` });
    // Each swatch has the colour of its part of the bar, in the same order.
    const colour = (el: Element) => /\bbg-\S+/.exec(el.className)?.[0];
    const swatches = panel("Devices").querySelectorAll("[aria-hidden]");
    expect([...swatches].map(colour)).toEqual([...bar.children].map(colour));
    expect(new Set([...swatches].map(colour)).size).toBe(2);
    const manual = panel("Manual reservations");
    expect(within(manual).getByText("train")).toBeInTheDocument();
    expect(
      within(manual).getByRole("button", { name: "Remove reservation train" }),
    ).toBeInTheDocument();
    const services = panel("Services");
    expect(
      within(services).getByRole("link", { name: "qwen" }),
    ).toHaveAttribute("href", "/services/qwen");
    expect(
      within(services).getByRole("button", { name: "Stop qwen" }),
    ).toBeInTheDocument();
  });

  it("says when there are no manual reservations", async () => {
    await renderView({ manual: [], services: [] });
    expect(screen.getByText("No manual reservations.")).toBeInTheDocument();
  });

  it("checks the form before sending it", async () => {
    await renderView();
    fireEvent.click(screen.getByRole("button", { name: "New reservation" }));
    fireEvent.click(screen.getByRole("button", { name: "Reserve" }));
    expect(screen.getByRole("alert")).toHaveTextContent(
      "Enter an amount for at least one device.",
    );
    expect(vi.mocked(fetch)).not.toHaveBeenCalledWith(
      "/api/reservations",
      expect.objectContaining({ method: "POST" }),
    );
  });

  it("keeps the focus on what the operator is doing with the form", async () => {
    const view = await renderView();
    const open = () => screen.getByRole("button", { name: "New reservation" });
    expect(document.body).toHaveFocus();

    await click("New reservation");
    expect(screen.getByRole("textbox", { name: "Label" })).toHaveFocus();
    await click("Cancel");
    expect(open()).toHaveFocus();

    const placed = { ...reservations.manual[0], id: 4, label: "bench" };
    answer("POST", 201, { reservation: placed, evicted: [] });
    await click("New reservation");
    fireEvent.change(
      screen.getByRole("textbox", { name: "GiB to reserve on gpu:0" }),
      { target: { value: "2" } },
    );
    await click("Reserve");
    expect(open()).toHaveFocus();
    view.unmount();
  });

  describe("when the reservation with the focus goes away", () => {
    const rows = [1, 2, 3].map((id) => ({
      id,
      label: `job ${id}`,
      created_at_ms: 0,
      devices: { "gpu:0": GIB },
    }));
    const without = (...ids: number[]) => ({
      manual: rows.filter((r) => !ids.includes(r.id)),
      services: [],
    });
    const remove = (id: number) =>
      screen.getByRole("button", { name: `Remove reservation job ${id}` });

    it("focuses the next one, or the one before the last", async () => {
      const view = await renderView(without());
      answer("DELETE", 204, null);
      await click("Remove reservation job 2");
      expect(remove(2)).toHaveFocus();
      await setReservations(view, without(2));
      expect(remove(3)).toHaveFocus();
      await click("Remove reservation job 3");
      await setReservations(view, without(2, 3));
      expect(remove(1)).toHaveFocus();
    });

    it("does the same when another client removes it", async () => {
      const view = await renderView(without());
      act(() => remove(1).focus());
      await setReservations(view, without(1));
      expect(remove(2)).toHaveFocus();
    });

    it("leaves the focus alone if it is elsewhere", async () => {
      const view = await renderView(without());
      act(() => remove(1).focus());
      const open = screen.getByRole("button", { name: "New reservation" });
      act(() => open.focus());
      await setReservations(view, without(1));
      expect(open).toHaveFocus();
    });

    it("stays on the button while removing, and if that fails", async () => {
      await renderView(without());
      await click("Remove reservation job 1");
      // A disabled button would lose the focus, though not in jsdom.
      expect(remove(1)).toBeEnabled();
      expect(remove(1)).toHaveAttribute("aria-disabled", "true");
      await click("Remove reservation job 1");
      expect(sent("DELETE")).toBe(1);

      answer("DELETE", 500, {
        error: { code: "persist_failed", message: "x" },
      });
      await click("Remove reservation job 2");
      expect(screen.getByRole("alert")).toBeInTheDocument();
      expect(remove(2)).toHaveFocus();
      expect(remove(2)).toHaveAttribute("aria-disabled", "false");
    });

    it("does not go on to the next one while Enter is held down", async () => {
      await renderView(without());
      const held = { key: "Enter", repeat: true };
      expect(fireEvent.keyDown(remove(1), { key: "Enter" })).toBe(true);
      expect(fireEvent.keyDown(remove(1), held)).toBe(false);
      expect(fireEvent.keyDown(remove(1), { ...held, key: "Tab" })).toBe(true);
    });

    it("ignores the rest of a double-click, which hits the next one", async () => {
      const view = await renderView(without());
      answer("DELETE", 204, null);
      const clickOn = (id: number, detail: number) =>
        act(async () => {
          fireEvent.click(remove(id), { detail });
          await new Promise((resolve) => setTimeout(resolve, 0));
        });
      await clickOn(1, 1);
      await setReservations(view, without(1));
      await clickOn(2, 2);
      expect(sent("DELETE")).toBe(1);

      await clickOn(2, 1);
      expect(sent("DELETE")).toBe(2);
      await setReservations(view, without(1, 2));
      // A key or a screen reader.
      await clickOn(3, 0);
      expect(sent("DELETE")).toBe(3);
    });

    it("focuses the next one while the window is in the background", async () => {
      const view = await renderView(without());
      act(() => remove(1).focus());
      // The window takes the focus away but the button stays active.
      fireEvent.blur(remove(1));
      expect(document.activeElement).toBe(remove(1));
      await setReservations(view, without(1));
      expect(remove(2)).toHaveFocus();
    });
  });

  it("does not open the form again while Enter is held down", async () => {
    await renderView();
    const open = screen.getByRole("button", { name: "New reservation" });
    expect(fireEvent.keyDown(open, { key: "Enter" })).toBe(true);
    expect(fireEvent.keyDown(open, { key: "Enter", repeat: true })).toBe(false);
  });

  it("moves the focus to the list when a reservation is removed", async () => {
    const view = await renderView();
    answer("DELETE", 204, null);
    await click("Remove reservation train");
    await setReservations(view, { ...reservations, manual: [] });
    expect(
      screen.getByRole("group", { name: "Manual reservations" }),
    ).toHaveFocus();
  });

  it("says what was placed until it is removed again", async () => {
    const view = await renderView();
    const placed = { id: 4, created_at_ms: 0, devices: { "gpu:0": 2 * GIB } };
    answer("POST", 201, { reservation: placed, evicted: ["qwen"] });
    await click("New reservation");
    fireEvent.change(
      screen.getByRole("textbox", { name: "GiB to reserve on gpu:0" }),
      { target: { value: "2" } },
    );
    await click("Reserve");
    await setReservations(view, {
      ...reservations,
      manual: [...reservations.manual, placed],
    });
    const text = "Reserved #4; stopping qwen.";
    expect(screen.getByText(text)).toBeInTheDocument();

    await setReservations(view, reservations);
    expect(screen.queryByText(text)).not.toBeInTheDocument();
  });

  it("ties a problem to the field that has it", async () => {
    await renderView();
    await click("New reservation");
    const amount = screen.getByRole("textbox", {
      name: "GiB to reserve on gpu:0",
    });
    expect(amount).toBeValid();
    for (const [value, problem] of [
      ["", "Enter an amount for at least one device."],
      ["x", "The amount for gpu:0 must be a positive number of GiB."],
      ["25", "The amount for gpu:0 is more than the device holds."],
    ] as const) {
      fireEvent.change(amount, { target: { value } });
      await click("Reserve");
      expect(amount).toBeInvalid();
      expect(amount).toHaveAccessibleDescription(problem);
    }
  });

  it("gives the id of a reservation once", async () => {
    await renderView({
      manual: [{ id: 5, created_at_ms: 0, devices: { "gpu:0": GIB } }],
      services: [],
    });
    expect(
      within(panel("Manual reservations")).getAllByText(/#5/),
    ).toHaveLength(1);
  });

  describe("when the daemon refuses", () => {
    const amount = () =>
      screen.getByRole("textbox", { name: "GiB to reserve on gpu:0" });
    const reserve = () => screen.getByRole("button", { name: /^Reserv/ });

    async function open(value: string) {
      await renderView();
      await click("New reservation");
      fireEvent.change(amount(), { target: { value } });
    }

    it("keeps the button usable, and sends one request at a time", async () => {
      await open("20");
      await act(async () => {
        reserve().click();
        reserve().click();
        await new Promise((resolve) => setTimeout(resolve, 0));
      });
      // A disabled button would lose the focus, though not in jsdom.
      expect(reserve()).toBeEnabled();
      expect(reserve()).toHaveAttribute("aria-disabled", "true");
      await click("Reserving…");
      expect(sent("POST")).toBe(1);
    });

    it("is not asked again while Enter is held down", async () => {
      await open("20");
      const held = { key: "Enter", repeat: true };
      for (const el of [amount(), reserve()]) {
        expect(fireEvent.keyDown(el, { key: "Enter" })).toBe(true);
        expect(fireEvent.keyDown(el, held)).toBe(false);
      }
      expect(fireEvent.keyDown(amount(), { ...held, key: "1" })).toBe(true);
    });

    it("can be asked again, and the last answer goes away", async () => {
      await open("20");
      const error = { code: "reservation_no_fit", message: "cannot fit" };
      answer("POST", 409, { error });
      await click("Reserve");
      expect(screen.getByRole("alert")).toHaveTextContent("cannot fit");
      expect(reserve()).toHaveFocus();
      await click("Reserve");
      expect(sent("POST")).toBe(2);

      fireEvent.change(amount(), { target: { value: "" } });
      await click("Reserve");
      expect(screen.getByRole("alert")).toHaveTextContent(
        "Enter an amount for at least one device.",
      );
    });
  });
});
