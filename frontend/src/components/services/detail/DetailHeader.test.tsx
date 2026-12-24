import { act, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  installLiveFakes,
  renderLive,
  service,
} from "../../../test/renderLive.tsx";
import { DetailHeader, type HeaderService } from "./DetailHeader.tsx";

beforeEach(installLiveFakes);
afterEach(() => vi.unstubAllGlobals());

function renderHeader(svc: HeaderService = service("qwen")) {
  return renderLive(<DetailHeader service={svc} titleId="title" />);
}

describe("DetailHeader", () => {
  it("offers Enable for a disabled service without offering Start", () => {
    renderHeader(
      service("qwen", "disabled", { disabled_reason: "health_timeout" }),
    );
    expect(screen.getByRole("button", { name: "Enable" })).toBeEnabled();
    expect(
      screen.queryByRole("button", { name: "Start" }),
    ).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Chat/ })).toBeDisabled();
  });

  it("orders the lifecycle controls with the separators after disable", () => {
    renderHeader(service("qwen", "running"));
    const stop = screen.getByRole("button", { name: "Stop" });
    const restart = screen.getByRole("button", { name: "Restart" });
    const disable = screen.getByRole("button", { name: "Disable" });
    const open = screen.getByRole("link", { name: /Open/ });
    const chat = screen.getByRole("link", { name: /^Chat/ });
    const before = (a: HTMLElement, b: HTMLElement) =>
      (a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0;
    expect(before(stop, restart)).toBe(true);
    expect(before(restart, disable)).toBe(true);
    expect(before(disable, open)).toBe(true);
    expect(before(open, chat)).toBe(true);
  });

  it("hides a description that repeats the model path", () => {
    const model = {
      architecture: "llama",
      file_name: "org/model.gguf",
      has_mmproj: false,
      shard_count: 1,
      total_tensor_bytes: 1,
    };
    renderHeader({
      ...service("qwen", "running", { description: "org/model.gguf" }),
      model_info: model,
    });
    expect(screen.queryByText("org/model.gguf")).not.toBeInTheDocument();
    renderHeader({
      ...service("qwen", "running", { description: "A local model" }),
      model_info: model,
    });
    expect(screen.getByText("A local model")).toBeInTheDocument();

    renderHeader(service("qwen", "running", { description: "qwen" }));
    expect(
      screen.queryByText("qwen", { selector: "p" }),
    ).not.toBeInTheDocument();
  });

  it("shows a start the daemon could not perform as an error", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(() =>
        Promise.resolve(
          new Response(
            JSON.stringify({
              status: "unavailable",
              error: {
                code: "insufficient_capacity",
                message: "no device has room",
                type: "server_error",
              },
            }),
            { status: 202 },
          ),
        ),
      ),
    );
    renderHeader();
    await act(async () => {
      screen.getByRole("button", { name: "Start" }).click();
    });
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "no device has room",
    );
  });

  it("marks an unlisted service and still offers chat", () => {
    renderHeader(service("qwen", "idle", { listed: false }));
    expect(screen.getByText("unlisted")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /^Chat/ })).toBeInTheDocument();
  });

  it("does not offer chat for a service outside the OpenAI API", () => {
    renderHeader(
      service("comfy", "idle", { openai_compat: false, listed: false }),
    );
    expect(screen.queryByText("unlisted")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Chat/ })).toBeDisabled();
    expect(
      screen.getByText("Not on the OpenAI API, so it cannot be chatted with."),
    ).toBeInTheDocument();
  });
});
