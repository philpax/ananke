// Device identity as the placement engine names it: "cpu" for host memory,
// "gpu:N" for card N. One contract for every parser and label in the UI.

export type DeviceIdentity =
  | { readonly kind: "gpu"; readonly index: number }
  | { readonly kind: "cpu" };

const GPU_PREFIX = "gpu:";

export function parseDeviceId(id: string): DeviceIdentity | undefined {
  if (id === "cpu") return { kind: "cpu" };
  if (!id.startsWith(GPU_PREFIX)) return undefined;
  const index = id.slice(GPU_PREFIX.length);
  return /^\d+$/.test(index)
    ? { kind: "gpu", index: Number(index) }
    : undefined;
}
