// Typed fetch helpers over the management API. Request + response shapes
// come from `src/api/types.ts`, which is regenerated from the daemon's
// OpenAPI document via `npm run gen-types`.

import type { components, paths } from "./types.ts";

type Schemas = components["schemas"];

export type ServiceSummary = Schemas["ServiceSummary"];
export type ServicesResponse = Schemas["ServicesResponse"];
export type ServiceDetail = Schemas["ServiceDetail"];
export type ServiceStateKind = Schemas["ServiceStateKind"];
export type DisableReason = Schemas["DisableReason"];
export type ContainerDetail = Schemas["ContainerDetail"];
export type RestartEvent = Schemas["RestartEvent"];
export type ReturnWait = Schemas["ReturnWait"];
export type FailureEvent = Schemas["FailureEvent"];
export type FailureKind = Schemas["FailureKind"];
export type RestartsResponse = Schemas["RestartsResponse"];
export type ServiceRestartEntry = Schemas["ServiceRestartEntry"];
export type FailuresResponse = Schemas["FailuresResponse"];
export type ServiceFailureEntry = Schemas["ServiceFailureEntry"];
export type LaunchCommand = Schemas["LaunchCommand"];
export type LaunchCommandResponse = Schemas["LaunchCommandResponse"];
export type ModelInfo = Schemas["ModelInfo"];
export type IkParams = Schemas["IkParams"];
export type RuntimeInfo = Schemas["RuntimeInfo"];
export type ServingConfig = Schemas["ServingConfig"];
export type PlacementConfig = Schemas["PlacementConfig"];
export type CommandDetail = Schemas["CommandDetail"];
export type EstimateSummary = Schemas["EstimateSummary"];
export type PlacementPreview = Schemas["PlacementPreview"];
export type DevicePlacement = Schemas["DevicePlacement"];
export type DeviceFootprint = Schemas["DeviceFootprint"];
export type FitVerdict = Schemas["FitVerdict"];
export type DeviceShortfall = Schemas["DeviceShortfall"];
export type LogLine = Schemas["LogLine"];
export type LogsResponse = Schemas["LogsResponse"];
export type LogPosition = Schemas["LogPosition"];
export type LogStream = Schemas["LogStream"];
export type DeviceSummary = Schemas["DeviceSummary"];
export type DeviceReservation = Schemas["DeviceReservation"];
export type StartResponse = Schemas["StartResponse"];
export type StopResponse = Schemas["StopResponse"];
export type EnableResponse = Schemas["EnableResponse"];
export type DisableResponse = Schemas["DisableResponse"];
export type ConfigResponse = Schemas["ConfigResponse"];
export type ConfigValidateResponse = Schemas["ConfigValidateResponse"];
export type ValidationError = Schemas["ValidationError"];
export type ApiError = Schemas["ApiError"];
export type MetricsResponse = Schemas["MetricsResponse"];
export type MetricBucketResponse = Schemas["MetricBucketResponse"];
export type DeviceSamplesResponse = Schemas["DeviceSamplesResponse"];
export type DeviceSampleResponse = Schemas["DeviceSampleResponse"];
export type DaemonInfoResponse = Schemas["DaemonInfoResponse"];
// `Event` would shadow the DOM type of the same name.
export type DaemonEvent = Schemas["Event"];
export type EventHistory = Schemas["EventHistory"];
export type LiveResource = Schemas["LiveResource"];
export type LiveRequest = Schemas["LiveRequest"];
export type LiveMessage = Schemas["LiveMessage"];
export type LiveData = Schemas["LiveData"];
export type LiveFeed = Schemas["LiveFeed"];
export type LogFeed = Schemas["LogFeed"];
export type ReservationsResponse = Schemas["ReservationsResponse"];
export type ManualReservation = Schemas["ManualReservation"];
export type ServiceReservation = Schemas["ServiceReservation"];
export type CreateReservationRequest = Schemas["CreateReservationRequest"];
export type CreateReservationResponse = Schemas["CreateReservationResponse"];

export type LogsQuery = {
  since?: number;
  until?: number;
  run?: number;
  stream?: LogStream;
  limit?: number;
  before?: string;
};

export type MetricsQuery = {
  service?: string;
  since?: number;
  until?: number;
  bucket?: string;
};

async function getJson<T>(path: string): Promise<T> {
  const resp = await fetch(path, { headers: { accept: "application/json" } });
  if (!resp.ok) throw new Error(await errorMessage(resp));
  return (await resp.json()) as T;
}

async function postJson<T>(path: string, body?: unknown): Promise<T> {
  const resp = await fetch(path, {
    method: "POST",
    headers: {
      accept: "application/json",
      ...(body !== undefined ? { "content-type": "application/json" } : {}),
    },
    ...(body !== undefined ? { body: JSON.stringify(body) } : {}),
  });
  if (!resp.ok && resp.status !== 202)
    throw new Error(await errorMessage(resp));
  return (await resp.json()) as T;
}

async function deleteRequest(path: string): Promise<void> {
  const resp = await fetch(path, { method: "DELETE" });
  if (!resp.ok) throw new Error(await errorMessage(resp));
}

async function errorMessage(resp: Response): Promise<string> {
  const fallback = `${resp.status} ${resp.statusText}`;
  try {
    const body = (await resp.json()) as { error?: unknown };
    const e = body.error;
    if (typeof e === "string") return e;
    if (e && typeof e === "object" && "message" in e) {
      const message = (e as { message?: unknown }).message;
      if (typeof message === "string") return message;
    }
    return fallback;
  } catch {
    return fallback;
  }
}

export type ConfigSaveResult =
  | { kind: "ok" }
  | { kind: "hash_mismatch"; serverHash: string }
  | { kind: "validation_errors"; errors: ValidationError[] }
  | { kind: "error"; message: string };

async function putConfigRaw(
  toml: string,
  hash: string,
): Promise<ConfigSaveResult> {
  const resp = await fetch("/api/config", {
    method: "PUT",
    headers: {
      "content-type": "text/plain",
      "if-match": `"${hash}"`,
    },
    body: toml,
  });
  if (resp.status === 202) return { kind: "ok" };
  if (resp.status === 412) {
    const etag = resp.headers.get("etag");
    const serverHash = etag ? etag.replace(/"/g, "") : "";
    return { kind: "hash_mismatch", serverHash };
  }
  if (resp.status === 422) {
    const body = (await resp.json()) as ConfigValidateResponse;
    return { kind: "validation_errors", errors: body.errors };
  }
  return { kind: "error", message: await errorMessage(resp) };
}

export const api = {
  listServices: () =>
    getJson<
      paths["/api/services"]["get"]["responses"]["200"]["content"]["application/json"]
    >("/api/services"),
  serviceDetail: (name: string) =>
    getJson<ServiceDetail>(`/api/services/${encodeURIComponent(name)}`),
  serviceCommand: (name: string) =>
    getJson<LaunchCommandResponse>(
      `/api/services/${encodeURIComponent(name)}/command`,
    ),
  listDevices: () =>
    getJson<
      paths["/api/devices"]["get"]["responses"]["200"]["content"]["application/json"]
    >("/api/devices"),
  getLogs: (name: string, query: LogsQuery = {}) => {
    const params = new URLSearchParams();
    if (query.since !== undefined) params.set("since", String(query.since));
    if (query.until !== undefined) params.set("until", String(query.until));
    if (query.run !== undefined) params.set("run", String(query.run));
    if (query.stream !== undefined) params.set("stream", query.stream);
    if (query.limit !== undefined) params.set("limit", String(query.limit));
    if (query.before !== undefined) params.set("before", query.before);
    const qs = params.toString();
    const path = `/api/services/${encodeURIComponent(name)}/logs${qs ? `?${qs}` : ""}`;
    return getJson<LogsResponse>(path);
  },
  getConfig: () => getJson<ConfigResponse>("/api/config"),
  validateConfig: (content: string) =>
    postJson<ConfigValidateResponse>("/api/config/validate", { content }),
  putConfig: (toml: string, hash: string) => putConfigRaw(toml, hash),
  getMetrics: (query: MetricsQuery = {}) => {
    const params = new URLSearchParams();
    if (query.service !== undefined) params.set("service", query.service);
    if (query.since !== undefined) params.set("since", String(query.since));
    if (query.until !== undefined) params.set("until", String(query.until));
    if (query.bucket !== undefined) params.set("bucket", query.bucket);
    const qs = params.toString();
    return getJson<MetricsResponse>(`/api/metrics${qs ? `?${qs}` : ""}`);
  },
  getRestarts: (service?: string, since?: number, until?: number) => {
    const params = new URLSearchParams();
    if (service !== undefined) params.set("service", service);
    if (since !== undefined) params.set("since", String(since));
    if (until !== undefined) params.set("until", String(until));
    const qs = params.toString();
    return getJson<RestartsResponse>(`/api/restarts${qs ? `?${qs}` : ""}`);
  },
  getFailures: (service?: string, since?: number, until?: number) => {
    const params = new URLSearchParams();
    if (service !== undefined) params.set("service", service);
    if (since !== undefined) params.set("since", String(since));
    if (until !== undefined) params.set("until", String(until));
    const qs = params.toString();
    return getJson<FailuresResponse>(`/api/failures${qs ? `?${qs}` : ""}`);
  },
  getDeviceSamples: (device?: string, since?: number, until?: number) => {
    const params = new URLSearchParams();
    if (device !== undefined) params.set("device", device);
    if (since !== undefined) params.set("since", String(since));
    if (until !== undefined) params.set("until", String(until));
    const qs = params.toString();
    return getJson<DeviceSamplesResponse>(
      `/api/devices/samples${qs ? `?${qs}` : ""}`,
    );
  },
  getPrometheusMetrics: () => fetch("/metrics").then((r) => r.text()),
  getInfo: () => getJson<DaemonInfoResponse>("/api/info"),
  getEventHistory: () => getJson<EventHistory>("/api/events/history"),
  start: (name: string) =>
    postJson<StartResponse>(`/api/services/${encodeURIComponent(name)}/start`),
  stop: (name: string) =>
    postJson<StopResponse>(`/api/services/${encodeURIComponent(name)}/stop`),
  restart: (name: string) =>
    postJson<StartResponse>(
      `/api/services/${encodeURIComponent(name)}/restart`,
    ),
  enable: (name: string) =>
    postJson<EnableResponse>(
      `/api/services/${encodeURIComponent(name)}/enable`,
    ),
  disable: (name: string) =>
    postJson<DisableResponse>(
      `/api/services/${encodeURIComponent(name)}/disable`,
    ),
  listReservations: () => getJson<ReservationsResponse>("/api/reservations"),
  createReservation: (req: CreateReservationRequest) =>
    postJson<CreateReservationResponse>("/api/reservations", req),
  removeReservation: (id: number) =>
    deleteRequest(`/api/reservations/${String(id)}`),
  liveUrl: () => {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${window.location.host}/api/live`;
  },
};
