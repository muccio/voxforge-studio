import {
  ExportRequest,
  HealthStatus,
  ModelInfo,
  ModelsDirSettings,
  PipelineProgressEvent,
  ProcessParams,
  TrackKey,
  UploadResponse,
} from "./types";

export const API_BASE = "http://127.0.0.1:18421";

async function reqJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, init);
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(errText || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => reqJson<HealthStatus>("/api/health"),

  getModelsDir: () => reqJson<ModelsDirSettings>("/api/settings/models-dir"),

  setModelsDir: (models_dir: string) =>
    reqJson<ModelsDirSettings & { models: ModelInfo[] }>("/api/settings/models-dir", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ models_dir }),
    }),

  listModels: () => reqJson<ModelInfo[]>("/api/models"),

  downloadModel: (id: string) =>
    reqJson<{ status: string }>(`/api/models/${id}/download`, { method: "POST" }),

  downloadMissingModel: (id: string) =>
    reqJson<{ status: string }>(`/api/models/${id}/download-missing`, { method: "POST" }),

  cancelModel: (id: string) =>
    reqJson<{ status: string }>(`/api/models/${id}/cancel`, { method: "POST" }),

  deleteModel: (id: string) =>
    reqJson<{ status: string }>(`/api/models/${id}`, { method: "DELETE" }),

  subscribeModels: (onUpdate: (models: ModelInfo[]) => void): EventSource => {
    const es = new EventSource(`${API_BASE}/api/models/events`);
    es.onmessage = (ev) => {
      try {
        onUpdate(JSON.parse(ev.data) as ModelInfo[]);
      } catch {
        // ignore malformed frame
      }
    };
    return es;
  },

  uploadByPath: (file_path: string) =>
    reqJson<UploadResponse>("/api/jobs/upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ file_path }),
    }),

  uploadFile: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return reqJson<UploadResponse>("/api/jobs/upload", {
      method: "POST",
      body: form,
    });
  },

  processJob: (jobId: string, params: ProcessParams) =>
    reqJson<{ status: string }>(`/api/jobs/${jobId}/process`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    }),

  subscribeJob: (
    jobId: string,
    onEvent: (ev: PipelineProgressEvent) => void
  ): EventSource => {
    const es = new EventSource(`${API_BASE}/api/jobs/${jobId}/events`);
    es.onmessage = (ev) => {
      try {
        onEvent(JSON.parse(ev.data) as PipelineProgressEvent);
      } catch {
        // ignore malformed frame
      }
    };
    return es;
  },

  audioUrl: (jobId: string, track: TrackKey) =>
    `${API_BASE}/api/jobs/${jobId}/audio/${track}`,

  exportJob: (jobId: string, payload: ExportRequest) =>
    reqJson<{ exported_files: string[] }>(`/api/jobs/${jobId}/export`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
};
