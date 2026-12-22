import {
  ExportRequest,
  HealthStatus,
  ModelInfo,
  ModelsDirSettings,
  PipelineProgressEvent,
  ProcessParams,
  StemFormat,
  StemHandoffResponse,
  StemMode,
  StemProgressEvent,
  StemQuality,
  StemUploadResponse,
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

  stemsUploadByPath: (file_path: string) =>
    reqJson<StemUploadResponse>("/api/stems/upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ file_path }),
    }),

  stemsUploadFile: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return reqJson<StemUploadResponse>("/api/stems/upload", {
      method: "POST",
      body: form,
    });
  },

  stemsSeparate: (
    jobId: string,
    payload: {
      mode: StemMode;
      quality: StemQuality;
      output_format: StemFormat;
      deformer_overlap?: number;
      deformer_batch_size?: number;
      deformer_stems?: string[];
    }
  ) =>
    reqJson<{ status: string; job_id: string }>(`/api/stems/${jobId}/separate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  stemsSubscribe: (
    jobId: string,
    onEvent: (ev: StemProgressEvent) => void
  ): EventSource => {
    const es = new EventSource(`${API_BASE}/api/stems/${jobId}/events`);
    es.onmessage = (ev) => {
      try {
        onEvent(JSON.parse(ev.data) as StemProgressEvent);
      } catch {
        // ignore malformed frame
      }
    };
    return es;
  },

  stemsAudioUrl: (jobId: string, stemId: string) =>
    `${API_BASE}/api/stems/${jobId}/audio/${stemId}`,

  stemsExport: (
    jobId: string,
    payload: { stem_ids: string[]; output_dir: string; format: StemFormat }
  ) =>
    reqJson<{ exported_files: string[] }>(`/api/stems/${jobId}/export`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  stemsSendToVoice: (jobId: string, stem_id: string) =>
    reqJson<StemHandoffResponse>(`/api/stems/${jobId}/send-to-voice`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ stem_id }),
    }),
};
