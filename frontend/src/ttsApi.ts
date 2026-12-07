import { API_BASE } from "./api";
import {
  AudioStudioStem,
  TtsGeneratePayload,
  TtsJob,
  TtsModelInfo,
  TtsStatus,
  ZonosControlsMeta,
} from "./ttsTypes";

async function reqJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, init);
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(errText || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const ttsApi = {
  status: () => reqJson<TtsStatus>("/api/tts/status"),
  zonosControls: () => reqJson<ZonosControlsMeta>("/api/zonos/controls"),
  listModels: () => reqJson<TtsModelInfo[]>("/api/tts/models"),
  downloadModel: (id: string) =>
    reqJson<{ status: string }>(`/api/tts/models/${id}/download`, { method: "POST" }),
  cancelDownload: (id: string) =>
    reqJson<{ status: string }>(`/api/tts/models/${id}/cancel`, { method: "POST" }),
  deleteModel: (id: string) =>
    reqJson<{ status: string }>(`/api/tts/models/${id}`, { method: "DELETE" }),
  unloadModel: () =>
    reqJson<{ status: string; loaded_model_id: string | null; memory_gb: number }>(
      "/api/tts/models/unload",
      { method: "POST" }
    ),
  loadModel: (id: string) =>
    reqJson<{ status: string; loaded_model_id?: string; loading_model_id?: string }>(
      `/api/tts/models/${id}/load`,
      { method: "POST" }
    ),
  listAudioStudioStems: () => reqJson<AudioStudioStem[]>("/api/tts/audio-studio-stems"),

  uploadRefFile: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return reqJson<{ ref_audio_path: string; filename: string; sample_rate: number; duration: number }>(
      "/api/tts/upload-ref",
      { method: "POST", body: form }
    );
  },

  uploadRefPath: (file_path: string) =>
    reqJson<{ ref_audio_path: string; filename: string; sample_rate: number; duration: number }>(
      "/api/tts/upload-ref",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ file_path }),
      }
    ),

  transcribeRef: (ref_audio_path: string) =>
    reqJson<{ ref_text: string; sample_rate: number; duration: number; ref_audio_path: string }>(
      "/api/tts/transcribe-ref",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ref_audio_path }),
      }
    ),

  generate: (payload: TtsGeneratePayload) =>
    reqJson<TtsJob>("/api/tts/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  listJobs: () => reqJson<TtsJob[]>("/api/tts/jobs"),
  getJob: (jobId: string) => reqJson<TtsJob>(`/api/tts/jobs/${jobId}`),
  cancelJob: (jobId: string) =>
    reqJson<TtsJob>(`/api/tts/jobs/${jobId}/cancel`, { method: "POST" }),
  deleteJob: (jobId: string) =>
    reqJson<{ status: string }>(`/api/tts/jobs/${jobId}`, { method: "DELETE" }),
  exportJob: (jobId: string, output_path: string) =>
    reqJson<{ exported_path: string }>(`/api/tts/jobs/${jobId}/export`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ output_path }),
    }),
  audioUrl: (jobId: string) => `${API_BASE}/api/tts/jobs/${jobId}/audio`,
};
