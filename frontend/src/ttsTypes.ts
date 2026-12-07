export type TtsMode = "standard" | "voice_design" | "clone";

export interface TtsTag {
  label: string;
  snippet: string;
  category: "speaker" | "emotion" | "pause" | "rhythm";
}

export interface TtsVoicePreset {
  label: string;
  prompt: string;
}

export interface TtsStatus {
  available: boolean;
  python_path: string | null;
  error: string | null;
  models_dir: string;
  loaded_model_id: string | null;
  loading_model_id?: string | null;
  loading_message?: string;
  loading_progress?: number;
  memory_gb: number;
  worker_running: boolean;
}

export interface TtsModelInfo {
  id: string;
  name: string;
  repo_id: string;
  license: string;
  sample_rate: number;
  ram_gb_estimate: number;
  expected_mb: number;
  recommended: boolean;
  supports_standard: boolean;
  supports_cloning: boolean;
  supports_voice_design: boolean;
  supports_multi_speaker: boolean;
  supports_inline_pauses: boolean;
  min_ref_sample_rate: number;
  description: string;
  tags?: TtsTag[];
  voice_design_presets?: TtsVoicePreset[];
  voices?: string[];
  status: "installed" | "not_installed" | "downloading";
  installed: boolean;
  downloading: boolean;
  progress: number;
  error?: string | null;
  size_mb: number;
  disk_size_mb: number;
  path: string;
  loaded: boolean;
}

export interface TtsJob {
  job_id: string;
  model_id: string;
  model_name: string;
  status: "queued" | "running" | "done" | "error" | "cancelled";
  progress: number;
  message: string;
  error?: string | null;
  created_at: number;
  text: string;
  language: string;
  mode: TtsMode;
  voice_description: string;
  ref_audio_path: string;
  ref_text: string;
  speed: number;
  temperature: number;
  seed: number | null;
  sample_rate: number;
  duration: number;
  audio_path: string;
  audio_url: string;
}

export interface ZonosControlDef {
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  default: number;
}

export interface ZonosControlGroup {
  id: string;
  title: string;
  section: "cast" | "emotions";
  embedding_only: boolean;
  controls: ZonosControlDef[];
}

export interface ZonosAccentOption {
  id: string;
  label: string;
}

export interface ZonosControlsMeta {
  ready: boolean;
  steering_ready: boolean;
  accents_ready: boolean;
  missing_files: string[];
  models_dir: string;
  server_url: string | null;
  source: string;
  groups: ZonosControlGroup[];
  accents: ZonosAccentOption[];
}

export interface ZonosControlSpan {
  start_char: number;
  end_char: number;
  controls: Record<string, number>;
}

export interface ZonosControls {
  speaker_mode: "embedding" | "raw";
  decoder: "zac-keep2" | "zac";
  controls: Record<string, number>;
  control_spans: ZonosControlSpan[];
  accent: string | null;
  accent_strength: number;
  steer_onset_seconds: number;
  steer_ramp_seconds: number;
  steer_hold: number;
  controls_cfg_scale: number;
  speaker_cfg_scale: number;
  speaking_rate: number;
  loudness: number;
  fmax: number;
  top_p: number;
  top_k: number;
  repetition_penalty: number;
  text_normalization: boolean;
}

export interface TtsGeneratePayload {
  model_id: string;
  text: string;
  language: string;
  mode: TtsMode;
  voice?: string;
  voice_description?: string;
  ref_audio_path?: string;
  ref_text?: string;
  speed: number;
  temperature: number;
  seed: number | null;
  zonos_controls?: ZonosControls;
}

export interface AudioStudioStem {
  job_id: string;
  track: string;
  label: string;
  path: string;
  sample_rate: number;
  duration: number;
}
