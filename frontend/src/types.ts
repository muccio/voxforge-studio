export interface HealthStatus {
  status: string;
  ffmpeg_ok: boolean;
  device: string;
  device_name: string;
  memory_used_gb: number;
  memory_total_gb: number;
}

export interface ModelInfo {
  id: string;
  name: string;
  stage: string;
  installed: boolean;
  size_mb: number;
  downloading: boolean;
  progress: number;
  error?: string | null;
  path: string;
  missing_files?: string[];
  steering_ready?: boolean;
  accents_ready?: boolean;
}

export interface ModelsDirSettings {
  models_dir: string;
  free_space_gb: number;
  writable: boolean;
  default_dir: string;
}

export interface StageToggles {
  separate: boolean;
  enhance: boolean;
  transcribe: boolean;
}

export type SpeakerMode = "1" | "2" | "auto";

export interface ProcessParams {
  stages: StageToggles;
  speakers: SpeakerMode;
  denoise: number;
  enhance: number;
  temperature: number;
  dry_wet: number;
}

export interface WordToken {
  id: string;
  word: string;
  start: number;
  end: number;
  speaker: string;
  confidence: number;
}

export interface UploadResponse {
  job_id: string;
  duration: number;
  is_video: boolean;
  original_audio_url: string;
}

export interface ProcessResult {
  job_id: string;
  tracks: string[];
  speaker_count: number;
  words: WordToken[];
  duration: number;
}

export interface PipelineProgressEvent {
  stage: string;
  progress: number;
  message: string;
  memory_used_gb: number;
  done: boolean;
  result?: ProcessResult;
}

export interface EdlCut {
  start: number;
  end: number;
  wordId?: string;
}

export type TrackKey = "original" | "processed" | "speaker_1" | "speaker_2";
export type ExportFormat = "stems_wav" | "master_wav" | "video_mux";
export type SubtitleFormat = "none" | "srt" | "vtt" | "txt";

export interface ExportRequest {
  format: ExportFormat;
  normalize_lufs: boolean;
  subtitle_format: SubtitleFormat;
  edl_cuts: { start: number; end: number }[];
  output_dir: string;
}

export type StemMode =
  | "music_6"
  | "music_4_roformer"
  | "music_4_fast"
  | "music_2"
  | "music_deformer_m"
  | "music_deformer_s"
  | "dme_bandit";

export type StemQuality = "balanced" | "studio";
export type StemFormat = "wav24" | "flac24";

export interface StemUploadResponse {
  job_id: string;
  filename: string;
  duration: number;
  is_video: boolean;
  original_url: string;
}

export interface StemItem {
  id: string;
  label: string;
  url: string;
  peak_db: number;
  duration: number;
}

export interface StemProgressEvent {
  stage: string;
  progress: number;
  message: string;
  done: boolean;
  stems?: StemItem[];
}

export interface StemHandoffResponse {
  voice_job_id: string;
  original_audio_url: string;
  duration: number;
}
