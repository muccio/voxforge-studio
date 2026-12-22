from typing import Literal, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    ffmpeg_ok: bool
    device: str
    device_name: str
    memory_used_gb: float
    memory_total_gb: float


class ModelInfo(BaseModel):
    id: str
    name: str
    stage: str
    installed: bool
    size_mb: float
    downloading: bool = False
    progress: float = 0.0
    error: Optional[str] = None
    path: str
    missing_files: list[str] = Field(default_factory=list)
    steering_ready: bool = True
    accents_ready: bool = True


class ZonosControlSpan(BaseModel):
    start_char: int
    end_char: int
    controls: dict[str, float] = Field(default_factory=dict)


class ZonosControlsPayload(BaseModel):
    speaker_mode: Literal["embedding", "raw"] = "embedding"
    decoder: Literal["zac-keep2", "zac"] = "zac-keep2"
    controls: dict[str, float] = Field(default_factory=dict)
    control_spans: list[ZonosControlSpan] = Field(default_factory=list)
    accent: Optional[str] = None
    accent_strength: float = Field(default=1.0, ge=0.0, le=1.5)
    steer_onset_seconds: float = Field(default=4.0, ge=0.0, le=15.0)
    steer_ramp_seconds: float = Field(default=1.0, ge=0.0, le=5.0)
    steer_hold: float = Field(default=0.35, ge=0.0, le=1.0)
    controls_cfg_scale: float = Field(default=1.0, ge=0.0, le=3.0)
    speaker_cfg_scale: float = Field(default=1.0, ge=0.0, le=2.5)
    loudness: float = Field(default=-20.0, ge=-30.0, le=-14.0)
    fmax: float = Field(default=20000.0, ge=8000.0, le=22050.0)
    speaking_rate: float = Field(default=15.2, ge=6.5, le=29.0)
    top_p: float = Field(default=0.69, ge=0.1, le=1.0)
    top_k: int = Field(default=80, ge=1, le=200)
    repetition_penalty: float = Field(default=2.4, ge=1.0, le=4.0)
    text_normalization: bool = False


class ModelsDirResponse(BaseModel):
    models_dir: str
    free_space_gb: float
    writable: bool
    default_dir: str


class UpdateModelsDirRequest(BaseModel):
    models_dir: str


class UpdateModelsDirResponse(BaseModel):
    models_dir: str
    free_space_gb: float
    writable: bool
    models: list[ModelInfo]


class UploadRequest(BaseModel):
    file_path: str


class UploadResponse(BaseModel):
    job_id: str
    duration: float
    is_video: bool
    original_audio_url: str


class StageToggles(BaseModel):
    separate: bool = True
    enhance: bool = True
    transcribe: bool = True


class ProcessRequest(BaseModel):
    stages: StageToggles = Field(default_factory=StageToggles)
    speakers: Literal["1", "2", "auto"] = "auto"
    denoise: float = Field(default=65.0, ge=0.0, le=100.0)
    enhance: float = Field(default=50.0, ge=0.0, le=100.0)
    temperature: float = Field(default=0.5, ge=0.1, le=1.0)
    dry_wet: float = Field(default=85.0, ge=0.0, le=100.0)


class WordToken(BaseModel):
    id: str
    word: str
    start: float
    end: float
    speaker: str = "Speaker 1"
    confidence: float = 1.0


class ProcessResult(BaseModel):
    job_id: str
    tracks: list[str]
    speaker_count: int
    words: list[WordToken]
    duration: float


class EdlCut(BaseModel):
    start: float
    end: float


class ExportRequest(BaseModel):
    format: Literal["stems_wav", "master_wav", "video_mux"] = "master_wav"
    normalize_lufs: bool = True
    subtitle_format: Literal["none", "srt", "vtt", "txt"] = "none"
    edl_cuts: list[EdlCut] = Field(default_factory=list)
    output_dir: str


class ExportResponse(BaseModel):
    exported_files: list[str]


class StemInfo(BaseModel):
    id: str
    label: str
    url: str
    peak_db: float
    duration: float


class StemProcessRequest(BaseModel):
    mode: Literal[
        "music_6",
        "music_4_roformer",
        "music_4_fast",
        "music_2",
        "music_deformer_m",
        "music_deformer_s",
        "dme_bandit",
    ] = "music_6"
    quality: Literal["balanced", "studio"] = "balanced"
    output_format: Literal["wav24", "flac24"] = "wav24"
    deformer_overlap: float = Field(default=0.5, ge=0.0, le=0.85)
    deformer_batch_size: int = Field(default=2, ge=1, le=8)
    deformer_stems: Optional[list[str]] = None


class StemResult(BaseModel):
    stems: list[StemInfo]


class StemExportRequest(BaseModel):
    stem_ids: list[str] = Field(default_factory=list)
    output_dir: str
    format: Literal["wav24", "flac24"] = "wav24"


class StemHandoffRequest(BaseModel):
    stem_id: str


class StemHandoffResponse(BaseModel):
    voice_job_id: str
    original_audio_url: str
    duration: float
