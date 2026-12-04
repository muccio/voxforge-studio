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
