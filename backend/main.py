import asyncio
import os
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator, Optional

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from audio_utils import (
    apply_edl_cuts,
    export_wav_24bit,
    extract_audio_wav,
    ffmpeg_available,
    probe_media,
    remux_video_with_audio,
    write_subtitles,
)
from config import (
    DEFAULT_MODELS_DIR,
    JOBS_DIR,
    apply_model_env,
    check_dir_writable,
    ensure_app_dirs,
    get_free_space_gb,
    get_hardware_telemetry,
    get_models_dir,
    set_models_dir,
)
from model_manager import model_manager
from pipeline import pipeline_manager
from schemas import (
    ExportRequest,
    ExportResponse,
    HealthResponse,
    ModelInfo,
    ModelsDirResponse,
    ProcessRequest,
    UpdateModelsDirRequest,
    UpdateModelsDirResponse,
    UploadResponse,
    WordToken,
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_app_dirs()
    apply_model_env(get_models_dir())
    loop = asyncio.get_running_loop()
    model_manager.set_loop(loop)
    pipeline_manager.set_loop(loop)
    yield
    try:
        from tts.manager import tts_manager

        tts_manager.shutdown()
    except Exception:
        pass


app = FastAPI(title="VoxForge Studio Backend", version="0.1.1", lifespan=lifespan)

try:
    from routers.tts import router as tts_router, zonos_router

    app.include_router(tts_router)
    app.include_router(zonos_router)
except Exception:
    # Keep Audio Studio fully operational even if TTS module cannot load
    pass

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    hw = get_hardware_telemetry()
    return HealthResponse(
        status="ok",
        ffmpeg_ok=ffmpeg_available(),
        device=hw["device"],
        device_name=hw["device_name"],
        memory_used_gb=hw["memory_used_gb"],
        memory_total_gb=hw["memory_total_gb"],
    )


@app.get("/api/settings/models-dir", response_model=ModelsDirResponse)
def get_models_dir_settings() -> ModelsDirResponse:
    cur = get_models_dir()
    writable, _ = check_dir_writable(cur)
    return ModelsDirResponse(
        models_dir=str(cur),
        free_space_gb=get_free_space_gb(cur),
        writable=writable,
        default_dir=str(DEFAULT_MODELS_DIR),
    )


@app.put("/api/settings/models-dir", response_model=UpdateModelsDirResponse)
def update_models_dir_settings(req: UpdateModelsDirRequest) -> UpdateModelsDirResponse:
    if model_manager.has_active_downloads():
        raise HTTPException(status_code=409, detail="Impossibile cambiare cartella durante un download attivo")
    try:
        updated = set_models_dir(req.models_dir)
    except PermissionError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    writable, _ = check_dir_writable(updated)
    return UpdateModelsDirResponse(
        models_dir=str(updated),
        free_space_gb=get_free_space_gb(updated),
        writable=writable,
        models=model_manager.list_models(),
    )


@app.get("/api/models", response_model=list[ModelInfo])
def list_models() -> list[ModelInfo]:
    return model_manager.list_models()


@app.post("/api/models/{model_id}/download")
def download_model(model_id: str) -> dict:
    try:
        model_manager.start_download(model_id)
        return {"status": "started", "id": model_id}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/models/{model_id}/download-missing")
def download_missing_model_files(model_id: str) -> dict:
    try:
        model_manager.start_download_missing(model_id)
        return {"status": "started", "id": model_id, "missing_only": True}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/models/{model_id}/cancel")
def cancel_model(model_id: str) -> dict:
    try:
        model_manager.cancel_download(model_id)
        return {"status": "cancelled", "id": model_id}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.delete("/api/models/{model_id}")
def delete_model(model_id: str) -> dict:
    try:
        model_manager.delete_model(model_id)
        return {"status": "deleted", "id": model_id}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.get("/api/models/events")
async def models_events():
    async def event_stream() -> AsyncGenerator[str, None]:
        async for payload in model_manager.subscribe():
            yield f"data: {payload}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/jobs/upload", response_model=UploadResponse)
async def upload_media(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
) -> UploadResponse:
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    if file is not None:
        src_path = job_dir / (file.filename or "input_media")
        with src_path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
    else:
        body = await request.json()
        raw_path = body.get("file_path")
        if not raw_path or not Path(raw_path).exists():
            raise HTTPException(status_code=400, detail="File sorgente non trovato")
        orig = Path(raw_path)
        src_path = job_dir / f"source{orig.suffix}"
        shutil.copy2(orig, src_path)

    _, is_video = probe_media(src_path)
    orig_wav = job_dir / "original.wav"
    duration = extract_audio_wav(src_path, orig_wav, sample_rate=48000, channels=1)

    pipeline_manager.register_job(
        job_id,
        {
            "job_id": job_id,
            "source_path": str(src_path),
            "is_video": is_video,
            "duration": duration,
            "words": [],
            "tracks": ["original"],
        },
    )

    return UploadResponse(
        job_id=job_id,
        duration=duration,
        is_video=is_video,
        original_audio_url=f"/api/jobs/{job_id}/audio/original",
    )


@app.post("/api/jobs/{job_id}/process")
def process_job(job_id: str, req: ProcessRequest) -> dict:
    try:
        pipeline_manager.start_processing(job_id, req)
        return {"status": "processing", "job_id": job_id}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str):
    async def event_stream() -> AsyncGenerator[str, None]:
        async for payload in pipeline_manager.subscribe(job_id):
            yield f"data: {payload}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/api/jobs/{job_id}/audio/{track}")
def stream_audio(job_id: str, track: str, request: Request):
    allowed = {"original", "processed", "speaker_1", "speaker_2"}
    if track not in allowed:
        raise HTTPException(status_code=400, detail="Traccia non valida")

    wav_path = JOBS_DIR / job_id / f"{track}.wav"
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail="File audio non disponibile")

    file_size = wav_path.stat().st_size
    range_header = request.headers.get("range")
    chunk_size = 1024 * 256

    if range_header:
        byte_range = range_header.replace("bytes=", "").split("-")
        start = int(byte_range[0]) if byte_range[0] else 0
        end = int(byte_range[1]) if len(byte_range) > 1 and byte_range[1] else file_size - 1
        end = min(end, file_size - 1)
        length = max(0, end - start + 1)

        def iter_range():
            with wav_path.open("rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    data = f.read(min(chunk_size, remaining))
                    if not data:
                        break
                    remaining -= len(data)
                    yield data

        headers = {
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(length),
        }
        return StreamingResponse(iter_range(), status_code=206, media_type="audio/wav", headers=headers)

    def iter_full():
        with wav_path.open("rb") as f:
            while True:
                data = f.read(chunk_size)
                if not data:
                    break
                yield data

    return StreamingResponse(
        iter_full(),
        media_type="audio/wav",
        headers={"Accept-Ranges": "bytes", "Content-Length": str(file_size)},
    )


@app.post("/api/jobs/{job_id}/export", response_model=ExportResponse)
def export_job(job_id: str, req: ExportRequest) -> ExportResponse:
    job = pipeline_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job non trovato")

    job_dir = JOBS_DIR / job_id
    out_dir = Path(req.output_dir).expanduser().resolve()
    ok, err = check_dir_writable(out_dir)
    if not ok:
        raise HTTPException(status_code=400, detail=f"Cartella export non scrivibile: {err}")

    exported: list[str] = []
    master_src = job_dir / "processed.wav"
    if not master_src.exists():
        master_src = job_dir / "original.wav"

    edl_master = job_dir / "_export_master_edl.wav"
    apply_edl_cuts(master_src, req.edl_cuts, edl_master)

    if req.format == "master_wav":
        dst = out_dir / f"voxforge_{job_id}_master.wav"
        export_wav_24bit(edl_master, dst, normalize_lufs=req.normalize_lufs)
        exported.append(str(dst))
    elif req.format == "stems_wav":
        for stem_name in ("speaker_1", "speaker_2"):
            stem_src = job_dir / f"{stem_name}.wav"
            if stem_src.exists():
                edl_stem = job_dir / f"_export_{stem_name}_edl.wav"
                apply_edl_cuts(stem_src, req.edl_cuts, edl_stem)
                dst = out_dir / f"voxforge_{job_id}_{stem_name}.wav"
                export_wav_24bit(edl_stem, dst, normalize_lufs=req.normalize_lufs)
                exported.append(str(dst))
                edl_stem.unlink(missing_ok=True)
    elif req.format == "video_mux":
        src_media = Path(job["source_path"])
        if not job.get("is_video"):
            raise HTTPException(status_code=400, detail="Il file sorgente non contiene una traccia video")
        norm_master = job_dir / "_export_master_norm.wav"
        export_wav_24bit(edl_master, norm_master, normalize_lufs=req.normalize_lufs)
        dst_vid = out_dir / f"voxforge_{job_id}_master{src_media.suffix}"
        remux_video_with_audio(src_media, norm_master, dst_vid)
        exported.append(str(dst_vid))
        norm_master.unlink(missing_ok=True)

    edl_master.unlink(missing_ok=True)

    if req.subtitle_format != "none":
        raw_words = [WordToken(**w) for w in job.get("words", [])]
        sub_dst = out_dir / f"voxforge_{job_id}_transcript.{req.subtitle_format}"
        write_subtitles(raw_words, req.edl_cuts, req.subtitle_format, sub_dst)
        exported.append(str(sub_dst))

    return ExportResponse(exported_files=exported)
