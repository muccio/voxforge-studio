import shutil
import uuid
from pathlib import Path
from typing import Optional

import soundfile as sf
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import CACHE_DIR, TTS_JOBS_DIR, check_dir_writable
from schemas import ZonosControlsPayload
from tts.manager import tts_manager
from tts.zonos_controls import get_zonos_controls_metadata

router = APIRouter(prefix="/api/tts", tags=["tts"])
zonos_router = APIRouter(prefix="/api/zonos", tags=["zonos"])


@zonos_router.get("/controls")
def zonos_get_controls() -> dict:
    return get_zonos_controls_metadata()


class TtsGenerateRequest(BaseModel):
    model_id: str = "voxcpm2"
    text: str = Field(..., min_length=1)
    language: str = "it"
    mode: str = "standard"  # standard | clone | voice_design
    voice: Optional[str] = ""
    voice_description: Optional[str] = ""
    ref_audio_path: Optional[str] = ""
    ref_text: Optional[str] = ""
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    temperature: float = Field(default=0.7, ge=0.05, le=1.5)
    seed: Optional[int] = None
    zonos_controls: Optional[ZonosControlsPayload] = None


class TtsExportRequest(BaseModel):
    output_path: str


@router.get("/status")
def tts_status() -> dict:
    return tts_manager.get_status()


@router.get("/models")
def tts_list_models() -> list[dict]:
    return tts_manager.list_models()


@router.post("/models/{model_id}/download")
def tts_download_model(model_id: str) -> dict:
    try:
        tts_manager.start_download(model_id)
        return {"status": "started", "id": model_id}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/models/{model_id}/cancel")
def tts_cancel_download(model_id: str) -> dict:
    try:
        tts_manager.cancel_download(model_id)
        return {"status": "cancelled", "id": model_id}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.delete("/models/{model_id}")
def tts_delete_model(model_id: str) -> dict:
    try:
        tts_manager.delete_model(model_id)
        return {"status": "deleted", "id": model_id}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.post("/models/unload")
def tts_unload_model() -> dict:
    return tts_manager.unload_model()


@router.post("/models/{model_id}/load")
def tts_load_model(model_id: str) -> dict:
    try:
        return tts_manager.preload_model(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/audio-studio-stems")
def tts_audio_studio_stems() -> list[dict]:
    return tts_manager.list_audio_studio_stems()


@router.post("/upload-ref")
async def tts_upload_ref(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
) -> dict:
    ref_dir = CACHE_DIR / "tts_refs"
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_id = uuid.uuid4().hex[:10]

    if file is not None:
        suffix = Path(file.filename or "ref.wav").suffix or ".wav"
        dst = ref_dir / f"{ref_id}{suffix}"
        with dst.open("wb") as out:
            shutil.copyfileobj(file.file, out)
    else:
        body = await request.json()
        raw_path = body.get("file_path")
        if not raw_path or not Path(raw_path).exists():
            raise HTTPException(status_code=400, detail="File audio di riferimento non trovato")
        src = Path(raw_path)
        dst = ref_dir / f"{ref_id}{src.suffix or '.wav'}"
        shutil.copy2(src, dst)

    try:
        info = sf.info(str(dst))
        sr = int(info.samplerate)
        duration = round(float(info.duration), 2)
    except Exception:
        sr = 0
        duration = 0.0

    return {
        "ref_audio_path": str(dst),
        "filename": dst.name,
        "sample_rate": sr,
        "duration": duration,
    }


@router.post("/transcribe-ref")
async def tts_transcribe_ref(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    ref_audio_path: Optional[str] = Form(default=None),
) -> dict:
    target: Optional[Path] = None
    if file is not None:
        ref_dir = CACHE_DIR / "tts_refs"
        ref_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(file.filename or "ref.wav").suffix or ".wav"
        target = ref_dir / f"tr_{uuid.uuid4().hex[:10]}{suffix}"
        with target.open("wb") as out:
            shutil.copyfileobj(file.file, out)
    elif ref_audio_path:
        target = Path(ref_audio_path)
    else:
        try:
            body = await request.json()
            raw = body.get("ref_audio_path")
            if raw:
                target = Path(raw)
        except Exception:
            pass

    if not target or not target.exists():
        raise HTTPException(status_code=400, detail="File audio di riferimento non trovato")

    try:
        res = tts_manager.transcribe_reference_audio(target)
        res["ref_audio_path"] = str(target)
        return res
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Errore trascrizione riferimento: {exc}")


@router.post("/generate")
def tts_generate(req: TtsGenerateRequest) -> dict:
    try:
        return tts_manager.start_generate(req.model_dump())
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/jobs")
def tts_list_jobs() -> list[dict]:
    return tts_manager.list_jobs()


@router.get("/jobs/{job_id}")
def tts_get_job(job_id: str) -> dict:
    job = tts_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job TTS non trovato")
    return job


@router.post("/jobs/{job_id}/cancel")
def tts_cancel_job(job_id: str) -> dict:
    try:
        return tts_manager.cancel_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.delete("/jobs/{job_id}")
def tts_delete_job(job_id: str) -> dict:
    tts_manager.delete_job(job_id)
    return {"status": "deleted", "job_id": job_id}


@router.post("/jobs/{job_id}/export")
def tts_export_job(job_id: str, req: TtsExportRequest) -> dict:
    wav_path = TTS_JOBS_DIR / job_id / "output.wav"
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail="Audio TTS non disponibile")
    dst = Path(req.output_path).expanduser().resolve()
    ok, err = check_dir_writable(dst.parent)
    if not ok:
        raise HTTPException(status_code=400, detail=f"Cartella non scrivibile: {err}")
    shutil.copy2(wav_path, dst)
    return {"exported_path": str(dst)}


@router.get("/jobs/{job_id}/audio")
def tts_stream_audio(job_id: str, request: Request):
    wav_path = TTS_JOBS_DIR / job_id / "output.wav"
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail="File audio TTS non disponibile")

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
