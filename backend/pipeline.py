import asyncio
import json
import shutil
import threading
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np
import soundfile as sf

from config import JOBS_DIR, get_hardware_telemetry
from gpu_lock import gpu_lock, prepare_for_mps
from schemas import ProcessRequest, ProcessResult, WordToken
from stages import EnhanceStage, SeparationStage, TranscribeStage


class JobPipelineManager:
    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self._subscribers: Dict[str, Set[asyncio.Queue]] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def register_job(self, job_id: str, meta: dict) -> None:
        self._jobs[job_id] = meta
        self._save_meta(job_id)

    def get_job(self, job_id: str) -> Optional[dict]:
        if job_id in self._jobs:
            return self._jobs[job_id]
        meta_path = JOBS_DIR / job_id / "meta.json"
        if meta_path.exists():
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            self._jobs[job_id] = data
            return data
        return None

    def _save_meta(self, job_id: str) -> None:
        job_dir = JOBS_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "meta.json").write_text(json.dumps(self._jobs[job_id], indent=2), encoding="utf-8")

    def _emit(self, job_id: str, stage: str, progress: float, message: str, done: bool = False, result: Optional[ProcessResult] = None) -> None:
        hw = get_hardware_telemetry()
        payload = {
            "stage": stage,
            "progress": round(progress, 1),
            "message": message,
            "memory_used_gb": hw["memory_used_gb"],
            "done": done,
        }
        if result is not None:
            payload["result"] = result.model_dump()
        encoded = json.dumps(payload)
        if self._loop:
            for q in list(self._subscribers.get(job_id, set())):
                self._loop.call_soon_threadsafe(q.put_nowait, encoded)

    async def subscribe(self, job_id: str):
        q: asyncio.Queue = asyncio.Queue()
        self._subscribers.setdefault(job_id, set()).add(q)
        try:
            while True:
                data = await q.get()
                yield data
        finally:
            self._subscribers.get(job_id, set()).discard(q)

    def start_processing(self, job_id: str, req: ProcessRequest) -> None:
        job = self.get_job(job_id)
        if not job:
            raise KeyError(f"Job non trovato: {job_id}")
        t = threading.Thread(target=self._run_pipeline, args=(job_id, req), daemon=True)
        t.start()

    def _mix_stems(self, stem_paths: List[Path], out_path: Path) -> None:
        arrays = []
        sr_out = 48000
        max_len = 0
        for p in stem_paths:
            arr, sr = sf.read(str(p), dtype="float32")
            if arr.ndim > 1:
                arr = np.mean(arr, axis=1)
            sr_out = sr
            max_len = max(max_len, len(arr))
            arrays.append(arr)
        mix = np.zeros(max_len, dtype=np.float32)
        for arr in arrays:
            mix[: len(arr)] += arr
        if len(arrays) > 1:
            peak = float(np.max(np.abs(mix)))
            if peak > 0.99:
                mix *= 0.98 / peak
        sf.write(str(out_path), mix, sr_out, subtype="PCM_24")

    def _run_pipeline(self, job_id: str, req: ProcessRequest) -> None:
        job_dir = JOBS_DIR / job_id
        orig_wav = job_dir / "original.wav"
        processed_wav = job_dir / "processed.wav"

        try:
            stem_paths: List[Path] = []
            speaker_count = 1
            words: List[WordToken] = []

            # Stage 1: Separation + Silero VAD
            if req.stages.separate:
                self._emit(job_id, "separate", 8.0, "Caricamento ClearerVoice MossFormer2 + Silero VAD...")
                sep = SeparationStage()
                try:
                    sep.load()
                    self._emit(job_id, "separate", 22.0, "Separazione parlanti in corso...")
                    stem_paths, speaker_count = sep.process(orig_wav, job_dir, speakers=req.speakers)
                finally:
                    sep.unload()
                self._emit(job_id, "separate", 35.0, f"Separazione completata ({speaker_count} tracciati).")
            else:
                spk1 = job_dir / "speaker_1.wav"
                shutil.copy2(orig_wav, spk1)
                stem_paths = [spk1]
                self._emit(job_id, "separate", 35.0, "Stage separazione saltato.")

            # Stage 2: Resemble Enhance
            if req.stages.enhance:
                self._emit(job_id, "enhance", 42.0, "Caricamento Resemble Enhance (UNet + Flow Matching)...")
                with gpu_lock:
                    prepare_for_mps()
                    enh = EnhanceStage()
                    try:
                        enh.load()
                        enhanced_stems: List[Path] = []
                        for idx, stem in enumerate(stem_paths):
                            pct = 50.0 + (idx / max(1, len(stem_paths))) * 20.0
                            self._emit(job_id, "enhance", pct, f"Ottimizzazione studio traccia {idx + 1}/{len(stem_paths)}...")
                            tmp_out = job_dir / f"_enh_{stem.name}"
                            enh.process_file(
                                stem,
                                tmp_out,
                                denoise_pct=req.denoise,
                                enhance_pct=req.enhance,
                                temperature=req.temperature,
                                dry_wet_pct=req.dry_wet,
                            )
                            shutil.move(str(tmp_out), str(stem))
                            enhanced_stems.append(stem)
                        self._mix_stems(enhanced_stems, processed_wav)
                    finally:
                        enh.unload()
                self._emit(job_id, "enhance", 75.0, "Studio Enhance completato e memoria liberata.")
            else:
                self._mix_stems(stem_paths, processed_wav)
                self._emit(job_id, "enhance", 75.0, "Stage Studio Enhance saltato.")

            # Stage 3: Faster-Whisper Transcription
            if req.stages.transcribe:
                self._emit(job_id, "transcribe", 80.0, "Caricamento Faster-Whisper large-v3-turbo (CPU int8)...")
                tr = TranscribeStage()
                try:
                    tr.load()
                    self._emit(job_id, "transcribe", 88.0, "Trascrizione word-level e allineamento parlanti...")
                    stem_map = {p.stem: p for p in stem_paths}
                    words = tr.process(processed_wav, stem_map)
                finally:
                    tr.unload()
                self._emit(job_id, "transcribe", 98.0, f"Trascrizione completata ({len(words)} parole).")
            else:
                self._emit(job_id, "transcribe", 98.0, "Stage trascrizione saltato.")

            tracks = ["original", "processed"] + [p.stem for p in stem_paths]
            info = sf.info(str(processed_wav))
            result = ProcessResult(
                job_id=job_id,
                tracks=tracks,
                speaker_count=speaker_count,
                words=words,
                duration=float(info.duration),
            )
            self._jobs[job_id]["words"] = [w.model_dump() for w in words]
            self._jobs[job_id]["tracks"] = tracks
            self._save_meta(job_id)

            self._emit(job_id, "done", 100.0, "Pipeline completata.", done=True, result=result)
        except Exception as exc:
            self._emit(job_id, "error", 0.0, f"Errore pipeline: {exc}", done=True)


pipeline_manager = JobPipelineManager()
