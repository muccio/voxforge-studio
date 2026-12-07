import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import soundfile as sf

from config import (
    APP_SUPPORT_DIR,
    JOBS_DIR,
    TTS_JOBS_DIR,
    apply_model_env,
    get_models_dir,
    get_tts_models_dir,
    get_tts_repo_overrides,
)
from gpu_lock import gpu_lock, register_before_mps_callback
from tts.registry import get_tts_preset, get_tts_presets


def _find_tts_python() -> Optional[Path]:
    env_override = os.environ.get("VOXFORGE_TTS_PYTHON")
    if env_override and Path(env_override).exists():
        return Path(env_override)

    candidates: List[Path] = []
    repo_backend = Path(__file__).resolve().parent.parent
    candidates.append(repo_backend / ".venv-tts" / "bin" / "python")
    candidates.append(APP_SUPPORT_DIR / "tts-venv" / "bin" / "python")
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir.parent / "tts-venv" / "bin" / "python")
        candidates.append(exe_dir / ".venv-tts" / "bin" / "python")

    for cand in candidates:
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    return None


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for f in path.rglob("*"):
        if f.is_file() and not f.name.startswith("."):
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return round(total / (1024 * 1024), 1)


class TtsManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._worker_lock = threading.Lock()
        self._proc_ref_lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._loaded_model_id: Optional[str] = None
        self._loading_model_id: Optional[str] = None
        self._loading_message: str = ""
        self._loading_progress: float = 0.0
        self._memory_gb: float = 0.0

        self._dl_states: Dict[str, dict] = {}
        self._dl_cancel: Dict[str, threading.Event] = {}
        self._jobs: Dict[str, dict] = {}
        self._job_cancel: Dict[str, threading.Event] = {}

        self._cleanup_stale_jobs()
        register_before_mps_callback(self.unload_model)

    def _cleanup_stale_jobs(self) -> None:
        """Mark leftover queued/running jobs from a previous app session as cancelled."""
        if not TTS_JOBS_DIR.exists():
            return
        for meta_file in TTS_JOBS_DIR.glob("*/meta.json"):
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                if data.get("status") in ("queued", "running"):
                    data["status"] = "cancelled"
                    data["progress"] = 0.0
                    data["message"] = "Sessione precedente interrotta"
                    meta_file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            except Exception:
                continue

    def _worker_script(self) -> Path:
        if getattr(sys, "frozen", False):
            meipass = getattr(sys, "_MEIPASS", None)
            if meipass:
                cand = Path(meipass) / "tts" / "worker.py"
                if cand.exists():
                    return cand
        return Path(__file__).resolve().parent / "worker.py"

    def _build_tts_env(self) -> dict:
        models_dir = apply_model_env(get_models_dir())
        tts_dir = get_tts_models_dir(models_dir)
        hf_cache = tts_dir / "_hf_cache"
        hf_cache.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["HF_HOME"] = str(hf_cache)
        env["HF_HUB_CACHE"] = str(hf_cache)
        env["HUGGINGFACE_HUB_CACHE"] = str(hf_cache)
        env["HF_HUB_DISABLE_XET"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        return env

    def runtime_available(self) -> tuple[bool, Optional[str], Optional[str]]:
        py = _find_tts_python()
        if not py:
            return False, None, "Ambiente backend/.venv-tts non trovato. Esegui ./scripts/setup_macos.sh."
        return True, str(py), None

    def get_status(self) -> dict:
        avail, py_path, err = self.runtime_available()
        tts_dir = get_tts_models_dir()
        return {
            "available": avail,
            "python_path": py_path,
            "error": err,
            "models_dir": str(tts_dir),
            "loaded_model_id": self._loaded_model_id,
            "loading_model_id": self._loading_model_id,
            "loading_message": self._loading_message,
            "loading_progress": self._loading_progress,
            "memory_gb": self._memory_gb,
            "worker_running": self._proc is not None and self._proc.poll() is None,
        }

    def pack_dir(self, model_id: str) -> Path:
        return get_tts_models_dir() / model_id

    def is_installed(self, model_id: str) -> bool:
        pdir = self.pack_dir(model_id)
        if (pdir / ".installed").exists():
            return True
        if not pdir.exists():
            return False
        has_weights = any(
            f.suffix in (".safetensors", ".npz", ".bin", ".gguf")
            for f in pdir.rglob("*")
            if f.is_file() and ".cache" not in f.parts
        )
        return has_weights and _dir_size_mb(pdir) >= 50.0

    def list_models(self) -> List[dict]:
        presets = get_tts_presets(get_tts_repo_overrides())
        items: List[dict] = []
        with self._lock:
            for p in presets:
                mid = p["id"]
                pdir = self.pack_dir(mid)
                installed = self.is_installed(mid)
                st = self._dl_states.get(mid, {"downloading": False, "progress": 0.0, "error": None})
                size_mb = _dir_size_mb(pdir) if pdir.exists() else 0.0
                status = "downloading" if st["downloading"] else ("installed" if installed else "not_installed")
                voices: List[str] = []
                voices_file = pdir / "voices.json"
                if voices_file.is_file():
                    try:
                        vdata = json.loads(voices_file.read_text(encoding="utf-8"))
                        if isinstance(vdata, dict):
                            voices = sorted(vdata.keys())
                    except Exception:
                        pass
                items.append(
                    {
                        **p,
                        "voices": voices,
                        "status": status,
                        "installed": installed,
                        "downloading": st["downloading"],
                        "progress": 100.0 if installed and not st["downloading"] else st["progress"],
                        "error": st["error"],
                        "size_mb": size_mb if size_mb > 0 else p["expected_mb"],
                        "disk_size_mb": size_mb,
                        "path": str(pdir),
                        "loaded": self._loaded_model_id == mid,
                    }
                )
        return items

    def start_download(self, model_id: str) -> None:
        preset = get_tts_preset(model_id, get_tts_repo_overrides())
        if not preset:
            raise KeyError(f"Modello TTS sconosciuto: {model_id}")
        with self._lock:
            cur = self._dl_states.get(model_id)
            if cur and cur.get("downloading"):
                return
            self._dl_states[model_id] = {"downloading": True, "progress": 1.0, "error": None}
            ev = threading.Event()
            self._dl_cancel[model_id] = ev
        t = threading.Thread(target=self._download_worker, args=(preset, ev), daemon=True)
        t.start()

    def cancel_download(self, model_id: str) -> None:
        preset = get_tts_preset(model_id, get_tts_repo_overrides())
        if not preset:
            raise KeyError(f"Modello TTS sconosciuto: {model_id}")
        with self._lock:
            if model_id in self._dl_cancel:
                self._dl_cancel[model_id].set()
            self._dl_states[model_id] = {"downloading": False, "progress": 0.0, "error": "Download annullato"}

    def delete_model(self, model_id: str) -> None:
        preset = get_tts_preset(model_id, get_tts_repo_overrides())
        if not preset:
            raise KeyError(f"Modello TTS sconosciuto: {model_id}")
        with self._lock:
            if self._dl_states.get(model_id, {}).get("downloading"):
                raise RuntimeError("Impossibile eliminare durante il download attivo")
        if self._loaded_model_id == model_id:
            self.unload_model()
        pdir = self.pack_dir(model_id)
        if pdir.exists():
            shutil.rmtree(pdir, ignore_errors=True)
        with self._lock:
            self._dl_states[model_id] = {"downloading": False, "progress": 0.0, "error": None}

    def _download_worker(self, preset: dict, cancel_ev: threading.Event) -> None:
        mid = preset["id"]
        repo_id = preset["repo_id"]
        expected_mb = max(100.0, float(preset["expected_mb"]))
        pdir = self.pack_dir(mid)
        pdir.mkdir(parents=True, exist_ok=True)
        env = self._build_tts_env()

        stop_monitor = threading.Event()

        def monitor() -> None:
            while not stop_monitor.is_set():
                if cancel_ev.is_set():
                    break
                cur_mb = _dir_size_mb(pdir)
                pct = min(98.0, max(2.0, (cur_mb / expected_mb) * 100.0))
                with self._lock:
                    if self._dl_states.get(mid, {}).get("downloading"):
                        self._dl_states[mid]["progress"] = round(pct, 1)
                time.sleep(0.8)

        mon = threading.Thread(target=monitor, daemon=True)
        mon.start()

        dl_proc: Optional[subprocess.Popen] = None
        try:
            avail, py_path, _ = self.runtime_available()
            # Prefer .venv-tts python (huggingface_hub>=1.0), fallback to current python
            python_exe = py_path if avail and py_path else sys.executable
            script = (
                "import sys; from huggingface_hub import snapshot_download; "
                "snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2])"
            )
            dl_proc = subprocess.Popen(
                [python_exe, "-c", script, repo_id, str(pdir)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            while dl_proc.poll() is None:
                if cancel_ev.is_set():
                    dl_proc.terminate()
                    try:
                        dl_proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        dl_proc.kill()
                    return
                time.sleep(0.3)

            _, stderr = dl_proc.communicate()
            if dl_proc.returncode != 0:
                raise RuntimeError((stderr or "Download fallito").strip().splitlines()[-1])

            (pdir / ".installed").write_text(
                json.dumps({"id": mid, "repo_id": repo_id, "ts": time.time()}),
                encoding="utf-8",
            )
            with self._lock:
                self._dl_states[mid] = {"downloading": False, "progress": 100.0, "error": None}
        except Exception as exc:
            with self._lock:
                if not cancel_ev.is_set():
                    self._dl_states[mid] = {"downloading": False, "progress": 0.0, "error": str(exc)}
        finally:
            stop_monitor.set()
            mon.join(timeout=1.5)

    def _ensure_worker_locked(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        avail, py_path, err = self.runtime_available()
        if not avail or not py_path:
            raise RuntimeError(err or "Runtime TTS non disponibile")

        env = self._build_tts_env()
        self._proc = subprocess.Popen(
            [py_path, str(self._worker_script())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
            env=env,
        )
        ready_line = self._proc.stdout.readline() if self._proc.stdout else ""
        if not ready_line:
            self._kill_worker_locked()
            raise RuntimeError("Worker TTS terminato durante l'avvio")
        data = json.loads(ready_line)
        if not data.get("ready"):
            self._kill_worker_locked()
            raise RuntimeError(f"Worker TTS non pronto: {data}")
        return self._proc

    def _kill_worker_now(self) -> None:
        """Kill worker immediately without acquiring _worker_lock (prevents cancel deadlock)."""
        with self._proc_ref_lock:
            proc = self._proc
            self._proc = None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._loaded_model_id = None
        self._loading_model_id = None
        self._loading_message = ""
        self._loading_progress = 0.0
        self._memory_gb = 0.0

    def _kill_worker_locked(self) -> None:
        self._kill_worker_now()

    def _send_worker_cmd(self, payload: dict, on_progress=None) -> dict:
        with self._worker_lock:
            proc = self._ensure_worker_locked()
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            except Exception as exc:
                self._kill_worker_now()
                raise RuntimeError(f"Errore invio comando al worker TTS: {exc}")

            while True:
                resp_line = proc.stdout.readline()
                if not resp_line:
                    self._kill_worker_now()
                    raise RuntimeError("Worker TTS interrotto o terminato")
                msg = json.loads(resp_line)
                if msg.get("event") == "progress":
                    if msg.get("loaded_model_id"):
                        self._loaded_model_id = msg["loaded_model_id"]
                    if msg.get("memory_gb") is not None:
                        self._memory_gb = float(msg["memory_gb"])
                    self._loading_message = str(msg.get("message") or "")
                    self._loading_progress = float(msg.get("progress") or 0.0)
                    if msg.get("phase") == "ready":
                        self._loading_model_id = None
                    if on_progress:
                        on_progress(msg)
                    continue
                return msg

    def preload_model(self, model_id: str) -> dict:
        preset = get_tts_preset(model_id, get_tts_repo_overrides())
        if not preset:
            raise KeyError(f"Modello TTS sconosciuto: {model_id}")
        if not self.is_installed(model_id):
            raise RuntimeError(f"Modello TTS '{preset['name']}' non installato.")
        if self._loaded_model_id == model_id:
            return {"status": "ready", "loaded_model_id": model_id, "memory_gb": self._memory_gb}
        if self._loading_model_id == model_id:
            return {"status": "loading", "loading_model_id": model_id}

        self._loading_model_id = model_id
        self._loading_progress = 10.0
        self._loading_message = f"Caricamento {preset['name']} in RAM/Metal..."

        def _worker() -> None:
            try:
                with gpu_lock:
                    res = self._send_worker_cmd(
                        {
                            "cmd": "preload",
                            "model_id": model_id,
                            "model_name": preset["name"],
                            "model_path": str(self.pack_dir(model_id)),
                        }
                    )
                    if res.get("ok"):
                        self._loaded_model_id = model_id
                        self._memory_gb = float(res.get("memory_gb") or preset["ram_gb_estimate"])
                        self._loading_progress = 100.0
                        self._loading_message = f"{preset['name']} pronto in RAM"
                    else:
                        self._loading_message = f"Errore caricamento: {res.get('error')}"
            except Exception as exc:
                self._loading_message = f"Errore caricamento: {exc}"
            finally:
                self._loading_model_id = None

        threading.Thread(target=_worker, daemon=True).start()
        return {"status": "loading", "loading_model_id": model_id}

    def unload_model(self) -> dict:
        with self._worker_lock:
            if self._proc is None or self._proc.poll() is not None:
                self._loaded_model_id = None
                self._memory_gb = 0.0
                return {"status": "unloaded", "loaded_model_id": None, "memory_gb": 0.0}
            try:
                assert self._proc.stdin is not None and self._proc.stdout is not None
                self._proc.stdin.write(json.dumps({"cmd": "unload"}) + "\n")
                self._proc.stdin.flush()
                line = self._proc.stdout.readline()
                res = json.loads(line) if line else {}
                self._loaded_model_id = None
                self._memory_gb = float(res.get("memory_gb") or 0.0)
            except Exception:
                self._kill_worker_locked()
            return {"status": "unloaded", "loaded_model_id": None, "memory_gb": self._memory_gb}

    def shutdown(self) -> None:
        with self._worker_lock:
            if self._proc is not None and self._proc.poll() is None:
                try:
                    assert self._proc.stdin is not None
                    self._proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=3)
                except Exception:
                    self._kill_worker_locked()
            self._proc = None
            self._loaded_model_id = None
            self._memory_gb = 0.0

    def _save_job_meta(self, job_id: str, meta: dict) -> None:
        jdir = TTS_JOBS_DIR / job_id
        jdir.mkdir(parents=True, exist_ok=True)
        (jdir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    def get_job(self, job_id: str) -> Optional[dict]:
        with self._lock:
            if job_id in self._jobs:
                return dict(self._jobs[job_id])
        meta_file = TTS_JOBS_DIR / job_id / "meta.json"
        if meta_file.exists():
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                with self._lock:
                    self._jobs[job_id] = data
                return dict(data)
            except Exception:
                return None
        return None

    def list_jobs(self) -> List[dict]:
        TTS_JOBS_DIR.mkdir(parents=True, exist_ok=True)
        found: Dict[str, dict] = {}
        for meta_file in TTS_JOBS_DIR.glob("*/meta.json"):
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                jid = data.get("job_id")
                if jid:
                    found[jid] = data
            except Exception:
                continue
        with self._lock:
            for jid, data in self._jobs.items():
                found[jid] = dict(data)
        items = list(found.values())
        items.sort(key=lambda x: float(x.get("created_at") or 0.0), reverse=True)
        return items

    def delete_job(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)
            if job_id in self._job_cancel:
                self._job_cancel[job_id].set()
        jdir = TTS_JOBS_DIR / job_id
        if jdir.exists():
            shutil.rmtree(jdir, ignore_errors=True)

    def cancel_job(self, job_id: str) -> dict:
        job = self.get_job(job_id)
        if not job:
            raise KeyError(f"Job TTS non trovato: {job_id}")
        with self._lock:
            if job_id in self._job_cancel:
                self._job_cancel[job_id].set()
            if job.get("status") in ("queued", "running"):
                job["status"] = "cancelled"
                job["progress"] = 0.0
                job["message"] = "Generazione annullata"
                self._jobs[job_id] = job
                self._save_job_meta(job_id, job)
        # Kill worker without waiting on _worker_lock so blocked readline() & gpu_lock release immediately
        self._kill_worker_now()
        return job

    def start_generate(self, params: dict) -> dict:
        model_id = params["model_id"]
        preset = get_tts_preset(model_id, get_tts_repo_overrides())
        if not preset:
            raise KeyError(f"Modello TTS sconosciuto: {model_id}")
        if not self.is_installed(model_id):
            raise RuntimeError(f"Modello TTS '{preset['name']}' non installato. Scaricalo prima.")

        job_id = uuid.uuid4().hex[:12]
        jdir = TTS_JOBS_DIR / job_id
        jdir.mkdir(parents=True, exist_ok=True)
        out_wav = jdir / "output.wav"

        meta = {
            "job_id": job_id,
            "model_id": model_id,
            "model_name": preset["name"],
            "status": "queued",
            "progress": 5.0,
            "message": "In coda GPU...",
            "error": None,
            "created_at": time.time(),
            "text": params["text"],
            "language": params.get("language", "it"),
            "mode": params.get("mode", "standard"),
            "voice": params.get("voice") or "",
            "voice_description": params.get("voice_description") or "",
            "ref_audio_path": params.get("ref_audio_path") or "",
            "ref_text": params.get("ref_text") or "",
            "speed": float(params.get("speed") or 1.0),
            "temperature": float(params.get("temperature") or 0.7),
            "seed": params.get("seed"),
            "zonos_controls": params.get("zonos_controls") or None,
            "sample_rate": preset["sample_rate"],
            "duration": 0.0,
            "audio_path": str(out_wav),
            "audio_url": f"/api/tts/jobs/{job_id}/audio",
        }
        cancel_ev = threading.Event()
        with self._lock:
            self._jobs[job_id] = meta
            self._job_cancel[job_id] = cancel_ev
        self._save_job_meta(job_id, meta)

        t = threading.Thread(target=self._run_generate_job, args=(job_id, preset, cancel_ev), daemon=True)
        t.start()
        return dict(meta)

    def _run_generate_job(self, job_id: str, preset: dict, cancel_ev: threading.Event) -> None:
        model_id = preset["id"]
        model_path = str(self.pack_dir(model_id))

        def update(**fields) -> None:
            with self._lock:
                if job_id not in self._jobs:
                    return
                self._jobs[job_id].update(fields)
                self._save_job_meta(job_id, self._jobs[job_id])

        try:
            with gpu_lock:
                if cancel_ev.is_set():
                    update(status="cancelled", progress=0.0, message="Generazione annullata")
                    return
                update(status="running", progress=12.0, message=f"Avvio worker MLX per {preset['name']}...")
                self._loading_model_id = None if self._loaded_model_id == model_id else model_id
                job = self.get_job(job_id)
                assert job is not None
                req = {
                    "cmd": "generate",
                    "model_id": model_id,
                    "model_name": preset["name"],
                    "model_path": model_path,
                    "output_wav": job["audio_path"],
                    "sample_rate": preset["sample_rate"],
                    "text": job["text"],
                    "language": job["language"],
                    "mode": job["mode"],
                    "voice": job.get("voice") or "",
                    "voice_description": job["voice_description"],
                    "ref_audio_path": job["ref_audio_path"],
                    "ref_text": job["ref_text"],
                    "speed": job["speed"],
                    "temperature": job["temperature"],
                    "seed": job["seed"],
                    "zonos_controls": job.get("zonos_controls") or None,
                }

                def _on_progress(ev: dict) -> None:
                    if not cancel_ev.is_set():
                        update(
                            status="running",
                            progress=float(ev.get("progress") or 25.0),
                            message=str(ev.get("message") or "Elaborazione..."),
                        )

                res = None
                if model_id == "zonos3_mini":
                    from tts.zonos_controls import call_zonos_v2_generate

                    res = call_zonos_v2_generate(job, Path(job["audio_path"]))
                if res is None:
                    res = self._send_worker_cmd(req, on_progress=_on_progress)
                self._loading_model_id = None
                if cancel_ev.is_set():
                    update(status="cancelled", progress=0.0, message="Generazione annullata")
                    return
                if not res.get("ok"):
                    raise RuntimeError(res.get("error") or "Errore generazione TTS")

                self._loaded_model_id = model_id
                self._memory_gb = float(res.get("memory_gb") or preset["ram_gb_estimate"])
                update(
                    status="done",
                    progress=100.0,
                    message="Generazione completata",
                    sample_rate=int(res.get("sample_rate") or preset["sample_rate"]),
                    duration=float(res.get("duration") or 0.0),
                    error=None,
                )
        except Exception as exc:
            if not cancel_ev.is_set():
                update(status="error", progress=0.0, message=f"Errore TTS: {exc}", error=str(exc))

    def transcribe_reference_audio(self, ref_audio_path: Path) -> dict:
        if not ref_audio_path.exists():
            raise FileNotFoundError(f"File audio di riferimento non trovato: {ref_audio_path}")
        info = sf.info(str(ref_audio_path))

        from stages.transcribe import TranscribeStage

        tr = TranscribeStage()
        try:
            tr.load()
            words = tr.process(ref_audio_path, {})
            text = " ".join(w.word for w in words).strip()
        finally:
            tr.unload()

        return {
            "ref_text": text,
            "sample_rate": int(info.samplerate),
            "duration": round(float(info.duration), 2),
        }

    def list_audio_studio_stems(self) -> List[dict]:
        """List existing Audio Studio job stems so TTS Cloning can reuse them directly."""
        stems: List[dict] = []
        if not JOBS_DIR.exists():
            return stems
        for jdir in sorted(JOBS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not jdir.is_dir() or jdir.name == "tts":
                continue
            for track in ("processed", "speaker_1", "speaker_2", "original"):
                wav = jdir / f"{track}.wav"
                if wav.exists():
                    try:
                        info = sf.info(str(wav))
                        stems.append(
                            {
                                "job_id": jdir.name,
                                "track": track,
                                "label": f"Job {jdir.name} — {track}",
                                "path": str(wav),
                                "sample_rate": int(info.samplerate),
                                "duration": round(float(info.duration), 2),
                            }
                        )
                    except Exception:
                        continue
        return stems[:40]


tts_manager = TtsManager()
