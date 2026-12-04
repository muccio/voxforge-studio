import asyncio
import json
import shutil
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Set

from config import apply_model_env, get_models_dir
from schemas import ModelInfo

MODEL_PACKS: List[dict] = [
    {
        "id": "clearervoice",
        "name": "ClearerVoice MossFormer2 + Silero VAD",
        "stage": "separate",
        "repo_id": "alibabasglab/MossFormer2_SS_16K",
        "extra_repo": "snakers4/silero-vad",
        "expected_mb": 420.0,
    },
    {
        "id": "resemble_enhance",
        "name": "Resemble Enhance (UNet + Flow Matching)",
        "stage": "enhance",
        "repo_id": "ResembleAI/resemble-enhance",
        "extra_repo": None,
        "expected_mb": 650.0,
    },
    {
        "id": "faster_whisper",
        "name": "Faster-Whisper Large-v3-Turbo",
        "stage": "transcribe",
        "repo_id": "dropbox-dash/faster-whisper-large-v3-turbo",
        "extra_repo": None,
        "expected_mb": 1620.0,
    },
]


class ModelManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states: Dict[str, dict] = {
            p["id"]: {"downloading": False, "progress": 0.0, "error": None}
            for p in MODEL_PACKS
        }
        self._cancel_flags: Dict[str, threading.Event] = {
            p["id"]: threading.Event() for p in MODEL_PACKS
        }
        self._subscribers: Set[asyncio.Queue] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def pack_dir(self, model_id: str, models_dir: Optional[Path] = None) -> Path:
        base = models_dir or get_models_dir()
        return base / model_id

    def _dir_size_mb(self, path: Path) -> float:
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

    def is_installed(self, model_id: str, models_dir: Optional[Path] = None) -> bool:
        pdir = self.pack_dir(model_id, models_dir)
        marker = pdir / ".installed"
        if marker.exists():
            return True
        if not pdir.exists():
            return False
        # Accept valid non-empty weights directory if user copied weights manually
        return self._dir_size_mb(pdir) >= 5.0

    def has_active_downloads(self) -> bool:
        with self._lock:
            return any(s["downloading"] for s in self._states.values())

    def list_models(self) -> List[ModelInfo]:
        base = get_models_dir()
        items: List[ModelInfo] = []
        with self._lock:
            for pack in MODEL_PACKS:
                mid = pack["id"]
                pdir = self.pack_dir(mid, base)
                installed = self.is_installed(mid, base)
                size_mb = self._dir_size_mb(pdir) if pdir.exists() else pack["expected_mb"]
                if size_mb == 0.0:
                    size_mb = pack["expected_mb"]
                st = self._states[mid]
                items.append(
                    ModelInfo(
                        id=mid,
                        name=pack["name"],
                        stage=pack["stage"],
                        installed=installed,
                        size_mb=size_mb,
                        downloading=st["downloading"],
                        progress=100.0 if installed and not st["downloading"] else st["progress"],
                        error=st["error"],
                        path=str(pdir),
                    )
                )
        return items

    def _broadcast(self) -> None:
        if not self._loop or not self._subscribers:
            return
        payload = json.dumps([m.model_dump() for m in self.list_models()])
        for q in list(self._subscribers):
            self._loop.call_soon_threadsafe(q.put_nowait, payload)

    async def subscribe(self):
        q: asyncio.Queue = asyncio.Queue()
        self._subscribers.add(q)
        try:
            yield json.dumps([m.model_dump() for m in self.list_models()])
            while True:
                data = await q.get()
                yield data
        finally:
            self._subscribers.discard(q)

    def start_download(self, model_id: str) -> None:
        pack = next((p for p in MODEL_PACKS if p["id"] == model_id), None)
        if not pack:
            raise KeyError(f"Modello sconosciuto: {model_id}")
        with self._lock:
            if self._states[model_id]["downloading"]:
                return
            self._states[model_id] = {"downloading": True, "progress": 1.0, "error": None}
            self._cancel_flags[model_id].clear()
        self._broadcast()
        t = threading.Thread(target=self._download_worker, args=(pack,), daemon=True)
        t.start()

    def cancel_download(self, model_id: str) -> None:
        if model_id not in self._cancel_flags:
            raise KeyError(f"Modello sconosciuto: {model_id}")
        self._cancel_flags[model_id].set()
        with self._lock:
            self._states[model_id]["downloading"] = False
            self._states[model_id]["error"] = "Download annullato"
        self._broadcast()

    def delete_model(self, model_id: str) -> None:
        if model_id not in self._states:
            raise KeyError(f"Modello sconosciuto: {model_id}")
        with self._lock:
            if self._states[model_id]["downloading"]:
                raise RuntimeError("Impossibile eliminare durante il download attivo")
        pdir = self.pack_dir(model_id)
        if pdir.exists():
            shutil.rmtree(pdir, ignore_errors=True)
        with self._lock:
            self._states[model_id] = {"downloading": False, "progress": 0.0, "error": None}
        self._broadcast()

    def _download_worker(self, pack: dict) -> None:
        mid = pack["id"]
        cancel_ev = self._cancel_flags[mid]
        models_dir = apply_model_env(get_models_dir())
        target_dir = self.pack_dir(mid, models_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        marker = target_dir / ".installed"
        if marker.exists():
            marker.unlink()

        stop_monitor = threading.Event()
        expected_bytes = max(pack["expected_mb"] * 1024 * 1024, 1.0)

        def monitor_progress() -> None:
            while not stop_monitor.is_set() and not cancel_ev.is_set():
                cur_bytes = self._dir_size_mb(target_dir) * 1024 * 1024
                pct = min(96.0, max(2.0, round((cur_bytes / expected_bytes) * 100.0, 1)))
                with self._lock:
                    if self._states[mid]["downloading"]:
                        self._states[mid]["progress"] = pct
                self._broadcast()
                time.sleep(0.75)

        mon = threading.Thread(target=monitor_progress, daemon=True)
        mon.start()

        try:
            from huggingface_hub import snapshot_download

            if cancel_ev.is_set():
                raise InterruptedError("Download annullato")

            snapshot_download(
                repo_id=pack["repo_id"],
                local_dir=str(target_dir),
                local_dir_use_symlinks=False,
                resume_download=True,
            )

            if cancel_ev.is_set():
                raise InterruptedError("Download annullato")

            if pack.get("extra_repo") == "snakers4/silero-vad":
                vad_dir = target_dir / "silero_vad"
                vad_dir.mkdir(parents=True, exist_ok=True)
                try:
                    import torch

                    torch.hub.set_dir(str(vad_dir))
                    torch.hub.load(repo_or_dir="snakers4/silero-vad", model="silero_vad", trust_repo=True)
                except Exception:
                    pass

            marker.write_text("ok", encoding="utf-8")
            with self._lock:
                self._states[mid] = {"downloading": False, "progress": 100.0, "error": None}
        except InterruptedError:
            with self._lock:
                self._states[mid] = {"downloading": False, "progress": 0.0, "error": "Download annullato"}
        except Exception as exc:
            with self._lock:
                self._states[mid] = {"downloading": False, "progress": 0.0, "error": str(exc)}
        finally:
            stop_monitor.set()
            self._broadcast()


model_manager = ModelManager()
