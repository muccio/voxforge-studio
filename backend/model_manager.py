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
    {
        "id": "zonos3_mini",
        "name": "Zyphra ZONOS3-Mini (GGUF + Steering/Accents)",
        "stage": "tts",
        "repo_id": "Zyphra/ZONOS3-Mini",
        "extra_repo": None,
        "expected_mb": 1850.0,
        "required_files": [
            "gguf/backbone-ptq.gguf",
            "gguf/zac-keep2.gguf",
            "gguf/spk-encoder.gguf",
            "gguf/steer.gguf",
            "gguf/edit/accents.gguf",
        ],
        "steering_file": "gguf/steer.gguf",
        "accents_file": "gguf/edit/accents.gguf",
    },
    {
        "id": "stem_bs_roformer_sw",
        "name": "BS-RoFormer-SW (6 Stem Musica)",
        "stage": "stems",
        "repo_id": "mlx-audio-separator",
        "stem_subdir": "stems",
        "stem_file": "BS-Roformer-SW.ckpt",
        "mlx_sep_model": "BS-Roformer-SW.ckpt",
        "extra_repo": None,
        "expected_mb": 650.0,
    },
    {
        "id": "stem_bs_roformer_2s",
        "name": "BS-RoFormer Vocals (2 Stem Musica)",
        "stage": "stems",
        "repo_id": "mlx-community/mel-roformer-zfturbo-vocals-v1-mlx",
        "stem_subdir": "stems",
        "stem_file": "mel-roformer-zfturbo-vocals-v1-mlx/model.safetensors",
        "mlx_sep_model": "mel-roformer-zfturbo-vocals-v1-mlx",
        "extra_repo": None,
        "expected_mb": 68.0,
    },
    {
        "id": "stem_htdemucs_ft",
        "name": "HTDemucs FT (4 Stem Rapido)",
        "stage": "stems",
        "repo_id": "mlx-audio-separator",
        "stem_subdir": "stems",
        "stem_file": "htdemucs_ft.yaml",
        "mlx_sep_model": "htdemucs_ft.yaml",
        "extra_repo": None,
        "expected_mb": 340.0,
    },
    {
        "id": "dme_bandit_v2",
        "name": "BandIt v2 DnR v3 (Dialoghi / Musica / SFX, 48 kHz)",
        "stage": "stems",
        "repo_id": "jsoncx/bandit-v2",
        "stem_subdir": "stems/bandit_v2",
        "stem_file": "checkpoint-multi.ckpt",
        "fallback_url": "https://zenodo.org/records/12701995/files/checkpoint-multi.ckpt?download=1",
        "extra_repo": None,
        "expected_mb": 447.0,
    },
    {
        "id": "stem_deformer_m",
        "name": "Meta DeFormer-M (12 Stem Musica, 152M)",
        "stage": "stems",
        "repo_id": "facebook/DeFormer",
        "stem_subdir": "stems/deformer",
        "stem_file": "deformer_m.pt",
        "extra_repo": None,
        "expected_mb": 582.0,
    },
    {
        "id": "stem_deformer_s",
        "name": "Meta DeFormer-S (12 Stem Rapido, 46M)",
        "stage": "stems",
        "repo_id": "facebook/DeFormer",
        "stem_subdir": "stems/deformer",
        "stem_file": "deformer_s.pt",
        "extra_repo": None,
        "expected_mb": 176.0,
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
        pack = next((p for p in MODEL_PACKS if p["id"] == model_id), None)
        if pack and pack.get("stem_subdir"):
            return base / pack["stem_subdir"]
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

    def _inspect_pack_files(self, pack: dict, pdir: Path) -> tuple[list[str], bool, bool, bool]:
        req_files = pack.get("required_files") or []
        if not req_files:
            return [], True, True, False
        missing: list[str] = []
        present_count = 0
        for rel in req_files:
            fp = pdir / rel
            if fp.is_file() and fp.stat().st_size > 1024:
                present_count += 1
            else:
                missing.append(rel)
        steer_rel = pack.get("steering_file")
        acc_rel = pack.get("accents_file")
        steering_ready = True if not steer_rel else ((pdir / steer_rel).is_file() and (pdir / steer_rel).stat().st_size > 1024)
        accents_ready = True if not acc_rel else ((pdir / acc_rel).is_file() and (pdir / acc_rel).stat().st_size > 1024)
        return missing, steering_ready, accents_ready, present_count > 0

    def is_installed(self, model_id: str, models_dir: Optional[Path] = None) -> bool:
        pack = next((p for p in MODEL_PACKS if p["id"] == model_id), None)
        pdir = self.pack_dir(model_id, models_dir)
        if pack and pack.get("stem_file"):
            stem_fp = pdir / pack["stem_file"]
            min_bytes = 0 if stem_fp.suffix.lower() in (".yaml", ".yml", ".json") else 1024
            return stem_fp.is_file() and stem_fp.stat().st_size > min_bytes
        if pack and pack.get("required_files"):
            missing, _, _, _ = self._inspect_pack_files(pack, pdir)
            return len(missing) == 0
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
                missing, steering_ready, accents_ready, _ = self._inspect_pack_files(pack, pdir)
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
                        missing_files=missing,
                        steering_ready=steering_ready,
                        accents_ready=accents_ready,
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

    def start_download(self, model_id: str, missing_only: bool = False) -> None:
        pack = next((p for p in MODEL_PACKS if p["id"] == model_id), None)
        if not pack:
            raise KeyError(f"Modello sconosciuto: {model_id}")
        with self._lock:
            if self._states[model_id]["downloading"]:
                return
            self._states[model_id] = {"downloading": True, "progress": 1.0, "error": None}
            self._cancel_flags[model_id].clear()
        self._broadcast()
        t = threading.Thread(target=self._download_worker, args=(pack, missing_only), daemon=True)
        t.start()

    def start_download_missing(self, model_id: str) -> None:
        self.start_download(model_id, missing_only=True)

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
        pack = next((p for p in MODEL_PACKS if p["id"] == model_id), None)
        pdir = self.pack_dir(model_id)
        if pack and pack.get("stem_file") and pack.get("stem_subdir") in ("stems", "stems/deformer"):
            sfp = pdir / pack["stem_file"]
            if sfp.parent != pdir and sfp.parent.exists():
                shutil.rmtree(sfp.parent, ignore_errors=True)
            elif sfp.exists():
                sfp.unlink(missing_ok=True)
        elif pdir.exists():
            shutil.rmtree(pdir, ignore_errors=True)
        with self._lock:
            self._states[model_id] = {"downloading": False, "progress": 0.0, "error": None}
        self._broadcast()

    def _download_worker(self, pack: dict, missing_only: bool = False) -> None:
        mid = pack["id"]
        cancel_ev = self._cancel_flags[mid]
        models_dir = apply_model_env(get_models_dir())
        target_dir = self.pack_dir(mid, models_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        marker = target_dir / ".installed"
        if marker.exists() and not missing_only:
            marker.unlink()

        missing_files, _, _, _ = self._inspect_pack_files(pack, target_dir)
        req_files = pack.get("required_files") or []
        allow_patterns = missing_files if req_files else None
        if req_files and not missing_files:
            marker.write_text("ok", encoding="utf-8")
            with self._lock:
                self._states[mid] = {"downloading": False, "progress": 100.0, "error": None}
            self._broadcast()
            return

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
            from huggingface_hub import hf_hub_download, snapshot_download

            if cancel_ev.is_set():
                raise InterruptedError("Download annullato")

            if pack.get("stem_file"):
                stem_file = pack["stem_file"]
                if mid == "dme_bandit_v2":
                    try:
                        hf_hub_download(
                            repo_id=pack["repo_id"],
                            filename=stem_file,
                            local_dir=str(target_dir),
                            local_dir_use_symlinks=False,
                        )
                    except Exception:
                        import urllib.request

                        dst = target_dir / stem_file
                        urllib.request.urlretrieve(pack["fallback_url"], str(dst))
                elif mid in ("stem_deformer_m", "stem_deformer_s"):
                    hf_hub_download(
                        repo_id=pack["repo_id"],
                        filename=stem_file,
                        local_dir=str(target_dir),
                        local_dir_use_symlinks=False,
                    )
                else:
                    import os, subprocess, sys
                    from tts.manager import _find_tts_python

                    mlx_py = _find_tts_python() or Path(sys.executable)
                    env = os.environ.copy()
                    env["MLX_AUDIO_SEPARATOR_DEMUCS_CACHE_DIR"] = str(target_dir / "demucs")
                    env["HF_HOME"] = str(target_dir / "_hf_cache")
                    env["HF_HUB_CACHE"] = str(target_dir / "_hf_cache")
                    env["HF_HUB_DISABLE_XET"] = "1"
                    mlx_name = pack.get("mlx_sep_model") or stem_file
                    cmd = [
                        str(mlx_py),
                        "-c",
                        "import sys; from mlx_audio_separator import Separator; "
                        "s = Separator(model_file_dir=sys.argv[1]); s.load_model(model_filename=sys.argv[2])",
                        str(target_dir),
                        mlx_name,
                    ]
                    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    if proc.returncode != 0:
                        raise RuntimeError((proc.stderr or proc.stdout or "Download MLX stem fallito").strip().splitlines()[-1])
            else:
                dl_kwargs = dict(
                    repo_id=pack["repo_id"],
                    local_dir=str(target_dir),
                    local_dir_use_symlinks=False,
                    resume_download=True,
                )
                if allow_patterns:
                    dl_kwargs["allow_patterns"] = allow_patterns
                snapshot_download(**dl_kwargs)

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
