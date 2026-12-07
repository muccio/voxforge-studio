import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Tuple

import psutil

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

APP_SUPPORT_DIR = Path.home() / "Library" / "Application Support" / "VoxForgeStudio"
JOBS_DIR = APP_SUPPORT_DIR / "jobs"
TTS_JOBS_DIR = JOBS_DIR / "tts"
CACHE_DIR = APP_SUPPORT_DIR / "cache"
DEFAULT_MODELS_DIR = APP_SUPPORT_DIR / "models"
SETTINGS_FILE = APP_SUPPORT_DIR / "settings.json"


def ensure_app_dirs() -> None:
    APP_SUPPORT_DIR.mkdir(parents=True, exist_ok=True)
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    TTS_JOBS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _load_settings() -> dict:
    ensure_app_dirs()
    if SETTINGS_FILE.exists():
        try:
            return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_settings(data: dict) -> None:
    ensure_app_dirs()
    SETTINGS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def get_models_dir() -> Path:
    settings = _load_settings()
    raw = settings.get("models_dir")
    path = Path(raw).expanduser() if raw else DEFAULT_MODELS_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_tts_models_dir(models_dir: Path | None = None) -> Path:
    base = models_dir or get_models_dir()
    tts_dir = base / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)
    return tts_dir


def get_tts_repo_overrides() -> dict:
    settings = _load_settings()
    raw = settings.get("tts_repo_overrides")
    return dict(raw) if isinstance(raw, dict) else {}


def apply_model_env(models_dir: Path | None = None) -> Path:
    target = models_dir or get_models_dir()
    hf_dir = target / "hf_cache"
    torch_dir = target / "torch_cache"
    hf_dir.mkdir(parents=True, exist_ok=True)
    torch_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_dir)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_dir)
    os.environ["TORCH_HOME"] = str(torch_dir)
    return target


def check_dir_writable(path: Path) -> Tuple[bool, str | None]:
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=str(path), prefix=".vf_write_test_", delete=True):
            pass
        return True, None
    except Exception as exc:
        return False, str(exc)


def get_free_space_gb(path: Path) -> float:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        usage = shutil.disk_usage(str(probe))
        return round(usage.free / (1024 ** 3), 2)
    except Exception:
        return 0.0


def set_models_dir(new_dir: str) -> Path:
    candidate = Path(new_dir).expanduser().resolve()
    ok, err = check_dir_writable(candidate)
    if not ok:
        raise PermissionError(f"Cartella non scrivibile ({candidate}): {err}")
    settings = _load_settings()
    settings["models_dir"] = str(candidate)
    _save_settings(settings)
    apply_model_env(candidate)
    return candidate


def resolve_binary(name: str) -> str:
    env_override = os.environ.get(f"VOXFORGE_{name.upper()}_PATH")
    if env_override and Path(env_override).exists():
        return env_override

    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        # Tauri bundle layout: Contents/Resources/backend/voxforge-backend -> Contents/Resources/bin/
        candidates.extend([
            exe_dir.parent / "bin" / name,
            exe_dir / "bin" / name,
            exe_dir / name,
        ])
    else:
        repo_bin = Path(__file__).resolve().parent.parent / "frontend" / "src-tauri" / "resources" / "bin" / name
        candidates.append(repo_bin)

    for cand in candidates:
        if cand.exists() and os.access(cand, os.X_OK):
            return str(cand)

    found = shutil.which(name)
    return found or name


def get_hardware_telemetry() -> dict:
    vm = psutil.virtual_memory()
    mem_used_gb = round((vm.total - vm.available) / (1024 ** 3), 2)
    mem_total_gb = round(vm.total / (1024 ** 3), 2)
    device = "cpu"
    device_name = "CPU"
    try:
        import torch

        if torch.backends.mps.is_available():
            device = "mps"
            device_name = "Apple Silicon MPS"
        elif torch.cuda.is_available():
            device = "cuda"
            device_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    return {
        "device": device,
        "device_name": device_name,
        "memory_used_gb": mem_used_gb,
        "memory_total_gb": mem_total_gb,
    }


def resolve_stage_device(stage: str) -> Tuple[str, str]:
    try:
        import torch

        has_mps = bool(torch.backends.mps.is_available())
        has_cuda = bool(torch.cuda.is_available())
    except Exception:
        has_mps = False
        has_cuda = False

    if stage == "transcribe":
        # CTranslate2 has no MPS support on macOS; force CPU int8
        if has_cuda:
            return "cuda", "float16"
        return "cpu", "int8"

    if has_mps:
        return "mps", "float32"
    if has_cuda:
        return "cuda", "float16"
    return "cpu", "float32"
