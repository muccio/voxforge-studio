import gc
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import soundfile as sf

from config import apply_model_env, get_models_dir

MODE_MODEL_MAP: Dict[str, tuple[str, str]] = {
    "music_6": ("bs-roformer-sw", "models/bs-roformer-sw"),
    "music_4_roformer": ("bs-roformer-sw", "models/bs-roformer-sw"),
    "music_4_fast": ("htdemucs_ft", "models/htdemucs_ft"),
    "music_2": ("mel-roformer-zfturbo-vocals-v1", "models/mel-roformer-zfturbo-vocals-v1"),
}

STEM_LABELS: Dict[str, str] = {
    "vocals": "Voce",
    "instrumental": "Base / Strumentale",
    "drums": "Batteria",
    "bass": "Basso",
    "guitar": "Chitarra",
    "piano": "Piano",
    "other": "Altri Strumenti",
}


def _peak_db(wav_path: Path) -> tuple[float, float]:
    data, sr = sf.read(str(wav_path), dtype="float32")
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    db = round(20.0 * float(np.log10(max(peak, 1e-6))), 1)
    dur = round(float(len(data)) / float(sr), 2) if sr else 0.0
    return db, dur


def _detect_stem_key(filename: str) -> str:
    low = filename.lower()
    for key in ("vocals", "instrumental", "drums", "bass", "guitar", "piano", "other"):
        if f"({key})" in low or f"_{key}" in low or low.startswith(key):
            return key
    if "no_vocals" in low or "accompaniment" in low:
        return "instrumental"
    return Path(filename).stem.lower()


def _fold_to_four_stems(stem_files: Dict[str, Path], job_dir: Path) -> Dict[str, Path]:
    """Fold guitar + piano + other into a single phase-aligned 'other.wav' (24-bit)."""
    fold_keys = [k for k in ("guitar", "piano", "other") if k in stem_files]
    if len(fold_keys) <= 1:
        return stem_files

    arrays: List[np.ndarray] = []
    sr_out = 44100
    max_len = 0
    ch = 2
    for k in fold_keys:
        arr, sr = sf.read(str(stem_files[k]), dtype="float32")
        if arr.ndim == 1:
            arr = np.stack([arr, arr], axis=1)
        sr_out = sr
        ch = arr.shape[1]
        max_len = max(max_len, arr.shape[0])
        arrays.append(arr)

    mix = np.zeros((max_len, ch), dtype=np.float32)
    for arr in arrays:
        mix[: arr.shape[0]] += arr
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.995:
        mix *= 0.99 / peak

    other_out = job_dir / "other.wav"
    sf.write(str(other_out), mix, sr_out, subtype="PCM_24")
    for k in ("guitar", "piano"):
        if k in stem_files:
            stem_files[k].unlink(missing_ok=True)
            stem_files.pop(k, None)
    stem_files["other"] = other_out
    return stem_files


class StemMusicStage:
    def separate(
        self,
        input_wav: Path,
        job_dir: Path,
        mode: str = "music_6",
        quality: str = "balanced",
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> List[dict]:
        models_dir = apply_model_env(get_models_dir())
        stems_model_dir = models_dir / "stems"
        stems_model_dir.mkdir(parents=True, exist_ok=True)

        model_name, model_rel_dir = MODE_MODEL_MAP.get(mode, ("bs-roformer-sw", "models/bs-roformer-sw"))
        local_model_dir = stems_model_dir / model_rel_dir
        raw_out_dir = job_dir / "_raw_stems"
        raw_out_dir.mkdir(parents=True, exist_ok=True)

        if progress_cb:
            progress_cb(12.0, f"Inizializzazione motore MLX ({model_name})...")

        # Run mlx-audio-separator in the isolated MLX venv (numpy>=2 + mlx>=0.32)
        from tts.manager import _find_tts_python

        mlx_py = _find_tts_python() or Path(sys.executable)
        env = os.environ.copy()
        env["MLX_AUDIO_SEPARATOR_DEMUCS_CACHE_DIR"] = str(stems_model_dir / "demucs")
        env["HF_HOME"] = str(stems_model_dir / "_hf_cache")
        env["HF_HUB_CACHE"] = str(stems_model_dir / "_hf_cache")
        env["HF_HUB_DISABLE_XET"] = "1"

        runner = """
import json, sys
from pathlib import Path
from mlx_audio_separator import Separator

model_dir = sys.argv[1]
model_name = sys.argv[2]
input_wav = sys.argv[3]
out_dir = sys.argv[4]
quality = sys.argv[5]

kwargs = dict(
    model_file_dir=model_dir,
    output_dir=out_dir,
    output_format="WAV",
    write_workers=4,
    cache_clear_policy="deferred",
)
try:
    sep = Separator(**kwargs)
except TypeError:
    sep = Separator(model_file_dir=model_dir, output_dir=out_dir, output_format="WAV")

# Support loading by local safetensors/dir or official MLX model name
candidates = [model_name]
mdir = Path(model_dir)
for p in list(mdir.glob("*.safetensors")) + list(mdir.glob("*.ckpt")):
    candidates.insert(0, p.name)
loaded = False
last_err = None
for cand in candidates:
    try:
        sep.load_model(model_filename=cand)
        loaded = True
        break
    except Exception as exc:
        last_err = exc
if not loaded:
    raise RuntimeError(f"Impossibile caricare modello {model_name}: {last_err}")

files = sep.separate(input_wav)
print("VOXFORGE_STEMS_JSON:" + json.dumps([str(f) for f in (files or [])]))
"""
        if progress_cb:
            progress_cb(30.0, f"Separazione tracce musicali su Apple Silicon MLX ({model_name})...")

        proc = subprocess.run(
            [
                str(mlx_py),
                "-c",
                runner,
                str(local_model_dir if local_model_dir.exists() else stems_model_dir),
                model_name,
                str(input_wav),
                str(raw_out_dir),
                quality,
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "Errore sconosciuto").strip().splitlines()[-1]
            raise RuntimeError(f"mlx-audio-separator fallito: {err_tail}")

        out_files: List[str] = []
        for line in proc.stdout.splitlines():
            if line.startswith("VOXFORGE_STEMS_JSON:"):
                out_files = json.loads(line.split("VOXFORGE_STEMS_JSON:", 1)[1])

        if progress_cb:
            progress_cb(82.0, "Normalizzazione 24-bit WAV e rifinitura stem...")

        stem_map: Dict[str, Path] = {}
        for f in out_files:
            src = Path(f)
            if not src.is_absolute():
                src = raw_out_dir / src
            if not src.exists():
                continue
            key = _detect_stem_key(src.name)
            dst = job_dir / f"{key}.wav"
            data, sr = sf.read(str(src), dtype="float32")
            sf.write(str(dst), data, sr, subtype="PCM_24")
            stem_map[key] = dst

        shutil.rmtree(raw_out_dir, ignore_errors=True)

        if mode == "music_4_roformer":
            stem_map = _fold_to_four_stems(stem_map, job_dir)

        gc.collect()
        order = ["vocals", "instrumental", "drums", "bass", "guitar", "piano", "other"]
        ordered_keys = [k for k in order if k in stem_map] + [k for k in stem_map if k not in order]
        results: List[dict] = []
        for k in ordered_keys:
            p = stem_map[k]
            db, dur = _peak_db(p)
            results.append(
                {
                    "id": k,
                    "label": STEM_LABELS.get(k, k.title()),
                    "path": str(p),
                    "peak_db": db,
                    "duration": dur,
                }
            )
        if progress_cb:
            progress_cb(100.0, f"Separazione completata ({len(results)} stem).")
        return results
