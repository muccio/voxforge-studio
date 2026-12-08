import gc
import os
import shutil
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import soundfile as sf

from config import apply_model_env, get_models_dir

MODE_MODEL_MAP: Dict[str, str] = {
    "music_6": "BS-Roformer-SW.ckpt",
    "music_4_roformer": "BS-Roformer-SW.ckpt",
    "music_4_fast": "htdemucs_ft.yaml",
    "music_2": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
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
        os.environ["MLX_AUDIO_SEPARATOR_DEMUCS_CACHE_DIR"] = str(stems_model_dir / "demucs")

        model_filename = MODE_MODEL_MAP.get(mode, "BS-Roformer-SW.ckpt")
        if progress_cb:
            progress_cb(10.0, f"Inizializzazione motore MLX ({model_filename})...")

        Separator = None
        is_mlx = False
        try:
            from mlx_audio_separator import Separator as MlxSeparator

            Separator = MlxSeparator
            is_mlx = True
        except Exception:
            try:
                from audio_separator.separator import Separator as TorchSeparator

                Separator = TorchSeparator
            except Exception as exc:
                raise RuntimeError(
                    f"Motore separazione stem non installato (mlx-audio-separator): {exc}. "
                    "Esegui ./scripts/setup_macos.sh."
                )

        raw_out_dir = job_dir / "_raw_stems"
        raw_out_dir.mkdir(parents=True, exist_ok=True)

        sep_kwargs = dict(
            model_file_dir=str(stems_model_dir),
            output_dir=str(raw_out_dir),
            output_format="WAV",
        )
        if is_mlx:
            # Tuned for Apple Silicon M2 Max 64 GB Unified RAM
            sep_kwargs.update(
                {
                    "write_workers": 4,
                    "cache_clear_policy": "deferred",
                    "mdx_params": {"overlap": 0.75 if quality == "studio" else 0.5},
                }
            )

        try:
            separator = Separator(**sep_kwargs)
        except TypeError:
            separator = Separator(
                model_file_dir=str(stems_model_dir),
                output_dir=str(raw_out_dir),
                output_format="WAV",
            )

        if progress_cb:
            progress_cb(25.0, f"Caricamento modello {model_filename} su Apple Silicon GPU...")
        separator.load_model(model_filename=model_filename)

        if progress_cb:
            progress_cb(45.0, "Separazione tracce musicali in corso...")
        out_files = separator.separate(str(input_wav))

        if progress_cb:
            progress_cb(82.0, "Normalizzazione 24-bit WAV e rifinitura stem...")

        stem_map: Dict[str, Path] = {}
        for f in out_files or []:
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

        del separator
        gc.collect()
        try:
            import mlx.core as mx

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
        except Exception:
            pass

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
