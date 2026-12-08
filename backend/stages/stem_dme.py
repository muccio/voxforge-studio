import gc
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np
import soundfile as sf

from config import apply_model_env, get_models_dir, resolve_binary

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"


def _vendor_bandit_dir() -> Optional[Path]:
    candidates = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "vendor" / "bandit_v2")
    repo_backend = Path(__file__).resolve().parent.parent
    candidates.append(repo_backend / "vendor" / "bandit_v2")
    for c in candidates:
        if c.is_dir():
            return c
    return None


def _resample_48k_stereo(src: Path, dst: Path) -> None:
    ffmpeg = resolve_binary("ffmpeg")
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(src),
        "-vn",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-c:a",
        "pcm_s24le",
        str(dst),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg 48kHz stereo fallito: {proc.stderr.strip()}")


def _peak_db(wav_path: Path) -> tuple[float, float]:
    data, sr = sf.read(str(wav_path), dtype="float32")
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    db = round(20.0 * float(np.log10(max(peak, 1e-6))), 1)
    dur = round(float(len(data)) / float(sr), 2) if sr else 0.0
    return db, dur


class StemDmeStage:
    """Cinematic Dialogue / Music / SFX separation using BandIt v2 (DnR v3, 48 kHz)."""

    def separate(
        self,
        input_media: Path,
        job_dir: Path,
        quality: str = "balanced",
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> List[dict]:
        vendor_dir = _vendor_bandit_dir()
        if not vendor_dir:
            raise RuntimeError(
                "Repository vendor BandIt v2 non trovato in backend/vendor/bandit_v2. "
                "Esegui ./scripts/setup_macos.sh per clonarlo."
            )

        models_dir = apply_model_env(get_models_dir())
        ckpt_path = models_dir / "stems" / "bandit_v2" / "checkpoint-multi.ckpt"
        if not ckpt_path.is_file():
            raise RuntimeError(
                f"Checkpoint BandIt v2 non trovato ({ckpt_path}). Scarica il modello 'dme_bandit_v2'."
            )

        if str(vendor_dir) not in sys.path:
            sys.path.insert(0, str(vendor_dir))

        if progress_cb:
            progress_cb(10.0, "Conversione audio 48 kHz stereo...")

        wav_48k = job_dir / "_dme_input_48k.wav"
        _resample_48k_stereo(input_media, wav_48k)
        audio, sr = sf.read(str(wav_48k), dtype="float32")
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=1)
        total_samples = audio.shape[0]

        import types
        import torch

        if "pytorch_lightning" not in sys.modules:
            pl_shim = types.ModuleType("pytorch_lightning")
            pl_shim.LightningModule = torch.nn.Module
            sys.modules["pytorch_lightning"] = pl_shim

        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        if progress_cb:
            progress_cb(22.0, f"Caricamento BandIt v2 su {str(device).upper()}...")

        model = None
        try:
            from src.models.bandit.bandit import Bandit

            model = Bandit(
                in_channels=1,
                stems=["speech", "music", "sfx"],
                band_type="musical",
                n_bands=64,
                normalize_channel_independently=False,
                treat_channel_as_feature=True,
                n_sqm_modules=8,
                emb_dim=128,
                rnn_dim=256,
                bidirectional=True,
                rnn_type="GRU",
                mlp_dim=512,
                hidden_activation="Tanh",
                hidden_activation_kwargs=None,
                complex_mask=True,
                use_freq_weights=True,
                n_fft=2048,
                win_length=2048,
                hop_length=512,
                window_fn="hann_window",
                wkwargs=None,
                power=None,
                center=True,
                normalized=True,
                pad_mode="reflect",
                onesided=True,
                fs=48000,
                bandsplit_precisions="32",
                tf_model_precisions="32",
                mask_estim_precisions="32",
            )
            ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            clean_state = {k.replace("model.", "", 1): v for k, v in state.items() if k.startswith("model.")}
            model.load_state_dict(clean_state, strict=True)
            model = model.float().to(device)
            model.eval()

            chunk_sec = 8.0
            hop_sec = 2.0 if quality == "studio" else 4.0
            chunk_len = int(chunk_sec * sr)
            hop_len = int(hop_sec * sr)
            win = np.hanning(chunk_len).astype(np.float32)

            stem_keys = ("speech", "music", "sfx")
            out_accum = {k: np.zeros((total_samples, 2), dtype=np.float32) for k in stem_keys}
            win_accum = np.zeros(total_samples, dtype=np.float32)

            starts = list(range(0, max(1, total_samples - chunk_len + 1), hop_len))
            if not starts or starts[-1] + chunk_len < total_samples:
                starts.append(max(0, total_samples - chunk_len))

            with torch.no_grad():
                for idx, start in enumerate(starts):
                    end = min(start + chunk_len, total_samples)
                    seg = audio[start:end]
                    actual = seg.shape[0]
                    if actual < chunk_len:
                        seg = np.pad(seg, ((0, chunk_len - actual), (0, 0)))

                    # Batch [2, 1, T] so L+R channels run together on MPS
                    batch = torch.from_numpy(seg.T[:, None, :]).to(device)
                    pred = model({"mixture": {"audio": batch}}, mode="inference")
                    est = pred.get("estimates", pred) if isinstance(pred, dict) else pred

                    w = win[:actual]
                    win_accum[start:end] += w
                    for k in stem_keys:
                        val = est.get(k) if isinstance(est, dict) else None
                        if val is None and k == "speech" and isinstance(est, dict):
                            val = est.get("dialogue")
                        if val is None:
                            continue
                        if isinstance(val, dict) and "audio" in val:
                            val = val["audio"]
                        arr = val.detach().cpu().numpy()
                        if arr.ndim == 3:
                            arr = arr[:, 0, :]
                        arr_stereo = arr.T[:actual]
                        out_accum[k][start:end] += arr_stereo * w[:, None]

                    if progress_cb:
                        pct = 28.0 + ((idx + 1) / max(1, len(starts))) * 64.0
                        progress_cb(pct, f"Separazione DME chunk {idx + 1}/{len(starts)}...")

            norm = np.maximum(win_accum, 1e-6)[:, None]
            mapping = [
                ("dialogue", "Dialoghi", out_accum["speech"] / norm),
                ("music", "Musica", out_accum["music"] / norm),
                ("sfx", "Effetti (SFX)", out_accum["sfx"] / norm),
            ]
            results: List[dict] = []
            for sid, label, data in mapping:
                dst = job_dir / f"{sid}.wav"
                sf.write(str(dst), data.astype(np.float32), 48000, subtype="PCM_24")
                db, dur = _peak_db(dst)
                results.append(
                    {
                        "id": sid,
                        "label": label,
                        "path": str(dst),
                        "peak_db": db,
                        "duration": dur,
                    }
                )
            wav_48k.unlink(missing_ok=True)
            if progress_cb:
                progress_cb(100.0, "Separazione DME 48 kHz completata.")
            return results
        finally:
            if model is not None:
                del model
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
