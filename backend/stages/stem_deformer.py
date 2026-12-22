import gc
import os
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import soundfile as sf

from config import apply_model_env, get_models_dir

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

DEFORMER_STEM_LABELS: Dict[str, str] = {
    "vocals": "Voce",
    "drums": "Batteria",
    "bass": "Basso",
    "piano": "Piano",
    "ac_guitar": "Chitarra Acustica",
    "e_guitar": "Chitarra Elettrica",
    "keys": "Tastiere / Synth",
    "strings": "Archi",
    "wind": "Fiati",
    "pitched_perc": "Percussioni Intonate",
    "sitar": "Sitar",
    "sfx": "Effetti (SFX)",
}

DEFORMER_CHECKPOINTS: Dict[str, str] = {
    "music_deformer_m": "deformer_m.pt",
    "music_deformer_s": "deformer_s.pt",
}


def _vendor_deformer_dir() -> Optional[Path]:
    candidates: List[Path] = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "vendor" / "deformer")
    repo_backend = Path(__file__).resolve().parent.parent
    candidates.append(repo_backend / "vendor" / "deformer")
    for c in candidates:
        if c.is_dir():
            return c
    return None


def _peak_db(wav_path: Path) -> tuple[float, float]:
    data, sr = sf.read(str(wav_path), dtype="float32")
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    db = round(20.0 * float(np.log10(max(peak, 1e-6))), 1)
    dur = round(float(len(data)) / float(sr), 2) if sr else 0.0
    return db, dur


class StemDeFormerStage:
    """12-stem latent music source separation via Meta/Facebook Research DeFormer."""

    def separate(
        self,
        input_wav: Path,
        job_dir: Path,
        mode: str = "music_deformer_m",
        overlap: float = 0.5,
        batch_size: int = 2,
        stems: Optional[List[str]] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> List[dict]:
        vendor_dir = _vendor_deformer_dir()
        if not vendor_dir:
            raise RuntimeError(
                "Repository vendor DeFormer non trovato in backend/vendor/deformer. "
                "Esegui ./scripts/setup_macos.sh per clonarlo."
            )

        ckpt_name = DEFORMER_CHECKPOINTS.get(mode, "deformer_m.pt")
        models_dir = apply_model_env(get_models_dir())
        ckpt_path = models_dir / "stems" / "deformer" / ckpt_name
        if not ckpt_path.is_file():
            raise RuntimeError(
                f"Checkpoint DeFormer non trovato ({ckpt_path}). Scarica il modello prima di procedere."
            )

        if str(vendor_dir) not in sys.path:
            sys.path.insert(0, str(vendor_dir))

        import torch
        import torchaudio
        from deformer import Separator, load_model, read_audio

        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
        if progress_cb:
            progress_cb(12.0, f"Caricamento {ckpt_name} su {device_str.upper()}...")

        model = None
        try:
            try:
                model = load_model(str(ckpt_path), device=device_str)
            except Exception:
                device_str = "cpu"
                model = load_model(str(ckpt_path), device="cpu")

            wav, sr = read_audio(str(input_wav))
            wav = wav.float().reshape(-1, wav.shape[-1])
            if wav.shape[0] == 1 and model.cfg.audio_channels == 2:
                wav = wav.repeat(2, 1)
            n_in = wav.shape[-1]
            model_sr = int(model.cfg.sample_rate)
            wav_model = torchaudio.functional.resample(wav, sr, model_sr) if sr != model_sr else wav

            safe_overlap = max(0.0, min(0.85, float(overlap)))
            safe_bs = max(1, min(8, int(batch_size)))
            sep = Separator(model, overlap=safe_overlap, batch_size=safe_bs)

            seg = model.cfg.segment_samples
            n_pad = wav_model.shape[-1]
            wav_padded = torch.nn.functional.pad(wav_model.float().cpu(), (0, max(0, seg - n_pad)))
            starts = sep._window_starts(wav_padded.shape[-1])
            weight = torch.hann_window(seg, periodic=True).clamp_min(1e-2)
            acc = torch.zeros(len(model.cfg.sources), wav_padded.shape[0], wav_padded.shape[-1])
            norm = torch.zeros(wav_padded.shape[-1])

            total_batches = max(1, (len(starts) + safe_bs - 1) // safe_bs)
            with torch.no_grad():
                for b_idx, i in enumerate(range(0, len(starts), safe_bs), start=1):
                    batch_starts = starts[i : i + safe_bs]
                    chunks = torch.stack([wav_padded[:, s : s + seg] for s in batch_starts]).to(sep.device)
                    try:
                        out_b = model(chunks).float().cpu()
                    except Exception:
                        # Automatic fallback MPS -> CPU if an op hits Metal limits
                        if str(sep.device) != "cpu":
                            model.to("cpu")
                            out_b = model(chunks.cpu()).float().cpu()
                        else:
                            raise
                    for s, stem_chunk in zip(batch_starts, out_b):
                        acc[..., s : s + seg] += stem_chunk * weight
                        norm[s : s + seg] += weight
                    if progress_cb:
                        pct = 20.0 + (b_idx / total_batches) * 68.0
                        progress_cb(pct, f"Separazione DeFormer batch {b_idx}/{total_batches}...")

            out_all = (acc / norm.clamp_min(1e-8))[..., :n_pad]
            valid_sources = list(model.cfg.sources)
            requested = [s for s in (stems or valid_sources) if s in valid_sources] or valid_sources

            if progress_cb:
                progress_cb(90.0, f"Salvataggio {len(requested)} stem 24-bit WAV...")

            order = list(DEFORMER_STEM_LABELS.keys())
            ordered = [k for k in order if k in requested] + [k for k in requested if k not in order]
            results: List[dict] = []
            for name in ordered:
                sig = out_all[valid_sources.index(name)]
                if sr != model_sr:
                    sig = torchaudio.functional.resample(sig, model_sr, sr)
                sig = sig[..., :n_in].contiguous()
                dst = job_dir / f"{name}.wav"
                sf.write(str(dst), sig.detach().float().cpu().numpy().T, sr, subtype="PCM_24")
                db, dur = _peak_db(dst)
                results.append(
                    {
                        "id": name,
                        "label": DEFORMER_STEM_LABELS.get(name, name.title()),
                        "path": str(dst),
                        "peak_db": db,
                        "duration": dur,
                    }
                )

            if progress_cb:
                progress_cb(100.0, f"Separazione DeFormer completata ({len(results)} stem).")
            return results
        finally:
            if model is not None:
                del model
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
