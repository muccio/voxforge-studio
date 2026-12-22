import gc
import json
import os
import subprocess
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


_SUBPROCESS_RUNNER = r"""
import gc, json, math, os, sys, time
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

vendor_dir = sys.argv[1]
ckpt_path = sys.argv[2]
input_wav = sys.argv[3]
job_dir = Path(sys.argv[4])
overlap = float(sys.argv[5])
batch_size = int(sys.argv[6])
stems_json = sys.argv[7]

sys.path.insert(0, vendor_dir)

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

from deformer import load_model
from deformer.model.layers import JointAttention


def emit(pct: float, msg: str) -> None:
    print(f"VOXFORGE_PROGRESS:{pct:.1f}:{msg}", flush=True)


def _resample_audio(arr: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return arr
    g = math.gcd(orig_sr, target_sr)
    return resample_poly(arr, target_sr // g, orig_sr // g, axis=-1).astype(np.float32)


def _patch_mps_attention(is_old_torch: bool) -> None:
    def _chunked_sdpa(q, k, v, batch_chunk=16, q_chunk=512):
        B, H, L, D = q.shape
        out = torch.empty_like(q)
        for b0 in range(0, B, batch_chunk):
            b1 = min(b0 + batch_chunk, B)
            kb, vb = k[b0:b1], v[b0:b1]
            if is_old_torch and L > q_chunk:
                for q0 in range(0, L, q_chunk):
                    q1 = min(q0 + q_chunk, L)
                    out[b0:b1, :, q0:q1, :] = F.scaled_dot_product_attention(
                        q[b0:b1, :, q0:q1, :], kb, vb
                    )
            else:
                out[b0:b1] = F.scaled_dot_product_attention(q[b0:b1], kb, vb)
        return out

    def _patched_forward(self, x, ids):
        B, L, C = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        cos, sin = self.rope(ids)
        q = self.rope.rotate(self.q_norm(q), cos, sin)
        k = self.rope.rotate(self.k_norm(k), cos, sin)
        # On MPS, chunk when attention matrix would otherwise exceed safe VRAM budget
        if q.device.type == "mps" and (is_old_torch or B > 256) and B * self.num_heads * L * L > 16_000_000:
            o = _chunked_sdpa(q, k, v, batch_chunk=16 if is_old_torch else 64, q_chunk=512)
        else:
            o = F.scaled_dot_product_attention(q, k, v)
        return self.out(o.transpose(1, 2).reshape(B, L, C))

    JointAttention.forward = _patched_forward


def _run_forward(model, chunks_cpu: torch.Tensor, device_str: str, use_fp16: bool) -> torch.Tensor:
    B, _, L = chunks_cpu.shape
    pad = model.cfg.stft_padding()
    # Keep STFT/iSTFT on CPU (takes ~5ms, avoids MPS aten::unfold_backward fallback)
    spec = model._stft(F.pad(chunks_cpu, (0, pad))).to(device_str)
    if use_fp16:
        spec = spec.half()
    latent, levels = model._encode(spec)
    slots = model.bottleneck(latent)
    stems_spec = model._decode(slots.permute(0, 1, 4, 2, 3).flatten(0, 1), levels, model.n_slots)
    stems = model._istft(stems_spec.float().cpu(), B)[..., :L]
    return stems


def _fmt_eta(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    if s < 60:
        return f"~{s}s rimasti"
    m, rem = divmod(s, 60)
    return f"~{m}m {rem:02d}s rimasti"


def main() -> None:
    torch_ver = tuple(int(x) for x in torch.__version__.split(".")[:2] if x.isdigit())
    is_old_torch = torch_ver < (2, 10)
    _patch_mps_attention(is_old_torch)

    device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    use_fp16 = device_str == "mps"
    tag = f"{device_str.upper()} FP16 (PyTorch {torch.__version__})" if use_fp16 else f"CPU (PyTorch {torch.__version__})"
    emit(12.0, f"Caricamento {Path(ckpt_path).name} su {tag}...")

    model = None
    try:
        try:
            model = load_model(ckpt_path, device=device_str)
            if use_fp16:
                model = model.half()
        except Exception:
            device_str = "cpu"
            use_fp16 = False
            model = load_model(ckpt_path, device="cpu")

        data, sr = sf.read(input_wav, dtype="float32")
        if data.ndim == 1:
            wav_np = np.stack([data, data], axis=0)
        else:
            wav_np = data.T
            if wav_np.shape[0] == 1 and model.cfg.audio_channels == 2:
                wav_np = np.repeat(wav_np, 2, axis=0)
            elif wav_np.shape[0] > model.cfg.audio_channels:
                wav_np = wav_np[: model.cfg.audio_channels]

        n_in = wav_np.shape[-1]
        model_sr = int(model.cfg.sample_rate)
        wav_model_np = _resample_audio(wav_np, sr, model_sr)
        wav_model = torch.from_numpy(np.ascontiguousarray(wav_model_np)).float()

        safe_overlap = max(0.0, min(0.85, overlap))
        safe_bs = max(1, min(8, batch_size))
        seg = int(model.cfg.segment_samples)
        n_pad = wav_model.shape[-1]
        wav_padded = F.pad(wav_model, (0, max(0, seg - n_pad)))

        hop = max(1, int(round(seg * (1.0 - safe_overlap))))
        total_len = wav_padded.shape[-1]
        starts = list(range(0, max(1, total_len - seg + 1), hop))
        if starts[-1] + seg < total_len:
            starts.append(total_len - seg)

        weight = torch.hann_window(seg, periodic=True).clamp_min(1e-2)
        acc = torch.zeros(len(model.cfg.sources), wav_padded.shape[0], total_len)
        norm = torch.zeros(total_len)

        total_batches = max(1, (len(starts) + safe_bs - 1) // safe_bs)
        emit(
            18.0,
            f"Modello pronto su {tag} — elaborazione batch 1/{total_batches} ({len(starts)} finestre da 4s)...",
        )

        t_loop = time.time()
        with torch.no_grad():
            for b_idx, i in enumerate(range(0, len(starts), safe_bs), start=1):
                batch_starts = starts[i : i + safe_bs]
                chunks = torch.stack([wav_padded[:, s : s + seg] for s in batch_starts])
                out_b = _run_forward(model, chunks, device_str, use_fp16)
                if not torch.isfinite(out_b).all():
                    # Rare fp16 overflow safeguard: retry batch in fp32
                    model.float()
                    use_fp16 = False
                    out_b = _run_forward(model, chunks, device_str, False)
                for s, stem_chunk in zip(batch_starts, out_b):
                    acc[..., s : s + seg] += stem_chunk * weight
                    norm[s : s + seg] += weight
                elapsed = time.time() - t_loop
                eta = (elapsed / b_idx) * (total_batches - b_idx)
                pct = 20.0 + (b_idx / total_batches) * 68.0
                eta_str = f" ({_fmt_eta(eta)})" if b_idx < total_batches else ""
                emit(pct, f"Separazione DeFormer batch {b_idx}/{total_batches}{eta_str}...")

        out_all = (acc / norm.clamp_min(1e-8))[..., :n_pad]
        valid_sources = list(model.cfg.sources)
        req_stems = json.loads(stems_json) if stems_json else []
        requested = [s for s in (req_stems or valid_sources) if s in valid_sources] or valid_sources

        emit(90.0, f"Salvataggio {len(requested)} stem 24-bit WAV...")
        saved = []
        for name in requested:
            sig = out_all[valid_sources.index(name)].detach().float().cpu().numpy()
            if sr != model_sr:
                sig = _resample_audio(sig, model_sr, sr)
            sig = sig[..., :n_in]
            dst = job_dir / f"{name}.wav"
            sf.write(str(dst), sig.T, sr, subtype="PCM_24")
            saved.append(name)

        print("VOXFORGE_DEFORMER_JSON:" + json.dumps(saved), flush=True)
    finally:
        if model is not None:
            del model
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
"""


class StemDeFormerStage:
    """12-stem latent music source separation via Meta/Facebook Research DeFormer."""

    def separate(
        self,
        input_wav: Path,
        job_dir: Path,
        mode: str = "music_deformer_m",
        overlap: float = 0.25,
        batch_size: int = 1,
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

        # Prefer tts-venv (PyTorch 2.15+ with native Metal FlashAttention on MPS)
        from tts.manager import _find_tts_python

        py_exe = _find_tts_python() or Path(sys.executable)
        env = os.environ.copy()
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        env["PYTHONUNBUFFERED"] = "1"

        cmd = [
            str(py_exe),
            "-u",
            "-c",
            _SUBPROCESS_RUNNER,
            str(vendor_dir),
            str(ckpt_path),
            str(input_wav),
            str(job_dir),
            str(max(0.0, min(0.85, float(overlap)))),
            str(max(1, min(8, int(batch_size)))),
            json.dumps(stems or []),
        ]

        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        saved_names: List[str] = []
        tail_lines: List[str] = []
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("VOXFORGE_PROGRESS:"):
                parts = line.split(":", 2)
                if len(parts) == 3 and progress_cb:
                    try:
                        progress_cb(float(parts[1]), parts[2])
                    except ValueError:
                        pass
            elif line.startswith("VOXFORGE_DEFORMER_JSON:"):
                saved_names = json.loads(line.split("VOXFORGE_DEFORMER_JSON:", 1)[1])
            else:
                tail_lines.append(line)
                if len(tail_lines) > 25:
                    tail_lines.pop(0)

        rc = proc.wait()
        if rc != 0:
            err_tail = tail_lines[-1] if tail_lines else f"exit code {rc}"
            raise RuntimeError(f"Separazione DeFormer fallita: {err_tail}")

        order = list(DEFORMER_STEM_LABELS.keys())
        ordered = [k for k in order if k in saved_names] + [k for k in saved_names if k not in order]
        results: List[dict] = []
        for name in ordered:
            dst = job_dir / f"{name}.wav"
            if not dst.is_file():
                continue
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
