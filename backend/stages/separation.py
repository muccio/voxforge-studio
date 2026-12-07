import gc
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

from audio_utils import process_in_chunks, resample_audio_array
from config import apply_model_env, get_models_dir, resolve_stage_device


class SeparationStage:
    def __init__(self) -> None:
        self.clearvoice_model = None
        self.vad_model = None
        self.get_speech_timestamps = None
        self.device = "cpu"

    def load(self) -> None:
        models_dir = apply_model_env(get_models_dir())
        pack_dir = models_dir / "clearervoice"
        pack_dir.mkdir(parents=True, exist_ok=True)
        self.device, _ = resolve_stage_device("separate")

        from clearvoice import ClearVoice

        # ClearVoice hardcodes relative checkpoint_dir ("checkpoints/MossFormer2_SS_16K").
        # Switch cwd to the writable pack_dir so it never writes to "/" in a macOS .app bundle
        # and reuses any checkpoint files already downloaded in pack_dir.
        ckpt_dir = pack_dir / "checkpoints" / "MossFormer2_SS_16K"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if (pack_dir / "last_best_checkpoint").is_file() and (pack_dir / "last_best_checkpoint.pt").is_file():
            for fname in ("last_best_checkpoint", "last_best_checkpoint.pt"):
                src = pack_dir / fname
                dst = ckpt_dir / fname
                if not dst.exists():
                    try:
                        dst.symlink_to(src)
                    except OSError:
                        pass

        prev_cwd = os.getcwd()
        try:
            os.chdir(str(pack_dir))
            self.clearvoice_model = ClearVoice(
                task="speech_separation",
                model_names=["MossFormer2_SS_16K"],
            )
        finally:
            try:
                os.chdir(prev_cwd)
            except OSError:
                pass

        # Load Silero VAD from local cache/hub
        try:
            import torch
            from silero_vad import get_speech_timestamps, load_silero_vad

            self.vad_model = load_silero_vad()
            self.get_speech_timestamps = get_speech_timestamps
            _ = torch
        except Exception:
            try:
                import torch

                vad_cache = pack_dir / "silero_vad"
                if vad_cache.exists():
                    torch.hub.set_dir(str(vad_cache))
                model, utils = torch.hub.load(
                    repo_or_dir="snakers4/silero-vad",
                    model="silero_vad",
                    trust_repo=True,
                )
                self.vad_model = model
                self.get_speech_timestamps = utils[0]
            except Exception:
                self.vad_model = None

    def _run_vad_gate(self, audio_16k: np.ndarray) -> np.ndarray:
        if self.vad_model is None or self.get_speech_timestamps is None:
            return audio_16k
        import torch

        tensor = torch.from_numpy(audio_16k.astype(np.float32))
        timestamps = self.get_speech_timestamps(tensor, self.vad_model, sampling_rate=16000)
        if not timestamps:
            return audio_16k
        mask = np.zeros_like(audio_16k, dtype=np.float32)
        pad = int(0.15 * 16000)
        for ts in timestamps:
            s = max(0, int(ts["start"]) - pad)
            e = min(len(audio_16k), int(ts["end"]) + pad)
            mask[s:e] = 1.0
        return audio_16k * np.maximum(mask, 0.08)

    def process(self, input_wav: Path, job_dir: Path, speakers: str = "auto") -> Tuple[List[Path], int]:
        if self.clearvoice_model is None:
            self.load()

        audio, sr = sf.read(str(input_wav), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        audio_16k = resample_audio_array(audio, sr, 16000)
        gated_16k = self._run_vad_gate(audio_16k)

        if speakers == "1":
            out_path = job_dir / "speaker_1.wav"
            sf.write(str(out_path), resample_audio_array(gated_16k, 16000, 48000), 48000, subtype="PCM_24")
            return [out_path], 1

        spk1_chunks: List[np.ndarray] = []
        spk2_chunks: List[np.ndarray] = []

        def separate_chunk(seg: np.ndarray, seg_sr: int) -> np.ndarray:
            tmp_in = job_dir / "_tmp_sep_in.wav"
            sf.write(str(tmp_in), seg, seg_sr, subtype="PCM_16")
            output = self.clearvoice_model(input_path=str(tmp_in), online_write=False)
            tmp_in.unlink(missing_ok=True)
            if isinstance(output, dict):
                vals = list(output.values())[0]
            else:
                vals = output
            arr = np.asarray(vals, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[0] >= 2:
                s1 = arr[0][: len(seg)]
                s2 = arr[1][: len(seg)]
            elif arr.ndim == 2 and arr.shape[1] >= 2:
                s1 = arr[:, 0][: len(seg)]
                s2 = arr[:, 1][: len(seg)]
            else:
                s1 = arr.flatten()[: len(seg)]
                s2 = np.zeros_like(s1)
            spk1_chunks.append(s1)
            spk2_chunks.append(s2)
            return s1

        # Run chunked separation
        s1_16k = process_in_chunks(gated_16k, 16000, separate_chunk, chunk_sec=12.0, overlap_sec=0.25)
        if spk2_chunks:
            s2_raw = np.concatenate(spk2_chunks)[: len(gated_16k)]
            if len(s2_raw) < len(gated_16k):
                s2_raw = np.pad(s2_raw, (0, len(gated_16k) - len(s2_raw)))
        else:
            s2_raw = np.zeros_like(s1_16k)

        rms1 = float(np.sqrt(np.mean(s1_16k ** 2)) + 1e-8)
        rms2 = float(np.sqrt(np.mean(s2_raw ** 2)) + 1e-8)
        detect_two = (speakers == "2") or (speakers == "auto" and rms2 > rms1 * 0.18)

        out_tracks: List[Path] = []
        p1 = job_dir / "speaker_1.wav"
        sf.write(str(p1), resample_audio_array(s1_16k, 16000, 48000), 48000, subtype="PCM_24")
        out_tracks.append(p1)

        if detect_two:
            p2 = job_dir / "speaker_2.wav"
            sf.write(str(p2), resample_audio_array(s2_raw, 16000, 48000), 48000, subtype="PCM_24")
            out_tracks.append(p2)
            return out_tracks, 2

        return out_tracks, 1

    def unload(self) -> None:
        self.clearvoice_model = None
        self.vad_model = None
        self.get_speech_timestamps = None
        gc.collect()
        try:
            import torch

            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
