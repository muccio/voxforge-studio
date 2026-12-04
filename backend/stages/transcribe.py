import gc
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf

from config import apply_model_env, get_models_dir, resolve_stage_device
from schemas import WordToken


class TranscribeStage:
    def __init__(self) -> None:
        self.model = None
        self.device = "cpu"
        self.compute_type = "int8"

    def load(self) -> None:
        models_dir = apply_model_env(get_models_dir())
        pack_dir = models_dir / "faster_whisper"
        self.device, self.compute_type = resolve_stage_device("transcribe")

        from faster_whisper import WhisperModel

        model_source = str(pack_dir) if (pack_dir / "model.bin").exists() else "dropbox-dash/faster-whisper-large-v3-turbo"
        self.model = WhisperModel(
            model_source,
            device=self.device,
            compute_type=self.compute_type,
            download_root=str(pack_dir),
        )

    def _speaker_energy_series(self, stem_path: Optional[Path]):
        if not stem_path or not stem_path.exists():
            return None
        data, sr = sf.read(str(stem_path), dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        return data, sr

    def _rms_in_window(self, series, start_sec: float, end_sec: float) -> float:
        if series is None:
            return 0.0
        data, sr = series
        s = max(0, int(start_sec * sr))
        e = min(len(data), max(s + 1, int(end_sec * sr)))
        seg = data[s:e]
        return float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0

    def process(
        self,
        master_wav: Path,
        speaker_stems: Dict[str, Path],
    ) -> List[WordToken]:
        if self.model is None:
            self.load()

        segments, _ = self.model.transcribe(
            str(master_wav),
            word_timestamps=True,
            vad_filter=True,
        )

        s1_series = self._speaker_energy_series(speaker_stems.get("speaker_1"))
        s2_series = self._speaker_energy_series(speaker_stems.get("speaker_2"))

        words: List[WordToken] = []
        idx = 0
        for seg in segments:
            seg_words = getattr(seg, "words", None) or []
            if not seg_words:
                text = seg.text.strip()
                if text:
                    spk = self._assign_speaker(seg.start, seg.end, s1_series, s2_series)
                    words.append(
                        WordToken(
                            id=f"w_{idx}",
                            word=text,
                            start=round(float(seg.start), 3),
                            end=round(float(seg.end), 3),
                            speaker=spk,
                            confidence=1.0,
                        )
                    )
                    idx += 1
                continue

            for w in seg_words:
                token = (w.word or "").strip()
                if not token:
                    continue
                ws = round(float(w.start), 3)
                we = round(float(w.end), 3)
                spk = self._assign_speaker(ws, we, s1_series, s2_series)
                words.append(
                    WordToken(
                        id=f"w_{idx}",
                        word=token,
                        start=ws,
                        end=we,
                        speaker=spk,
                        confidence=round(float(getattr(w, "probability", 1.0)), 3),
                    )
                )
                idx += 1
        return words

    def _assign_speaker(self, start: float, end: float, s1_series, s2_series) -> str:
        if s2_series is None:
            return "Speaker 1"
        e1 = self._rms_in_window(s1_series, start, end)
        e2 = self._rms_in_window(s2_series, start, end)
        return "Speaker 2" if e2 > e1 * 1.05 else "Speaker 1"

    def unload(self) -> None:
        self.model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
