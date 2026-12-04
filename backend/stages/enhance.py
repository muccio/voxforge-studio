import gc
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf

from audio_utils import process_in_chunks, resample_audio_array
from config import apply_model_env, get_models_dir, resolve_stage_device


def _install_deepspeed_shim() -> None:
    if "deepspeed" in sys.modules:
        return

    import importlib.machinery

    class _DummyModule(types.ModuleType):
        def __init__(self, name: str = "deepspeed", *args, **kwargs):
            super().__init__(str(name))
            self.__path__ = []
            self.__file__ = "<deepspeed-shim>"

        def __getattr__(self, name: str):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            if name[:1].isupper():
                cls = type(name, (object,), {"__init__": lambda self, *a, **kw: None})
                setattr(self, name, cls)
                return cls
            sub_name = f"{self.__name__}.{name}"
            mod = _DummyModule(sub_name)
            sys.modules[sub_name] = mod
            return mod

        def __call__(self, *args, **kwargs):
            return None

    class _DeepspeedFinder:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "deepspeed" or fullname.startswith("deepspeed."):
                return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
            return None

        def create_module(self, spec):
            return _DummyModule(spec.name)

        def exec_module(self, module):
            pass

    sys.meta_path.insert(0, _DeepspeedFinder())
    sys.modules["deepspeed"] = _DummyModule("deepspeed")


class EnhanceStage:
    def __init__(self) -> None:
        self.denoise_fn = None
        self.enhance_fn = None
        self.device = "cpu"
        self.run_dir: Path | None = None

    def load(self) -> None:
        models_dir = apply_model_env(get_models_dir())
        pack_dir = models_dir / "resemble_enhance"
        self.device, _ = resolve_stage_device("enhance")

        candidate_run = pack_dir / "enhancer_stage2"
        self.run_dir = candidate_run if candidate_run.exists() else None

        _install_deepspeed_shim()
        from resemble_enhance.enhancer.inference import denoise, enhance

        self.denoise_fn = denoise
        self.enhance_fn = enhance

    def process_file(
        self,
        input_wav: Path,
        output_wav: Path,
        denoise_pct: float = 65.0,
        enhance_pct: float = 50.0,
        temperature: float = 0.5,
        dry_wet_pct: float = 85.0,
    ) -> Path:
        if self.enhance_fn is None or self.denoise_fn is None:
            self.load()

        import torch

        audio, sr = sf.read(str(input_wav), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        audio_44k = resample_audio_array(audio, sr, 44100)
        nfe = int(round(32 + (max(0.0, min(100.0, enhance_pct)) / 100.0) * 32))
        denoise_weight = max(0.0, min(1.0, denoise_pct / 100.0))
        wet_mix = max(0.0, min(1.0, dry_wet_pct / 100.0))
        tau = max(0.1, min(1.0, float(temperature)))
        lambd = 0.1 + 0.8 * denoise_weight

        def _run_model(dwav_t, seg_sr: int, dev: str):
            kwargs = {"run_dir": self.run_dir} if self.run_dir is not None else {}
            denoised, new_sr = self.denoise_fn(dwav_t, seg_sr, dev, **kwargs)
            if denoise_weight < 1.0:
                denoised = dwav_t.to(denoised.device) * (1.0 - denoise_weight) + denoised * denoise_weight

            if enhance_pct > 1.0:
                enhanced, out_sr = self.enhance_fn(
                    denoised,
                    new_sr,
                    dev,
                    nfe=nfe,
                    solver="midpoint",
                    lambd=lambd,
                    tau=tau,
                    **kwargs,
                )
            else:
                enhanced, out_sr = denoised, new_sr
            return enhanced, out_sr

        def enhance_chunk(seg: np.ndarray, seg_sr: int) -> np.ndarray:
            dwav = torch.from_numpy(seg.astype(np.float32))
            try:
                enhanced, out_sr = _run_model(dwav, seg_sr, self.device)
            except RuntimeError as exc:
                if self.device == "mps" and ("MPS" in str(exc) or "65536" in str(exc)):
                    self.device = "cpu"
                    try:
                        from resemble_enhance.enhancer import inference as _re_inf
                        for fn_name in ("load_enhancer", "load_denoiser"):
                            fn = getattr(_re_inf, fn_name, None)
                            if fn is not None and hasattr(fn, "cache_clear"):
                                fn.cache_clear()
                    except Exception:
                        pass
                    gc.collect()
                    if torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                    enhanced, out_sr = _run_model(dwav, seg_sr, "cpu")
                else:
                    raise

            wet_np = enhanced.detach().cpu().numpy().astype(np.float32)
            if out_sr != seg_sr:
                wet_np = resample_audio_array(wet_np, out_sr, seg_sr)
            if len(wet_np) != len(seg):
                wet_np = np.interp(
                    np.linspace(0, len(wet_np) - 1, len(seg)),
                    np.arange(len(wet_np)),
                    wet_np,
                ).astype(np.float32)
            return seg * (1.0 - wet_mix) + wet_np * wet_mix

        out_44k = process_in_chunks(audio_44k, 44100, enhance_chunk, chunk_sec=12.0, overlap_sec=0.25)
        out_48k = resample_audio_array(out_44k, 44100, 48000)
        peak = float(np.max(np.abs(out_48k))) if len(out_48k) else 1.0
        if peak > 0.99:
            out_48k = out_48k * (0.98 / peak)

        output_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_wav), out_48k, 48000, subtype="PCM_24")
        return output_wav

    def unload(self) -> None:
        self.denoise_fn = None
        self.enhance_fn = None
        try:
            from resemble_enhance.enhancer import inference as _re_inf
            for fn_name in ("load_enhancer", "load_denoiser"):
                fn = getattr(_re_inf, fn_name, None)
                if fn is not None and hasattr(fn, "cache_clear"):
                    fn.cache_clear()
        except Exception:
            pass
        gc.collect()
        try:
            import torch

            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
