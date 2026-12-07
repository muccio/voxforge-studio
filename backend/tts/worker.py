#!/usr/bin/env python3
"""Persistent MLX-Audio TTS worker communicating over stdin/stdout JSON lines.

Emits intermediate {"event": "progress", ...} frames so the UI displays live
model-loading status ("Caricamento pesi...", "Modello pronto in RAM", "Sintesi...")
and final {"ok": true/false, ...} frames.
"""

import gc
import inspect
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf

# Redirect noisy library prints to stderr so stdout stays strictly JSON-lines IPC
_REAL_STDOUT = sys.stdout
sys.stdout = sys.stderr

_loaded_model: Any = None
_loaded_model_id: Optional[str] = None
_loaded_model_path: Optional[str] = None


def _send(payload: dict) -> bool:
    try:
        _REAL_STDOUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
        _REAL_STDOUT.flush()
        return True
    except BrokenPipeError:
        return False


def _emit_progress(
    phase: str,
    progress: float,
    message: str,
    loaded_model_id: Optional[str] = None,
    memory_gb: Optional[float] = None,
) -> None:
    _send(
        {
            "event": "progress",
            "phase": phase,
            "progress": round(float(progress), 1),
            "message": message,
            "loaded_model_id": loaded_model_id if loaded_model_id is not None else _loaded_model_id,
            "memory_gb": memory_gb if memory_gb is not None else _get_mlx_memory_gb(),
        }
    )


def _clear_mlx_cache() -> None:
    try:
        import mlx.core as mx

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except Exception:
        pass


def _get_mlx_memory_gb() -> float:
    try:
        import mlx.core as mx

        if hasattr(mx, "get_active_memory"):
            return round(float(mx.get_active_memory()) / (1024 ** 3), 2)
        if hasattr(mx, "metal") and hasattr(mx.metal, "get_active_memory"):
            return round(float(mx.metal.get_active_memory()) / (1024 ** 3), 2)
    except Exception:
        pass
    return 0.0


def _unload_model() -> None:
    global _loaded_model, _loaded_model_id, _loaded_model_path
    if _loaded_model is not None:
        del _loaded_model
        _loaded_model = None
    _loaded_model_id = None
    _loaded_model_path = None
    gc.collect()
    _clear_mlx_cache()


def _load_model(model_id: str, model_path: str, model_name: str = "") -> Any:
    global _loaded_model, _loaded_model_id, _loaded_model_path
    label = model_name or model_id
    if _loaded_model is not None and _loaded_model_id == model_id and _loaded_model_path == model_path:
        _emit_progress("ready", 38.0, f"{label} già pronto in RAM ({_get_mlx_memory_gb():.1f} GB)")
        return _loaded_model

    if _loaded_model is not None:
        _emit_progress("unloading", 12.0, f"Rilascio modello precedente ({_loaded_model_id})...")
        _unload_model()

    _emit_progress("loading", 18.0, f"Caricamento pesi {label} in RAM/Metal...")
    t0 = time.time()
    from mlx_audio.tts.utils import load_model

    _loaded_model = load_model(model_path)
    _loaded_model_id = model_id
    _loaded_model_path = model_path
    elapsed = round(time.time() - t0, 1)
    mem_gb = _get_mlx_memory_gb()
    _emit_progress(
        "ready",
        40.0,
        f"{label} pronto in RAM ({mem_gb:.1f} GB, {elapsed}s)",
        loaded_model_id=model_id,
        memory_gb=mem_gb,
    )
    return _loaded_model


def _extract_audio_and_sr(result: Any, default_sr: int) -> tuple[np.ndarray, int]:
    audio = None
    sr = default_sr

    if isinstance(result, tuple) and len(result) >= 1:
        audio = result[0]
        if len(result) >= 2 and isinstance(result[1], (int, float)):
            sr = int(result[1])
    elif isinstance(result, dict):
        audio = result.get("audio")
        if "sample_rate" in result and result["sample_rate"]:
            sr = int(result["sample_rate"])
    else:
        audio = getattr(result, "audio", result)
        maybe_sr = getattr(result, "sample_rate", None)
        if maybe_sr:
            sr = int(maybe_sr)

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.squeeze(arr)
        if arr.ndim > 1:
            arr = arr[0] if arr.shape[0] <= 2 else arr[:, 0]
    return arr, sr


def _build_generate_kwargs(model: Any, req: dict) -> dict:
    gen_fn = model.generate
    try:
        sig = inspect.signature(gen_fn)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except Exception:
        params = {}
        accepts_var_kw = True

    def _put(target: dict, key: str, value: Any) -> None:
        if value is None:
            return
        if accepts_var_kw or key in params:
            target[key] = value

    kwargs: dict = {"text": req["text"]}

    lang = req.get("language")
    if lang and lang != "auto":
        for k in ("lang_code", "language"):
            if k in params:
                kwargs[k] = lang
                break

    mode = req.get("mode", "standard")
    voice_desc = (req.get("voice_description") or "").strip()
    ref_audio = (req.get("ref_audio_path") or "").strip()
    ref_text = (req.get("ref_text") or "").strip()

    if mode == "voice_design" and voice_desc:
        for k in ("instruct", "voice_description", "prompt", "voice"):
            if k in params:
                kwargs[k] = voice_desc
                break
        else:
            if accepts_var_kw:
                kwargs["instruct"] = voice_desc
    elif mode == "clone" and ref_audio:
        _put(kwargs, "ref_audio", ref_audio)
        if ref_text:
            _put(kwargs, "ref_text", ref_text)
    elif mode == "standard":
        voice_name = (req.get("voice") or "").strip()
        if not voice_name and req.get("model_id") == "zonos3_mini" and lang == "it":
            voice_name = "lorenzo"
        if voice_name and "voice" in params:
            kwargs["voice"] = voice_name

    # ZONOS3-Mini explicit acoustic, guidance & v2 steering controls
    zonos = req.get("zonos_controls") or {}
    has_explicit_conditions = False
    if isinstance(zonos, dict) and zonos:
        speaker_mode = zonos.get("speaker_mode", "embedding")
        cond_vals: dict = {}
        for ck in ("loudness", "fmax", "speaking_rate"):
            if zonos.get(ck) is not None:
                cond_vals[ck] = float(zonos[ck])
        if cond_vals and "condition_values" in params:
            kwargs["condition_values"] = cond_vals
            has_explicit_conditions = True
        for k_float in (
            "speaker_cfg_scale",
            "top_p",
            "repetition_penalty",
            "accent_strength",
            "steer_onset_seconds",
            "steer_ramp_seconds",
            "steer_hold",
        ):
            if zonos.get(k_float) is not None and k_float in params:
                kwargs[k_float] = float(zonos[k_float])
        if speaker_mode == "embedding" and zonos.get("controls_cfg_scale") is not None and "controls_cfg_scale" in params:
            kwargs["controls_cfg_scale"] = float(zonos["controls_cfg_scale"])
        if zonos.get("top_k") is not None and "top_k" in params:
            kwargs["top_k"] = int(zonos["top_k"])
        if zonos.get("text_normalization") is not None and "text_normalization" in params:
            kwargs["text_normalization"] = bool(zonos["text_normalization"])
        if zonos.get("decoder") and "decoder" in params:
            kwargs["decoder"] = zonos["decoder"]
        if zonos.get("accent") and "accent" in params:
            kwargs["accent"] = zonos["accent"]
        raw_controls = zonos.get("controls")
        if isinstance(raw_controls, dict) and "controls" in params:
            emb_pref = ("identity.", "pitch.", "texture.", "room.", "accents_en.", "accents_l1.")
            filtered = {
                ck: float(cv)
                for ck, cv in raw_controls.items()
                if cv is not None and abs(float(cv)) > 1e-6 and not (speaker_mode == "raw" and any(ck.startswith(p) for p in emb_pref))
            }
            if filtered:
                kwargs["controls"] = filtered
        if zonos.get("control_spans") and "control_spans" in params:
            kwargs["control_spans"] = zonos["control_spans"]

    if req.get("speed") is not None and not has_explicit_conditions:
        _put(kwargs, "speed", float(req["speed"]))
    if req.get("temperature") is not None:
        _put(kwargs, "temperature", float(req["temperature"]))
    if req.get("seed") is not None and "seed" in params:
        kwargs["seed"] = int(req["seed"])
    if "verbose" in params:
        kwargs["verbose"] = False

    return kwargs


def _handle_generate(req: dict) -> dict:
    model_id = req["model_id"]
    model_path = req["model_path"]
    model_name = req.get("model_name") or model_id
    output_wav = Path(req["output_wav"])
    default_sr = int(req.get("sample_rate") or 24000)
    seed = req.get("seed")

    if seed is not None:
        try:
            import mlx.core as mx

            mx.random.seed(int(seed))
        except Exception:
            pass
        np.random.seed(int(seed))

    model = _load_model(model_id, model_path, model_name=model_name)
    model_sr = int(getattr(model, "sample_rate", None) or default_sr)
    kwargs = _build_generate_kwargs(model, req)

    _emit_progress("generating", 48.0, "Sintesi vocale su MLX Metal in corso...")
    chunks: list[np.ndarray] = []
    final_sr = model_sr
    total_samples = 0

    out = model.generate(**kwargs)
    if inspect.isgenerator(out) or (hasattr(out, "__iter__") and not isinstance(out, (np.ndarray, dict, tuple, bytes))):
        for idx, item in enumerate(out, start=1):
            arr, sr = _extract_audio_and_sr(item, final_sr)
            if arr.size > 0:
                chunks.append(arr)
                final_sr = sr
                total_samples += int(arr.size)
                gen_sec = round(total_samples / float(final_sr), 1)
                pct = min(92.0, 50.0 + idx * 8.0)
                _emit_progress("generating", pct, f"Sintesi vocale in corso ({gen_sec}s generati)...")
    else:
        arr, sr = _extract_audio_and_sr(out, final_sr)
        if arr.size > 0:
            chunks.append(arr)
            final_sr = sr

    if not chunks:
        raise RuntimeError("Il modello TTS non ha prodotto campioni audio.")

    _emit_progress("saving", 95.0, "Salvataggio WAV nativo 24-bit...")
    audio = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak * 0.99

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_wav), audio, final_sr, subtype="PCM_24")
    duration = round(float(len(audio)) / float(final_sr), 3)

    _clear_mlx_cache()
    return {
        "ok": True,
        "output_wav": str(output_wav),
        "sample_rate": final_sr,
        "duration": duration,
        "loaded_model_id": _loaded_model_id,
        "memory_gb": _get_mlx_memory_gb(),
    }


def main() -> None:
    if not _send({"ready": True}):
        return
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            if not _send({"ok": False, "error": f"JSON non valido: {exc}"}):
                break
            continue

        cmd = req.get("cmd")
        try:
            if cmd == "ping":
                if not _send({"ok": True, "loaded_model_id": _loaded_model_id, "memory_gb": _get_mlx_memory_gb()}):
                    break
            elif cmd == "preload":
                _load_model(req["model_id"], req["model_path"], model_name=req.get("model_name") or "")
                if not _send({"ok": True, "loaded_model_id": _loaded_model_id, "memory_gb": _get_mlx_memory_gb()}):
                    break
            elif cmd == "unload":
                _unload_model()
                if not _send({"ok": True, "loaded_model_id": None, "memory_gb": _get_mlx_memory_gb()}):
                    break
            elif cmd == "generate":
                res = _handle_generate(req)
                if not _send(res):
                    break
            elif cmd == "shutdown":
                _unload_model()
                _send({"ok": True})
                break
            else:
                if not _send({"ok": False, "error": f"Comando sconosciuto: {cmd}"}):
                    break
        except BrokenPipeError:
            break
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            if not _send({"ok": False, "error": str(exc)}):
                break


if __name__ == "__main__":
    main()
