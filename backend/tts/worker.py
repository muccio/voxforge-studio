#!/usr/bin/env python3
"""Persistent MLX-Audio TTS worker communicating over stdin/stdout JSON lines.

Emits intermediate {"event": "progress", ...} frames so the UI displays live
model-loading status ("Caricamento pesi...", "Modello pronto in RAM", "Sintesi...")
and final {"ok": true/false, ...} frames.
"""

import gc
import inspect
import json
import struct
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import soundfile as sf

# Redirect noisy library prints to stderr so stdout stays strictly JSON-lines IPC
_REAL_STDOUT = sys.stdout
sys.stdout = sys.stderr

_loaded_model: Any = None
_loaded_model_id: Optional[str] = None
_loaded_model_path: Optional[str] = None
_steer_cache: Dict[str, Dict[str, Tuple[str, int, np.ndarray]]] = {}

_STEER_KEY_ALIASES = {
    "texture.bright": "texture.shrill",
    "texture.authority": "texture.authoritative",
    "happy": "emotions.happy",
    "sad": "emotions.sad",
    "angry": "emotions.angry",
    "calm": "emotions.serene",
    "scared": "emotions.scared",
    "confused": "emotions.confused",
}


def _load_steer_gguf(steer_path: Path) -> Dict[str, Tuple[str, int, np.ndarray]]:
    """Parse ZONOS3 steer.gguf into {direction_id: (space, source_idx, float32_vec)}."""
    key = str(steer_path)
    if key in _steer_cache:
        return _steer_cache[key]
    if not steer_path.is_file():
        return {}
    data = steer_path.read_bytes()
    if data[:4] != b"GGUF":
        return {}

    off = 4
    _, n_tensors, n_kv = struct.unpack_from("<IQQ", data, off)
    off += 20

    def _rstr(o: int) -> Tuple[str, int]:
        n = struct.unpack_from("<Q", data, o)[0]
        o += 8
        return data[o : o + n].decode("utf-8", "replace"), o + n

    def _rval(o: int, vt: int) -> Tuple[Any, int]:
        if vt == 8:
            return _rstr(o)
        if vt == 4:
            return struct.unpack_from("<I", data, o)[0], o + 4
        if vt == 5:
            return struct.unpack_from("<i", data, o)[0], o + 4
        if vt == 6:
            return struct.unpack_from("<f", data, o)[0], o + 4
        if vt == 7:
            return bool(data[o]), o + 1
        if vt == 10:
            return struct.unpack_from("<Q", data, o)[0], o + 8
        if vt == 9:
            et, cnt = struct.unpack_from("<IQ", data, o)
            o += 12
            arr = []
            for _ in range(cnt):
                v, o = _rval(o, et)
                arr.append(v)
            return arr, o
        raise ValueError(f"Unsupported GGUF vtype {vt}")

    kvs: Dict[str, Any] = {}
    for _ in range(n_kv):
        k, off = _rstr(off)
        vt = struct.unpack_from("<I", data, off)[0]
        off += 4
        v, off = _rval(off, vt)
        kvs[k] = v

    tensors_meta = []
    for _ in range(n_tensors):
        tname, off = _rstr(off)
        nd = struct.unpack_from("<I", data, off)[0]
        off += 4
        dims = struct.unpack_from(f"<{nd}Q", data, off)
        off += 8 * nd
        ttype, toff = struct.unpack_from("<IQ", data, off)
        off += 12
        tensors_meta.append((tname, dims, ttype, toff))

    align = int(kvs.get("general.alignment", 32))
    data_start = ((off + align - 1) // align) * align

    dir_ids = kvs.get("zonos3_steer.direction.ids") or []
    set_names = kvs.get("zonos3_steer.set.names") or []
    set_spaces = kvs.get("zonos3_steer.set.spaces") or []
    set_sources = kvs.get("zonos3_steer.set.sources") or []
    set_map = {
        sname: (set_spaces[i], int(set_sources[i]))
        for i, sname in enumerate(set_names)
        if i < len(set_spaces) and i < len(set_sources)
    }

    t_by_name = {t[0]: t for t in tensors_meta}
    out: Dict[str, Tuple[str, int, np.ndarray]] = {}
    for idx, did in enumerate(dir_ids):
        tinfo = t_by_name.get(f"steer.dir.{idx}")
        if not tinfo:
            continue
        _, dims, ttype, toff = tinfo
        if ttype != 0 or len(dims) != 1:
            continue
        dim = int(dims[0])
        vec = np.frombuffer(data, dtype=np.float32, count=dim, offset=data_start + toff).copy()
        prefix = did.split(".", 1)[0]
        space, source = set_map.get(prefix, ("raw" if dim == 192 else "attnres_source", -1 if dim == 192 else 19))
        out[did] = (space, source, vec)

    _steer_cache[key] = out
    return out


def _find_zonos_steer_gguf(model_path: str) -> Optional[Path]:
    mp = Path(model_path)
    candidates = [
        mp / "gguf" / "steer.gguf",
        mp / "steer.gguf",
        mp.parent.parent / "zonos3_mini" / "gguf" / "steer.gguf",
        mp.parent / "zonos3_mini" / "gguf" / "steer.gguf",
    ]
    for c in candidates:
        if c.is_file() and c.stat().st_size > 1024:
            return c
    return None


@contextmanager
def _zonos_hidden_steering_hook(
    model: Any,
    layer_deltas: Dict[int, np.ndarray],
    onset_sec: float = 4.0,
    ramp_sec: float = 1.0,
    hold: float = 0.35,
):
    """Inject 1024-d hidden-state steering vectors at target attention layers (e.g. L9) during generation."""
    backbone = getattr(model, "_backbone", None)
    if not layer_deltas or backbone is None:
        yield
        return

    import mlx.core as mx

    mx_deltas = {layer: mx.array(vec, dtype=mx.float32) for layer, vec in layer_deltas.items()}
    orig_gdn = backbone._gdn
    orig_attn = backbone._global_attention
    step_counter = {"frames": 0}

    def _gain() -> float:
        # ZONOS3 runs at 15 Hz frame rate
        t = step_counter["frames"] / 15.0
        if onset_sec <= 0.0:
            return float(hold)
        if t <= onset_sec:
            return 1.0
        if ramp_sec <= 0.0 or t >= onset_sec + ramp_sec:
            return float(hold)
        frac = (t - onset_sec) / ramp_sec
        return 1.0 + (float(hold) - 1.0) * frac

    def _wrapped_gdn(x, layer: int, state):
        out = orig_gdn(x, layer, state)
        if layer in mx_deltas:
            if x.shape[0] == 1:
                step_counter["frames"] += 1
            g = _gain()
            if abs(g) > 1e-6:
                out = out + mx_deltas[layer][None, :] * g
        return out

    def _wrapped_attn(x, layer: int, state):
        out = orig_attn(x, layer, state)
        if layer in mx_deltas:
            if x.shape[0] == 1:
                step_counter["frames"] += 1
            g = _gain()
            if abs(g) > 1e-6:
                out = out + mx_deltas[layer][None, :] * g
        return out

    backbone._gdn = _wrapped_gdn
    backbone._global_attention = _wrapped_attn
    try:
        yield
    finally:
        backbone._gdn = orig_gdn
        backbone._global_attention = orig_attn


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

    # Apply ZONOS3 steer.gguf vectors natively in-process (192-d speaker embedding + 1024-d L9 hidden state)
    layer_deltas: Dict[int, np.ndarray] = {}
    zc = req.get("zonos_controls") or {}
    if model_id == "zonos3_mini" and isinstance(zc, dict):
        raw_ctrl = zc.get("controls") or {}
        speaker_mode = zc.get("speaker_mode", "embedding")
        cfg_scale = float(zc.get("controls_cfg_scale", 1.0))
        steer_file = _find_zonos_steer_gguf(model_path)
        if raw_ctrl and steer_file:
            steer_vecs = _load_steer_gguf(steer_file)
            emb_delta = np.zeros(192, dtype=np.float32)
            emb_changed = False
            for k, v in raw_ctrl.items():
                if v is None or abs(float(v)) < 1e-6:
                    continue
                canonical = _STEER_KEY_ALIASES.get(k, k)
                entry = steer_vecs.get(canonical)
                if not entry:
                    continue
                space, source_idx, vec = entry
                dose = float(v)
                if space == "raw" and vec.shape[0] == 192:
                    if speaker_mode == "embedding":
                        emb_delta += vec * (dose * cfg_scale)
                        emb_changed = True
                elif space == "attnres_source" and vec.shape[0] == 1024:
                    # source_idx = 2 * layer + 1 (e.g. 19 -> layer 9, 15 -> layer 7)
                    target_layer = (source_idx - 1) // 2 if source_idx > 0 else 9
                    if target_layer not in layer_deltas:
                        layer_deltas[target_layer] = np.zeros(1024, dtype=np.float32)
                    layer_deltas[target_layer] += vec * dose

            if emb_changed and hasattr(model, "_embedding"):
                base_emb = model._embedding(kwargs.get("voice"), kwargs.get("ref_audio"), None)
                if base_emb is not None:
                    base_np = np.asarray(base_emb, dtype=np.float32)
                    steered_np = base_np + emb_delta
                    kwargs["speaker_embedding"] = steered_np
                    kwargs.pop("voice", None)
                    kwargs.pop("ref_audio", None)

    _emit_progress("generating", 48.0, "Sintesi vocale su MLX Metal in corso...")
    chunks: list[np.ndarray] = []
    final_sr = model_sr
    total_samples = 0

    with _zonos_hidden_steering_hook(
        model,
        layer_deltas,
        onset_sec=float(zc.get("steer_onset_seconds", 4.0)) if isinstance(zc, dict) else 4.0,
        ramp_sec=float(zc.get("steer_ramp_seconds", 1.0)) if isinstance(zc, dict) else 1.0,
        hold=float(zc.get("steer_hold", 0.35)) if isinstance(zc, dict) else 0.35,
    ):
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
