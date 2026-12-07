import json
import os
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import get_models_dir
from model_manager import model_manager

EMBEDDING_ONLY_PREFIXES = (
    "identity.",
    "pitch.",
    "texture.",
    "room.",
    "accents_en.",
    "accents_l1.",
)

FALLBACK_ACCENTS: List[dict] = [
    {"id": "zh", "label": "Mandarino (ZH)"},
    {"id": "ko", "label": "Coreano (KO)"},
    {"id": "ja", "label": "Giapponese (JA)"},
    {"id": "es", "label": "Spagnolo (ES)"},
    {"id": "fr", "label": "Francese (FR)"},
    {"id": "de", "label": "Tedesco (DE)"},
    {"id": "it", "label": "Italiano (IT)"},
    {"id": "pt", "label": "Portoghese (PT)"},
    {"id": "hi", "label": "Hindi (HI)"},
]

FALLBACK_CONTROL_GROUPS: List[dict] = [
    {
        "id": "cast_identity",
        "title": "Identità & Pitch",
        "section": "cast",
        "embedding_only": True,
        "controls": [
            {"key": "identity.gender", "label": "Genere (M ↔ F)", "min": -3.0, "max": 3.0, "step": 0.1, "default": 0.0},
            {"key": "identity.age", "label": "Età (Giovane ↔ Maturo)", "min": -3.0, "max": 3.0, "step": 0.1, "default": 0.0},
            {"key": "pitch.pitch", "label": "Altezza Pitch", "min": -3.0, "max": 3.0, "step": 0.1, "default": 0.0},
            {"key": "pitch.pitch_range", "label": "Estensione Pitch", "min": -3.0, "max": 3.0, "step": 0.1, "default": 0.0},
            {"key": "room.clean", "label": "Ambiente Pulito", "min": -3.0, "max": 3.0, "step": 0.1, "default": 0.0},
        ],
    },
    {
        "id": "cast_texture",
        "title": "Texture Vocale",
        "section": "cast",
        "embedding_only": True,
        "controls": [
            {"key": "texture.deep", "label": "Profonda", "min": 0.0, "max": 6.0, "step": 0.1, "default": 0.0},
            {"key": "texture.shrill", "label": "Brillante / Acuta", "min": 0.0, "max": 6.0, "step": 0.1, "default": 0.0},
            {"key": "texture.husky", "label": "Rauca / Calda", "min": 0.0, "max": 6.0, "step": 0.1, "default": 0.0},
            {"key": "texture.raspy", "label": "Graffiata", "min": 0.0, "max": 6.0, "step": 0.1, "default": 0.0},
            {"key": "texture.soft", "label": "Morbida", "min": 0.0, "max": 6.0, "step": 0.1, "default": 0.0},
            {"key": "texture.authoritative", "label": "Autorevole", "min": 0.0, "max": 6.0, "step": 0.1, "default": 0.0},
        ],
    },
    {
        "id": "cast_accents_en",
        "title": "Accenti EN",
        "section": "cast",
        "embedding_only": True,
        "controls": [
            {"key": "accents_en.american", "label": "Americano", "min": 0.0, "max": 2.0, "step": 0.1, "default": 0.0},
            {"key": "accents_en.british", "label": "Britannico", "min": 0.0, "max": 2.0, "step": 0.1, "default": 0.0},
            {"key": "accents_en.scottish", "label": "Scozzese", "min": 0.0, "max": 2.0, "step": 0.1, "default": 0.0},
            {"key": "accents_en.irish", "label": "Irlandese", "min": 0.0, "max": 2.0, "step": 0.1, "default": 0.0},
            {"key": "accents_en.welsh", "label": "Gallese", "min": 0.0, "max": 2.0, "step": 0.1, "default": 0.0},
            {"key": "accents_en.australian", "label": "Australiano", "min": 0.0, "max": 2.0, "step": 0.1, "default": 0.0},
            {"key": "accents_en.indian", "label": "Indiano", "min": 0.0, "max": 2.0, "step": 0.1, "default": 0.0},
        ],
    },
    {
        "id": "cast_accents_l1",
        "title": "Accenti L1",
        "section": "cast",
        "embedding_only": True,
        "controls": [
            {"key": "accents_l1.spa", "label": "Spagnolo", "min": 0.0, "max": 2.0, "step": 0.1, "default": 0.0},
            {"key": "accents_l1.fra", "label": "Francese", "min": 0.0, "max": 2.0, "step": 0.1, "default": 0.0},
            {"key": "accents_l1.deu", "label": "Tedesco", "min": 0.0, "max": 2.0, "step": 0.1, "default": 0.0},
            {"key": "accents_l1.por", "label": "Portoghese", "min": 0.0, "max": 2.0, "step": 0.1, "default": 0.0},
            {"key": "accents_l1.pol", "label": "Polacco", "min": 0.0, "max": 2.0, "step": 0.1, "default": 0.0},
            {"key": "accents_l1.hin", "label": "Hindi", "min": 0.0, "max": 2.0, "step": 0.1, "default": 0.0},
            {"key": "accents_l1.vie", "label": "Vietnamita", "min": 0.0, "max": 2.0, "step": 0.1, "default": 0.0},
        ],
    },
    {
        "id": "mood",
        "title": "Mood",
        "section": "emotions",
        "embedding_only": False,
        "controls": [
            {"key": "mood.valence", "label": "Valenza (Neg ↔ Pos)", "min": -3.0, "max": 3.0, "step": 0.1, "default": 0.0},
            {"key": "mood.arousal", "label": "Energia / Arousal", "min": -3.0, "max": 3.0, "step": 0.1, "default": 0.0},
            {"key": "mood.dominance", "label": "Dominanza", "min": -3.0, "max": 3.0, "step": 0.1, "default": 0.0},
        ],
    },
    {
        "id": "emotions",
        "title": "Emozioni",
        "section": "emotions",
        "embedding_only": False,
        "controls": [
            {"key": "emotions.happy", "label": "Felice", "min": 0.0, "max": 3.0, "step": 0.1, "default": 0.0},
            {"key": "emotions.sad", "label": "Triste", "min": 0.0, "max": 3.0, "step": 0.1, "default": 0.0},
            {"key": "emotions.angry", "label": "Arrabbiato", "min": 0.0, "max": 3.0, "step": 0.1, "default": 0.0},
            {"key": "emotions.serene", "label": "Calmo / Sereno", "min": 0.0, "max": 3.0, "step": 0.1, "default": 0.0},
            {"key": "emotions.scared", "label": "Spaventato", "min": 0.0, "max": 3.0, "step": 0.1, "default": 0.0},
            {"key": "emotions.confused", "label": "Confuso", "min": 0.0, "max": 3.0, "step": 0.1, "default": 0.0},
            {"key": "emotions.surprised", "label": "Sorpreso", "min": 0.0, "max": 3.0, "step": 0.1, "default": 0.0},
            {"key": "emotions.ecstatic", "label": "Entusiasta", "min": 0.0, "max": 3.0, "step": 0.1, "default": 0.0},
        ],
    },
    {
        "id": "delivery",
        "title": "Delivery & Espressività",
        "section": "emotions",
        "embedding_only": False,
        "controls": [
            {"key": "delivery.tempo", "label": "Tempo", "min": -3.0, "max": 3.0, "step": 0.1, "default": 0.0},
            {"key": "delivery.whisper", "label": "Sussurrato", "min": 0.0, "max": 3.0, "step": 0.1, "default": 0.0},
            {"key": "delivery.loud", "label": "Forte / Proiettato", "min": 0.0, "max": 3.0, "step": 0.1, "default": 0.0},
            {"key": "delivery.conversational", "label": "Conversazionale", "min": 0.0, "max": 3.0, "step": 0.1, "default": 0.0},
            {"key": "disfluency.disfluent", "label": "Disfluenza Naturale", "min": 0.0, "max": 3.0, "step": 0.1, "default": 0.0},
            {"key": "expressive.expressive", "label": "Espressività", "min": -3.0, "max": 3.0, "step": 0.1, "default": 0.0},
        ],
    },
]


def zonos_server_url() -> Optional[str]:
    raw = (os.environ.get("VOXFORGE_ZONOS3_SERVER_URL") or os.environ.get("ZONOS3_SERVER_URL") or "").strip()
    return raw.rstrip("/") if raw else None


def filter_zonos_controls(controls: Optional[Dict[str, Any]], speaker_mode: str = "embedding") -> Dict[str, float]:
    if not isinstance(controls, dict):
        return {}
    out: Dict[str, float] = {}
    for k, v in controls.items():
        if v is None:
            continue
        fv = float(v)
        if abs(fv) < 1e-6:
            continue
        if speaker_mode == "raw" and any(k.startswith(pref) for pref in EMBEDDING_ONLY_PREFIXES):
            continue
        out[k] = round(fv, 3)
    return out


def get_zonos_controls_metadata() -> dict:
    models = model_manager.list_models()
    zinfo = next((m for m in models if m.id == "zonos3_mini"), None)
    missing_files = list(zinfo.missing_files) if zinfo else []
    steering_ready = bool(zinfo.steering_ready) if zinfo else False
    accents_ready = bool(zinfo.accents_ready) if zinfo else False
    ready = bool(zinfo.installed) if zinfo else False

    groups = FALLBACK_CONTROL_GROUPS
    accents = FALLBACK_ACCENTS
    source = "fallback"

    server = zonos_server_url()
    if server:
        try:
            with urllib.request.urlopen(f"{server}/v2/controls", timeout=3) as resp:
                live = json.loads(resp.read().decode("utf-8"))
                if isinstance(live, dict):
                    if isinstance(live.get("groups"), list) and live["groups"]:
                        groups = live["groups"]
                    if isinstance(live.get("accents"), list) and live["accents"]:
                        accents = live["accents"]
                    source = "v2_server"
                    ready = True
        except Exception:
            pass

    return {
        "ready": ready,
        "steering_ready": steering_ready,
        "accents_ready": accents_ready,
        "missing_files": missing_files,
        "models_dir": str(get_models_dir() / "zonos3_mini"),
        "server_url": server,
        "source": source,
        "groups": groups,
        "accents": accents,
    }


def call_zonos_v2_generate(job: dict, output_wav: Path) -> Optional[dict]:
    """If a local ZONOS3 /v2/ server is configured, invoke POST /v2/generate directly."""
    server = zonos_server_url()
    if not server:
        return None
    zc = job.get("zonos_controls") or {}
    speaker_mode = zc.get("speaker_mode", "embedding")
    filtered_controls = filter_zonos_controls(zc.get("controls"), speaker_mode=speaker_mode)

    payload: dict = {
        "text": job["text"],
        "language": job.get("language", "it"),
        "speaker_mode": speaker_mode,
        "decoder": zc.get("decoder", "zac-keep2"),
        "controls": filtered_controls,
        "control_spans": zc.get("control_spans") or [],
        "accent": zc.get("accent") or None,
        "accent_strength": float(zc.get("accent_strength", 1.0)),
        "steer_onset_seconds": float(zc.get("steer_onset_seconds", 4.0)),
        "steer_ramp_seconds": float(zc.get("steer_ramp_seconds", 1.0)),
        "steer_hold": float(zc.get("steer_hold", 0.35)),
        "loudness": float(zc.get("loudness", -20.0)),
        "fmax": float(zc.get("fmax", 20000.0)),
        "speaking_rate": float(zc.get("speaking_rate", 15.2)),
        "temperature": float(job.get("temperature", 0.7)),
        "top_k": int(zc.get("top_k", 80)),
        "top_p": float(zc.get("top_p", 0.69)),
        "repetition_penalty": float(zc.get("repetition_penalty", 2.4)),
    }
    if speaker_mode == "embedding":
        payload["controls_cfg_scale"] = float(zc.get("controls_cfg_scale", 1.0))
        payload["speaker_cfg_scale"] = float(zc.get("speaker_cfg_scale", 1.0))
    if job.get("seed") is not None:
        payload["seed"] = int(job["seed"])
    if job.get("voice"):
        payload["voice"] = job["voice"]
    if job.get("ref_audio_path"):
        payload["ref_audio_path"] = job["ref_audio_path"]

    req = urllib.request.Request(
        f"{server}/v2/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        wav_bytes = resp.read()
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    output_wav.write_bytes(wav_bytes)
    import soundfile as sf

    info = sf.info(str(output_wav))
    return {
        "ok": True,
        "output_wav": str(output_wav),
        "sample_rate": int(info.samplerate),
        "duration": round(float(info.duration), 3),
        "memory_gb": 2.5,
    }
