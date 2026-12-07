from typing import Dict, List

TTS_MODEL_PRESETS: List[dict] = [
    {
        "id": "voxcpm2",
        "name": "VoxCPM2 (8-bit MLX)",
        "repo_id": "mlx-community/VoxCPM2-8bit",
        "license": "Apache 2.0",
        "sample_rate": 48000,
        "ram_gb_estimate": 5.5,
        "expected_mb": 3080.0,
        "recommended": True,
        "supports_standard": True,
        "supports_cloning": True,
        "supports_voice_design": True,
        "supports_multi_speaker": False,
        "supports_inline_pauses": False,
        "min_ref_sample_rate": 16000,
        "description": "48 kHz studio, italiano nativo, Standard + Voice Design + Voice Cloning.",
        "tags": [
            {"label": "Pausa breve", "snippet": "... ", "category": "rhythm"},
            {"label": "Stacco", "snippet": " — ", "category": "rhythm"},
            {"label": "Nuovo paragrafo", "snippet": "\n\n", "category": "rhythm"},
        ],
        "voice_design_presets": [
            {"label": "Radiofonico caldo", "prompt": "Voce maschile calda, tono radiofonico professionale, dizione chiara e ritmo naturale."},
            {"label": "Narratore audiolibro", "prompt": "Voce profonda e avvolgente da narratore di audiolibri, ritmo calmo e pauses espressive."},
            {"label": "Femminile chiara", "prompt": "Voce femminile giovane, cristallina, cordiale ed espressiva, ritmo scorrevole."},
            {"label": "Promo energico", "prompt": "Voce dinamica, entusiasta e brillante da spot pubblicitario, ritmo vivace."},
            {"label": "Documentario", "prompt": "Voce autorevole, posata e documentaristica, timbro grave e scandito."},
            {"label": "Sussurrato intimo", "prompt": "Voce morbida, sussurrata e intima, molto vicina al microfono, ritmo lento."},
        ],
    },
    {
        "id": "moss_tts_v1_5",
        "name": "MOSS-TTS v1.5 (8-bit MLX)",
        "repo_id": "mlx-community/MOSS-TTS-Local-Transformer-v1.5-8bit",
        "license": "Apache 2.0",
        "sample_rate": 48000,
        "ram_gb_estimate": 6.5,
        "expected_mb": 4500.0,
        "recommended": False,
        "supports_standard": True,
        "supports_cloning": True,
        "supports_voice_design": False,
        "supports_multi_speaker": False,
        "supports_inline_pauses": True,
        "min_ref_sample_rate": 24000,
        "description": "48 kHz, italiano, pause inline [pause Xs] e Voice Cloning.",
        "tags": [
            {"label": "Pausa 0.5s", "snippet": " [pause 0.5s] ", "category": "pause"},
            {"label": "Pausa 1.0s", "snippet": " [pause 1.0s] ", "category": "pause"},
            {"label": "Pausa 1.5s", "snippet": " [pause 1.5s] ", "category": "pause"},
            {"label": "Pausa 2.5s", "snippet": " [pause 2.5s] ", "category": "pause"},
            {"label": "Pausa 4.0s", "snippet": " [pause 4.0s] ", "category": "pause"},
            {"label": "Esitazione", "snippet": "... ", "category": "rhythm"},
        ],
        "voice_design_presets": [],
    },
    {
        "id": "fish_drama3_4bit",
        "name": "Fish Audio Drama 3 (4-bit MoE)",
        "repo_id": "mlx-community/fish-audio-drama-3-4bit",
        "license": "Open Weights",
        "sample_rate": 44100,
        "ram_gb_estimate": 26.0,
        "expected_mb": 22500.0,
        "recommended": False,
        "supports_standard": True,
        "supports_cloning": True,
        "supports_voice_design": False,
        "supports_multi_speaker": True,
        "supports_inline_pauses": False,
        "min_ref_sample_rate": 44100,
        "description": "44.1 kHz, 35B MoE (~26 GB RAM), multi-speaker (<|speaker:0|>..<|speaker:15|>) e tag paralinguistici.",
        "tags": [
            {"label": "Speaker 0", "snippet": "<|speaker:0|> ", "category": "speaker"},
            {"label": "Speaker 1", "snippet": "\n<|speaker:1|> ", "category": "speaker"},
            {"label": "Speaker 2", "snippet": "\n<|speaker:2|> ", "category": "speaker"},
            {"label": "(laughs)", "snippet": " (laughs) ", "category": "emotion"},
            {"label": "(chuckles)", "snippet": " (chuckles) ", "category": "emotion"},
            {"label": "(sighs)", "snippet": " (sighs) ", "category": "emotion"},
            {"label": "(whispers)", "snippet": " (whispers) ", "category": "emotion"},
            {"label": "(gasps)", "snippet": " (gasps) ", "category": "emotion"},
            {"label": "(excited)", "snippet": " (excited) ", "category": "emotion"},
            {"label": "(calm)", "snippet": " (calm) ", "category": "emotion"},
            {"label": "(sad)", "snippet": " (sad) ", "category": "emotion"},
            {"label": "(angry)", "snippet": " (angry) ", "category": "emotion"},
            {"label": "(crying)", "snippet": " (crying) ", "category": "emotion"},
            {"label": "(shouting)", "snippet": " (shouting) ", "category": "emotion"},
            {"label": "(sarcastically)", "snippet": " (sarcastically) ", "category": "emotion"},
        ],
        "voice_design_presets": [],
    },
    {
        "id": "qwen3_tts_1_7b",
        "name": "Qwen3-TTS 1.7B Base (bf16 MLX)",
        "repo_id": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
        "license": "Apache 2.0",
        "sample_rate": 24000,
        "ram_gb_estimate": 4.2,
        "expected_mb": 4200.0,
        "recommended": False,
        "supports_standard": True,
        "supports_cloning": True,
        "supports_voice_design": False,
        "supports_multi_speaker": False,
        "supports_inline_pauses": False,
        "min_ref_sample_rate": 16000,
        "description": "24 kHz, ultra-rapido, italiano nativo, Voice Cloning da 3s.",
        "tags": [
            {"label": "Pausa naturale", "snippet": "... ", "category": "rhythm"},
            {"label": "Enfasi / stacco", "snippet": " — ", "category": "rhythm"},
            {"label": "Nuovo paragrafo", "snippet": "\n\n", "category": "rhythm"},
        ],
        "voice_design_presets": [],
    },
    {
        "id": "zonos3_mini",
        "name": "Zyphra ZONOS3-Mini (MLX)",
        "repo_id": "mlx-community/ZONOS3-Mini",
        "license": "Apache 2.0",
        "sample_rate": 44100,
        "ram_gb_estimate": 2.5,
        "expected_mb": 1350.0,
        "recommended": False,
        "supports_standard": True,
        "supports_cloning": True,
        "supports_voice_design": False,
        "supports_multi_speaker": False,
        "supports_inline_pauses": False,
        "min_ref_sample_rate": 16000,
        "description": "44.1 kHz, multilingua leggero (~1.3 GB), 27 voci integrate + Voice Cloning.",
        "tags": [
            {"label": "Pausa breve", "snippet": "... ", "category": "rhythm"},
            {"label": "Stacco", "snippet": " — ", "category": "rhythm"},
            {"label": "Nuovo paragrafo", "snippet": "\n\n", "category": "rhythm"},
        ],
        "voice_design_presets": [],
    },
]


def get_tts_presets(repo_overrides: Dict[str, str] | None = None) -> List[dict]:
    overrides = repo_overrides or {}
    out: List[dict] = []
    for preset in TTS_MODEL_PRESETS:
        item = dict(preset)
        if item["id"] in overrides and overrides[item["id"]]:
            item["repo_id"] = str(overrides[item["id"]]).strip()
        out.append(item)
    return out


def get_tts_preset(model_id: str, repo_overrides: Dict[str, str] | None = None) -> dict | None:
    for item in get_tts_presets(repo_overrides):
        if item["id"] == model_id:
            return item
    return None
